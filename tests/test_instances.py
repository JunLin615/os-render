"""Compare optimized assembly indexing and immutable transforms to the general path."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import Session, store
from os_render.identity import update
from os_render.scene import compile_scene
from os_render.spatial import _build


def scene(n):
    return dict(
        assets={
            "tile": {
                "vertices": [[-0.0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "triangles": [[0, 1, 2]],
            }
        },
        objects=[
            dict(id=f'面"{i}', asset="tile", translate=[i * 1.1, -0.0, 1.2 * (i % 7)])
            for i in range(n)
        ],
    )


class Instances(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_identity_and_edit(self):
        data = scene(1031)
        data["objects"][0].pop("translate")
        data["objects"][1025].update(
            triangle_faces=[1007], instance="A", material=dict(color=[1, 0, 0])
        )
        handle = store.publish(data, self.root)["scene"]
        with Session() as raw, Session() as built, Session() as mapped:
            raw.request(dict(op="load", scene=handle))
            first = built.request(dict(op="prepare", scene=handle, spatial=True))
            self.assertEqual(first["source"], "instanced")
            self.assertEqual(
                mapped.request(dict(op="load", scene=handle))["prepared"], "mmap"
            )
            self.assertEqual(first["geometry_id"], raw._identity(raw._compile()))
            for i in (0, 1, 1025):
                m = raw._meshes[i]
                ref = hashlib.sha256()
                ref.update(
                    json.dumps(
                        [
                            m["id"],
                            m["material"],
                            [
                                m["source"].get(k)
                                for k in (
                                    "triangle_faces",
                                    "instance",
                                    "instance_path",
                                    "design_id",
                                )
                            ],
                        ],
                        sort_keys=True,
                    ).encode()
                )
                for a in (m["vertices"], m["triangles"]):
                    ref.update(str((a.shape, a.dtype)).encode())
                    ref.update(np.ascontiguousarray(a))
                self.assertEqual(
                    ref.digest(),
                    update(
                        hashlib.sha256(), m["source"], m["vertices"], m["triangles"]
                    ).digest(),
                )
                for candidate in [built, mapped]:
                    self.assertEqual(candidate._meshes[i]["_digest"], ref.digest())
                    self.assertEqual(m["key"][1], candidate._meshes[i]["key"][1])
                    self.assertEqual(
                        m["vertices"].tobytes(),
                        candidate._meshes[i]["vertices"].tobytes(),
                    )
            for cfg in (
                None,
                {'面"0': dict(translate=[3, 4, 5])},
                {'面"1025': dict(material=dict(color=[0, 1, 0]))},
            ):
                keys = []
                for s in (raw, built, mapped):
                    if cfg:
                        s.request(dict(op="patch", patch=cfg))
                    keys.append(s._identity(s._compile()))
                self.assertEqual(len(set(keys)), 1)

    def test_budget_and_validation(self):
        data = scene(1024)

        def prep(memory_mb=1024):
            handle = store.publish(data, self.root)["scene"]
            with Session() as s:
                return s.request(dict(op="prepare", scene=handle, memory_mb=memory_mb))

        with self.assertRaises(MemoryError):
            prep(1)
        data["objects"][2]["id"] = data["objects"][3]["id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            prep()
        data["objects"][2]["id"] = "repaired"
        data["objects"][0]["parent"] = data["objects"][1]["id"]
        self.assertEqual(prep()["source"], "absent")

    def test_bounds(self):
        # Partial leaves, equal tiny parts and wide arbitrary meshes.
        for nfaces in (1, 3, 7, 8, 12, 31, 32, 33):
            data = scene(271)
            data["assets"]["tile"]["triangles"] *= nfaces
            m = compile_scene(data, {})
            geom = m.packed()
            n = len(geom.indices)
            order, levels = _build(m, n, lambda: None)
            np.testing.assert_array_equal(np.sort(order), np.arange(n))
            lo, hi = levels[0].repeat(8, axis=0)[:n].transpose(1, 0, 2)
            verts = geom.vertices[geom.indices[order]]
            self.assertTrue((verts >= lo[:, None]).all())
            self.assertTrue((verts <= hi[:, None]).all())
