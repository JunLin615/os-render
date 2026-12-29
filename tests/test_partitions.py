"""Mixed geometry, sparse CPU updates and GPU primitive numbering across groups."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from os_render import Session, partitions, sparse, store
from os_render.accelerate import _behind_eye
from os_render.scene import Meshes, compile_scene


def sample(count=1027):
    scene = dict(
        assets={"box": dict(box=[1.3, 1.4, 0.9]), "pin": dict(radius=0.5, height=1.0)},
        objects=[
            dict(
                id=str(i),
                asset="pin" if i % 19 == 5 else "box",
                translate=[2 * (i % 32), 2 * (i // 32), 0.1 * (i % 5)],
                material={"color": [0.3, 0.6, 0.1]},
            )
            for i in range(count)
        ],
    )
    for i, obj in enumerate(scene["objects"]):
        if obj["asset"] == "box":
            obj["triangle_faces"] = [i * 6 + j // 2 for j in range(12)]
    return scene


class Partitions(unittest.TestCase):
    def test_support_plane(self):
        s = Session()
        s.request(dict(op="load", scene=sample()))
        group = s._meshes.packed()
        s.request(dict(op="patch", patch={"4": dict(translate=[10, 10, 2.5])}))
        meshes = s._meshes
        changed = meshes.packed()
        expected = np.concatenate([m["vertices"] for m in meshes])
        center = np.array([31.0, 31.0, 0])
        rng = np.random.default_rng(273)
        for forward in [[0.0, 0.0, -1.0], *rng.normal(size=(25, 3))]:
            v = np.array(forward) / np.linalg.norm(forward)
            near = np.min((expected - center) @ v)
            for offset in (-0.75, 0.0, 0.12):
                eye = center + (near + offset) * v
                self.assertEqual(
                    _behind_eye(meshes, changed, eye, v),
                    np.min((expected - eye) @ v) <= 0,
                )
        self.assertIs(changed._data, group.vertices)
        self.assertTrue(changed._edits)

    def test_index_overrides(self):
        rng = np.random.default_rng(73)
        base = rng.normal(size=(30000, 2, 3))
        layer = base
        expected = base.copy()
        for i in range(24):
            ids = np.unique(rng.integers(0, len(base), 32, dtype=np.uint32))
            values = rng.normal(size=(len(ids), 2, 3))
            expected[ids] = values
            layer = sparse.replace(layer, ids, values)
            self.assertIs(layer.base, base)
            ix = rng.integers(0, len(base), (129, 64))
            np.testing.assert_array_equal(layer[ix], expected[ix])
        ids = np.arange(5000)
        layer = sparse.replace(layer, ids, expected[ids])
        np.testing.assert_array_equal(layer, expected)
        self.assertIsInstance(layer, np.ndarray)
        self.assertFalse(layer.flags.writeable)

    def test_sparse_access(self):
        source = sample()
        s = Session()
        s.request(dict(op="load", scene=source))
        old = s._meshes
        dense = old.packed().vertices.copy()
        assert isinstance(old, Meshes)
        rng = np.random.default_rng(409)
        for ids in ([0, 31, 32, 1026], [5, 53, 379], [31, 32], [999, 12, 9]):
            edit = {
                str(i): dict(translate=rng.uniform(-100, 100, 3).tolist()) for i in ids
            }
            for i in ids:
                source["objects"][i].update(edit[str(i)])
            s.request(dict(op="patch", patch=edit))
            active = s._meshes
            self.assertIs(active.positions, old.positions)
            self.assertIs(active.packed()._data, old.packed().vertices)
            reference = compile_scene(source, {}).packed()
            group = active.packed()
            for a, b in [
                (0, 40),
                (23, len(dense)),
                (521, 538),
                (0, 0),
                (len(dense) - 11, len(dense)),
            ]:
                np.testing.assert_array_equal(
                    group.interval(a, b), reference.vertices[a:b]
                )
            ix = rng.integers(0, len(dense), (19, 53, 3), dtype=np.int64)
            np.testing.assert_array_equal(group.take(ix), reference.vertices[ix])
            np.testing.assert_array_equal(group.bounds(), reference.bounds())
            np.testing.assert_array_equal(group.clusters(), reference.clusters())
            self.assertTrue(group._edits)
        np.testing.assert_array_equal(old.packed().vertices, dense)
        np.testing.assert_array_equal(active.packed().vertices, reference.vertices)
        self.assertFalse(group.vertices.flags.writeable)
        self.assertIsNone(group._edits)

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_sharded_device(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        original = sample(513)
        handle = store.publish(original, Path(tmp.name) / "library")["scene"]
        Session().request(dict(op="prepare", scene=handle))
        current = Session()
        self.addCleanup(current.close)
        current.request(dict(op="load", scene=handle))
        camera = dict(
            eye=[31.019, 16.072, 130], target=[31.019, 16.072, 0], up=[0, 1, 0], span=36
        )
        cfg = dict(
            camera=camera,
            size=[447, 233],
            outputs=[
                "object",
                "triangle",
                "weights",
                "world",
                "depth",
                "linear",
                "normal",
                "rgb",
                "face",
            ],
        )
        starts = np.array([0, 63, 109, 255, 378, 506])

        def compare(changed, expected):
            with patch.object(partitions, "boundaries", new=lambda _: starts):
                out = current.device_frame(cfg)
            self.assertEqual(out["gpu_update"]["strategy"], expected)
            self.assertEqual(
                out["acceleration_groups"], dict(count=len(starts), changed=changed)
            )
            with (
                Session() as other,
                patch.object(partitions, "boundaries", new=lambda _: None),
            ):
                rebuilt = other.device_frame(dict(cfg, scene=original))
                self.assertEqual(out["geometry_id"], rebuilt["geometry_id"])
                self.assertEqual(out["ids"], rebuilt["ids"])
                for k, v in rebuilt["arrays"].items():
                    np.testing.assert_array_equal(
                        np.asarray(out["arrays"][k]), np.asarray(v), err_msg=k
                    )
            return out

        first = compare(len(starts), "build")
        saved = np.array(first["arrays"]["depth"], copy=True)
        for indices, delta, changed in [
            ([62, 63, 64, 109, 255, 507], 0.011, 5),
            ([378], 0.026, 1),
            ([106, 107], 0.005, 1),
        ]:
            for i in indices:
                obj = original["objects"][i]
                xyz = obj["translate"].copy()
                xyz[2] += delta
                obj["translate"] = xyz
                current.request(dict(op="patch", patch={str(i): dict(translate=xyz)}))
            compare(changed, "vertex_patch")
        compare(0, "reuse")
        np.testing.assert_array_equal(saved, np.asarray(first["arrays"]["depth"]))
        original["objects"][1]["translate"] = [-5, 0, 0]
        current.request(dict(op="patch", patch={"1": dict(translate=[-5, 0, 0])}))
        compare(len(starts), "build")
