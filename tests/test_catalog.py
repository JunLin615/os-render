"""Exercise indexed source rows through public APIs, including damage and fallback."""

import copy
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from os_render import Session, frame_objects, store


def grid():
    scene = dict(
        schema="os-render/1",
        units="mm",
        source={"revision": "A", "label": "零件"},
        assets={"tile": {"box": [1.1, 1.2, 0.9]}},
        objects=[
            dict(
                id=f"id-{i}",
                asset="tile",
                class_id=i % 127,
                translate=[2 * (i % 64), 2 * (i // 64), 0.1 * (i % 7)],
            )
            for i in range(4096)
        ],
    )
    scene["objects"][0]["translate"] = [-0.0, 0, 0.0]
    scene["objects"][98]["id"] = '轴},{"asset":"fake","objects":[{"asset": 末'
    scene["objects"][4095]["class_id"] = 65535
    return scene


class Catalog(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = grid()
        self.cfg = dict(
            size=[148, 136],
            outputs=["object", "depth", "rgb", "face", "world", "triangle"],
            object_table="auto",
            camera=dict(eye=[63, 63, 280], target=[63, 63, 0], up=[0, 1, 0], span=131),
        )

    def prepare(self, scene):
        h = store.publish(scene, self.root / "library")["scene"]
        with Session() as s:
            r = s.request(dict(op="prepare", scene=h))
        return h, r

    def test_roundtrip(self):
        handle, pre = self.prepare(self.scene)
        self.assertGreater(pre["record_bytes"], 0)
        self.assertTrue(store.verify(handle)["verified"])
        self.assertEqual(store.read(handle), self.scene)
        with Session() as s:
            info = s.request(dict(op="load", scene=handle))
            self.assertEqual(info["records"], "indexed")
            self.assertEqual(store.canonical(s.scene), store.canonical(self.scene))
            self.assertEqual(copy.deepcopy(s.scene), self.scene)
            a = self.root / "first"
            s.request(dict(self.cfg, out=a))
            self.assertEqual(
                [row["id"] for row in frame_objects(a)],
                [row["id"] for row in self.scene["objects"]],
            )
            for i in (0, 98, 4095):
                edit = dict(translate=[22 + i % 11, 51 + i % 23, 2])
                target = self.scene["objects"][i]
                change = s.request(dict(op="patch", patch={target["id"]: edit}))
                self.assertEqual(change["records"], "indexed")
                target.update(edit)
            b = self.root / "revised"
            c = self.root / "rebuild"
            s.request(dict(self.cfg, out=b))
            Session().request(dict(self.cfg, scene=self.scene, out=c))
            with np.load(b / "data.npz") as x, np.load(c / "data.npz") as y:
                for k in x.files:
                    np.testing.assert_array_equal(x[k], y[k])
            self.assertEqual(
                json.loads((b / "frame.json").read_text())["geometry_id"],
                json.loads((c / "frame.json").read_text())["geometry_id"],
            )
            s.request(dict(op="snapshot", out=self.root / "snapshot.json"))
            self.assertEqual(
                (self.root / "snapshot.json").read_bytes(), store.canonical(self.scene)
            )
            again = s.request(dict(op="publish", store=self.root / "second"))["scene"]
            self.assertEqual(store.read(again), self.scene)
            d = self.root / "data"
            s.request(
                dict(
                    self.cfg,
                    op="dataset",
                    views=[self.cfg["camera"]],
                    out=d,
                    mask_format="npy32",
                )
            )
            poses = np.load(d / "poses.npy")
            np.testing.assert_array_equal(
                np.load(d / "classes.npy"),
                [0, *[o["class_id"] for o in self.scene["objects"]]],
            )
            np.testing.assert_array_equal(
                poses[1:, :3, 3], [o["translate"] for o in self.scene["objects"]]
            )
            change = s.request(
                dict(op="patch", patch={"id-1": dict(material=dict(color=[1, 0, 0]))})
            )
            self.assertEqual(change["records"], "inline")
            self.assertEqual(s.scene["objects"][1]["material"]["color"], [1, 0, 0])

    def test_prefix_invalidation(self):
        # Revisions on either side of a 16K boundary, some unobserved.
        source = dict(
            assets={"tile": dict(box=[1, 1, 1])},
            objects=[
                dict(id=str(i), asset="tile", translate=[i, 0, 0]) for i in range(33000)
            ],
        )
        handle, _ = self.prepare(source)
        with Session() as s:
            s.request(dict(op="load", scene=handle))
            for changed in (
                [],
                [32999],
                [32000, 0],
                [16384, 16383],
                [1001, 1002, 32768],
            ):
                for i in changed:
                    change = dict(translate=[i, 2 + i % 3, 0])
                    source["objects"][i].update(change)
                    s.request(dict(op="patch", patch={str(i): change}))
                digest = s._identity(s._meshes)
                # Recompute from every leaf without block or prefix reuse.
                self.assertEqual(digest, s._identity(list(s._meshes)))

    def test_repair(self):
        handle, pre = self.prepare(self.scene)
        row = next((self.root / "library" / "prepared").glob("*.rows"))
        original = row.read_bytes()
        row.write_bytes(original[:-35] + b"x" * 35)
        with Session() as s:
            state = s.request(dict(op="load", scene=handle))
            self.assertEqual(state["records"], "inline")
            self.assertEqual(state["prepared"], "mmap")
            self.assertEqual(
                s.request(dict(op="prepare"))["record_bytes"], pre["record_bytes"]
            )
        self.assertEqual(row.read_bytes(), original)
        with Session() as s:
            self.assertEqual(
                s.request(dict(op="load", scene=handle))["records"], "indexed"
            )
        p = Path(handle["store"]) / "scenes" / (handle["scene_id"] + ".json")
        p.write_bytes(p.read_bytes()[:-1] + b"x")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            Session().request(dict(op="load", scene=handle))

    def test_mesh_and_fallback(self):
        self.scene["assets"]["tile"] = dict(
            vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], triangles=[[0, 1, 2]]
        )
        h, r = self.prepare(self.scene)
        self.assertGreater(r["record_bytes"], 0)
        with Session() as s:
            state = s.request(dict(op="load", scene=h))
            self.assertEqual(state["records"], "indexed")
            self.assertEqual(store.canonical(s.scene), store.canonical(store.read(h)))
            self.assertEqual(
                s.request(dict(op="prepare"))["geometry_id"], r["geometry_id"]
            )
        self.scene["objects"][34].update(instance_path=["rack", "bolt"])
        _, r = self.prepare(self.scene)
        self.assertEqual(r["record_bytes"], 0)

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_gpu(self):
        h, _ = self.prepare(self.scene)
        cfg = dict(
            self.cfg, include_ids=False, outputs=[*self.cfg["outputs"], "linear"]
        )
        with Session() as s, Session() as fresh:
            s.request(dict(op="load", scene=h))
            self.scene["objects"][530].update(translate=[36, 16, 0.31])
            actual = s.device_frame(
                dict(cfg, patch={"id-530": dict(translate=[36, 16, 0.31])})
            )
            ref = fresh.device_frame(dict(cfg, scene=self.scene))
            self.assertEqual(actual["geometry_id"], ref["geometry_id"])
            for name, values in actual["arrays"].items():
                np.testing.assert_array_equal(
                    np.asarray(values), np.asarray(ref["arrays"][name])
                )
