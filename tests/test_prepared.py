"""Shared transforms preserve scene identity and can be safely discarded."""

import gc
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import Session, store
from os_render.durable import Queue
from os_render.jobs import Pool


class Prepared(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.scene = dict(
            assets={"part": dict(box=[2, 1, 1])},
            objects=[
                dict(id="root", group=True, translate=[1, 2, 0]),
                dict(id="off", hidden=True, asset="part"),
                dict(id="one", asset="part", parent="root"),
                dict(id="two", asset="part", translate=[3, 1, 0]),
                dict(id="three", box=[2, 1, 1], translate=[-3, 0, 0]),
                dict(
                    id="four",
                    vertices=[[0, 0, 0], [1, 0, 0], [1, -1, 0]],
                    triangles=[[0, 1, 2]],
                    triangle_faces=[92],
                ),
            ],
        )
        self.h = store.publish(self.scene, self.root / "store")["scene"]

    def test_map_patch(self):
        a = Session()
        self.assertEqual(a.request(dict(op="load", scene=self.h))["prepared"], "absent")
        created = a.request(dict(op="prepare", spatial=True))
        self.assertTrue(created["created"])
        self.assertEqual(created["objects"], 4)
        b = Session()
        self.assertEqual(b.request(dict(op="load", scene=self.h))["prepared"], "mmap")
        self.assertFalse(b.request(dict(op="prepare"))["created"])
        self.assertTrue(
            np.shares_memory(b._meshes[1]["vertices"], b._meshes.packed().vertices)
        )
        self.assertFalse(b._meshes[0]["vertices"].flags.writeable)
        for patch in (
            {},
            {"one": dict(material={"color": [0.8, 0.1, 0.1]})},
            {"root": dict(translate=[3, 4, 0])},
            {"two": dict(translate=[0.1, 0, 0])},
            {"four": dict(translate=[0.4, 0.3, 0.1])},
            {"three": dict(box=[1, 1, 1])},
        ):
            outputs = []
            hashes = []
            for label, s in [("a", a), ("b", b)]:
                folder = self.root / label
                q = dict(
                    size=[86, 70],
                    out=str(folder),
                    outputs=["object", "face", "depth", "weights", "triangle", "rgb"],
                )
                if patch:
                    q["patch"] = patch
                s.request(q)
                with np.load(folder / "data.npz") as data:
                    outputs.append(dict(data))
                hashes.append(
                    json.loads((folder / "frame.json").read_text())["geometry_id"]
                )
            for k in outputs[0]:
                np.testing.assert_array_equal(outputs[0][k], outputs[1][k])
            self.assertEqual(*hashes)
            if not patch:
                self.assertEqual(hashes[0], created["geometry_id"])
        with self.assertRaises(ValueError):
            b.request(dict(op="prepare"))
        a._clear()
        b._clear()

    def test_corrupt_cache(self):
        s = Session()
        first = s.request(dict(op="prepare", scene=self.h))
        self.assertTrue(first["created"])
        path = next((self.root / "store/prepared").glob("*.pack"))
        path.write_bytes(path.read_bytes()[:-1] + bytes([37]))
        other = Session()
        self.assertEqual(
            other.request(dict(op="load", scene=self.h))["prepared"], "invalid"
        )
        self.assertTrue(other.request(dict(op="prepare"))["created"])
        last = Session().request(dict(op="prepare", scene=self.h))
        self.assertFalse(last["created"])
        self.assertEqual(last["geometry_id"], first["geometry_id"])
        gc.collect()

    def test_revalidate(self):
        s = Session()
        s.request(dict(op="load", scene=self.h))
        old = s.scene_id
        db = Queue(self.root / "jobs")
        db.submit(dict(scene=self.h, outputs=["rgb"]))
        path = next((self.root / "store/scenes").glob("*.json"))
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            s.request(dict(op="load", scene=self.h))
        self.assertEqual(s.scene_id, old)
        with self.assertRaisesRegex(ValueError, "checksum"):
            db.submit(dict(scene=self.h))
        with self.assertRaisesRegex(ValueError, "checksum"):
            s.request(dict(op="estimate"))

    def test_concurrent(self):
        with Pool(workers=3, memory_mb=3072) as pool:
            jobs = [
                pool.submit(dict(op="prepare", scene=self.h, spatial=True))
                for _ in range(6)
            ]
            rows = [pool.wait(job, 30) for job in jobs]
            self.assertTrue(all(row["status"] == "done" for row in rows), rows)
            self.assertEqual(sum(row["result"]["created"] for row in rows), 1)
            self.assertEqual(
                sum(row["result"]["spatial"]["cache"] == "created" for row in rows), 1
            )
            self.assertEqual(len(set(row["result"]["geometry_id"] for row in rows)), 1)
        self.assertEqual(store.info(self.root / "store")["prepared"]["partial"], 0)
