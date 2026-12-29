"""Content-addressed input, rollback, multi-process publication and reuse."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import Session, store
from os_render.jobs import Pool
from os_render.scene import compile_scene


class SharedScenes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.root = self.path / "shared"
        self.scene = {
            "objects": [
                dict(
                    id="a",
                    vertices=[[0, 0, 0], [2, 0, 0], [0, 2, 0]],
                    triangles=[[0, 1, 2]],
                )
            ]
        }

    def test_corruption(self):
        r = store.publish(self.scene, self.root)
        handle = r["scene"]
        self.assertTrue(store.verify(handle)["verified"])
        blob = next((self.root / "blobs").glob("*.npy"))
        data = blob.read_bytes()
        blob.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "checksum"):
            store.verify(handle)
        with self.assertRaisesRegex(ValueError, "checksum"):
            store.read(handle)
        with self.assertRaisesRegex(ValueError, "checksum"):
            store.publish(self.scene, self.root)
        blob.write_bytes(data)
        self.assertTrue(store.verify(handle)["verified"])
        path = next((self.root / "scenes").glob("*.json"))
        path.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "manifest"):
            store.read(handle)
        with self.assertRaises(ValueError):
            store.read(dict(handle, scene_id="../bad"))

    def test_shared(self):
        with Pool(workers=2, memory_mb=2048) as pool:
            jobs = [
                pool.submit(dict(op="publish", scene=self.scene, store=str(self.root)))
                for _ in range(6)
            ]
            replies = [pool.wait(i, 20) for i in jobs]
            self.assertEqual(len({r["pid"] for r in replies}), 2)
            self.assertEqual(sum(r["result"]["manifest_created"] for r in replies), 1)
            self.assertEqual(sum(r["result"]["blobs_created"] for r in replies), 2)
            self.assertEqual(
                len({r["result"]["scene"]["scene_id"] for r in replies}), 1
            )
            handle = replies[0]["result"]["scene"]
            jobs = [
                pool.submit(
                    dict(
                        scene=handle,
                        out=str(self.path / str(i)),
                        size=[128, 96],
                        outputs=["depth", "object"],
                    )
                )
                for i in range(10)
            ]
            draws = [pool.wait(j, 20) for j in jobs]
            self.assertTrue(all(d["status"] == "done" for d in draws), draws)
            self.assertEqual(sum(not d["result"]["scene_reused"] for d in draws), 2)
            data = np.load(self.path / "0/data.npz")
            self.addCleanup(data.close)
            for j in range(1, len(jobs)):
                with np.load(self.path / str(j) / "data.npz") as x:
                    np.testing.assert_array_equal(x["depth"], data["depth"])
        self.assertEqual(store.info(self.root)["blobs"]["partial"], 0)

    def test_mapped_revision(self):
        handle = store.publish(self.scene, self.root)["scene"]
        s = Session()
        r = s.request(dict(op="load", scene=handle))
        self.assertFalse(r["scene_reused"])
        self.assertTrue(s.request(dict(op="load", scene=handle))["scene_reused"])
        self.assertFalse(s._meshes[0]["vertices"].flags.writeable)
        self.assertIsInstance(s._meshes[0]["vertices"], np.memmap)
        with self.assertRaises(ValueError):
            s.request(dict(op="patch", patch={"a": {"parent": "a"}}))
        self.assertEqual(s.scene_id, handle["scene_id"])
        self.assertIsNone(
            s.request(dict(op="patch", patch={"a": dict(translate=[5, 0, 0])}))[
                "scene_id"
            ]
        )
        changed = s.request(dict(op="publish", store=str(self.root)))
        self.assertEqual(changed["blobs_created"], 0)
        self.assertNotEqual(changed["scene"], handle)
        self.assertEqual(s._meshes[0]["vertices"][0, 0], 5.0)
        s.request(dict(op="load", scene=handle))
        self.assertEqual(s._meshes[0]["vertices"][0, 0], 0.0)

    def test_immutable_copy(self):
        obj = self.scene["objects"][0]
        src = {}
        for k in ("vertices", "triangles"):
            v = self.path / (k + ".npy")
            np.save(v, np.asarray(obj[k], float if k == "vertices" else np.int64))
            src[k] = str(v)
        scene = {"objects": [dict(id="a", mesh_npy=src)]}
        handle = store.publish(scene, self.root)["scene"]
        np.save(src["vertices"], np.ones((3, 3)))
        meshes = compile_scene(store.read(handle), {})
        self.assertEqual(meshes[0]["vertices"][0, 0], 0.0)
        self.assertNotEqual(store.publish(scene, self.root)["scene"], handle)

    @unittest.skipUnless(os.name in ("nt", "posix"), "requires an OS resource backend")
    def test_guard(self):
        with Pool(workers=1, worker_limit_mb=3072) as pool:
            r = pool.wait(pool.submit(dict(op="capabilities")), 20)
            self.assertEqual(r["status"], "done", r)
            self.assertIn(r["guard"], ("windows-job-commit", "rlimit-as"))
