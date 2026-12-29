"""Cross-call invariants that protect programmatic consumers."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from os_render import EXAMPLE, Session, store
from os_render.durable import Queue, execute
from os_render.jobs import Pool


class Agent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.q = dict(scene=EXAMPLE, size=[32, 24], memory_mb=128, outputs=["rgb"])

    def test_cooperate(self):
        q = Queue(self.d / "queue")
        heavy = q.submit(dict(self.q, memory_mb=600))["job"]
        reply = execute(
            q, dict(op="apply", request=self.q, broker=dict(workers=1, memory_mb=256))
        )
        self.assertEqual(reply["status"], "done")
        self.assertTrue(reply["broker_runs"])
        self.assertEqual(q.stats()["counts"], {"done": 1, "queued": 1})
        self.assertFalse(q.stats()["broker"])
        self.assertEqual(q.apply(self.q)["broker_runs"], 0)
        with self.assertRaises(TimeoutError):
            q.drive([heavy], timeout=0)
        self.assertEqual(q.drive([heavy])["counts"], {"done": 1})

    def test_job_expiry(self):
        with Pool(workers=1, history=1) as p:
            # Complete the earliest job last. Completion order governs eviction.
            with p._cv:
                low = p.submit(dict(self.q, out=str(self.d / "low")), priority=-1)
                high = p.submit(dict(self.q, out=str(self.d / "high")), priority=1)
                with self.assertRaises(ValueError):
                    p.forget(low)
            self.assertEqual(p.wait(low, 20)["status"], "done")
            self.assertIn(low, p._jobs)
            self.assertNotIn(high, p._jobs)
            self.assertEqual(p.forget(low)["forgotten"], low)
            self.assertEqual(p._jobs, {})

    def test_changes(self):
        opts = dict(
            camera={"eye": [0, 0, 10], "target": [0, 0, 0], "span": 8},
            size=[64, 64],
            outputs=["rgb", "object", "depth"],
        )
        left = dict(id="x", box=[2, 2, 2], translate=[-2, 0, 0])
        right = dict(id="y", box=[2, 2, 2], translate=[2, 0, 0])
        s = Session()
        queue = Queue(self.d / "spool")
        a = queue.apply(dict(opts, scene=dict(objects=[left, right])))
        b = queue.apply(dict(opts, scene=dict(objects=[right, left]), storage="npy"))
        q = dict(op="compare", before=a["out"], after=b["out"])
        diff = s.request(q)
        self.assertEqual(diff["pixels"], 0)
        self.assertIsNone(diff["diff"])
        with self.assertRaises(ValueError):
            s.request(dict(q, out=b["out"]))
        queue.status_many([a["job"], b["job"]], verify=True)
        moved = dict(id="y", box=[2, 2, 2], translate=[2, 0, 1])
        dest = self.d / "moved"
        s.request(
            dict(opts, scene=dict(objects=[moved, left]), out=str(dest), storage="npy")
        )
        summary = s.request(dict(q, after=str(dest), channels=["object", "depth"]))
        self.assertEqual(summary["changes"], dict(object=0, depth=256))
        self.assertEqual(summary["affected"]["after"], [dict(id="y", pixels=256)])
        self.assertTrue(Path(summary["diff"]).is_file())
        with self.assertRaises(ValueError):
            s.request(dict(q, depth_atol=-1))

    def test_revision(self):
        s = Session()
        for k in ("hits", "object"):
            s.request(dict(self.q, outputs=[k], out=str(self.d / k)))
            old = dict(op="pick", out=str(self.d / k), pixel=[16, 12])
            s.request(dict(old, scene=EXAMPLE))
            changed = dict(
                objects=[dict(id="block", box=[4, 3, 2], translate=[0, 0, 2])]
            )
            with self.assertRaisesRegex(ValueError, "stale"):
                s.request(dict(old, scene=changed))

    def test_face_ids(self):
        for wrong in (
            [1.1] * 12,
            [2] * 13,
            [True] * 12,
            [2**63] * 12,
            [[1]] * 12,
            [-2] * 12,
        ):
            o = dict(id="one", box=[1, 1, 1], triangle_faces=wrong)
            scene = dict(
                objects=[o, dict(id="two", box=[1, 1, 1], triangle_faces=[21] * 12)]
            )
            for source in [scene, store.publish(scene, self.d / "shared")["scene"]]:
                with self.assertRaisesRegex(ValueError, "triangle_faces"):
                    Session().request(dict(op="load", scene=source))

    def test_mapped_patch(self):
        mesh = dict(
            id="a",
            vertices=[[0, 0, 0], [2, 0, 0], [0, 2, 0]],
            triangles=[[0, 1, 2]],
            triangle_faces=[7],
        )
        scene = dict(objects=[mesh])
        handle = store.publish(scene, self.d / "store")["scene"]
        Session().request(dict(op="prepare", scene=handle))
        change = {"a": dict(vertices=[[0, 0, 2], [2, 0, 2], [0, 2, 2]])}
        alt = dict(
            assets={"plate": mesh},
            objects=[dict(id="a", asset="plate", triangle_faces=[7])],
        )
        ids = []
        for source in (
            scene,
            handle,
            alt,
            store.publish(alt, self.d / "store")["scene"],
        ):
            s = Session()
            s.request(dict(op="load", scene=source))
            s.request(dict(op="patch", patch=change))
            self.assertEqual(s._meshes[0]["vertices"][0, 2], 2)
            ids.append(s._identity(s._meshes))
            self.assertEqual(s.scene["objects"][0]["triangle_faces"], [7])
            h = s.request(dict(op="publish", store=str(self.d / "store")))["scene"]
            copy = Session()
            copy.request(dict(op="load", scene=h))
            self.assertEqual(copy._identity(copy._meshes), ids[-1])
            s.request(dict(op="patch", patch={"a": dict(triangles=[[0, 2, 1]])}))
            self.assertNotIn("triangle_faces", s.scene["objects"][0])
            self.assertEqual(s._meshes[0]["triangles"][0].tolist(), [0, 2, 1])
        self.assertEqual(len(set(ids)), 1)

    def test_budgets(self):
        s = Session()
        q = dict(self.q, out=str(self.d / "out"), max_pixels=1024)
        plan = s.request(dict(q, op="estimate", region=[0, 0, 8, 12], scale=2))
        self.assertEqual(plan["size"], [16, 24])
        for change in (
            dict(region=[0, 0, 30, 22], scale=2),
            dict(crop=[0, 0, 4096, 4096]),
            dict(crop=[1.2, 2, 3, 5]),
            dict(timeline=[dict(max_pixels=1048576)]),
        ):
            with self.assertRaises(ValueError):
                s.request(dict(q, **change))
        for option, exc in [
            (dict(memory_mb=0), MemoryError),
            (dict(timeout=0), TimeoutError),
            (dict(max_pixels=512), ValueError),
            (dict(cancel=str(self.d)), InterruptedError),
        ]:
            with self.assertRaises(exc):
                s.request(dict(scene=EXAMPLE, op="best", id="block", **option))
        v = self.d / "v.npy"
        f = self.d / "f.npy"
        vertices = np.zeros((65536, 3))
        vertices[:3] = np.eye(3)
        np.save(v, vertices)
        np.save(f, np.array([[0, 1, 2]]))
        q = dict(
            self.q,
            memory_mb=1,
            scene=dict(
                objects=[
                    dict(id="a", mesh_npy={"vertices": str(v), "triangles": str(f)})
                ]
            ),
        )
        self.assertFalse(s.request(dict(q, op="estimate"))["fits_ram_estimate"])
        with self.assertRaises(MemoryError):
            s.request(dict(q, out=str(self.d / "skip")))
        s._clear()

    def test_racing_file(self):
        import os

        if os.name != "nt":
            self.skipTest("NTFS sharing semantics")
        from os_render import spatial

        with patch.object(
            spatial, "_read_index", side_effect=[PermissionError(), 42]
        ) as f:
            self.assertEqual(spatial._load(None, None, 0, lambda: None), 42)
            self.assertEqual(f.call_count, 2)
