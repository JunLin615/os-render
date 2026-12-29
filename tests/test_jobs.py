import tempfile
import time
import unittest
from pathlib import Path

from os_render.jobs import Pool


class TestPool(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.scene = {"objects": [{"id": "a", "box": [1, 2, 3]}]}

    def frame(self, name):
        return dict(scene=self.scene, size=[48, 48], out=str(self.path / name))

    def running(self, p, job):
        start = time.monotonic()
        while p.status(job)["status"] == "queued":
            self.assertLess(time.monotonic() - start, 5)
            time.sleep(0.005)
        self.assertEqual(p.status(job)["status"], "running")

    def test_order_admission_cancel(self):
        with Pool(workers=1, capacity=4, memory_mb=512) as p:
            first = p.submit(self.frame("first"))
            self.running(p, first)
            with self.assertRaises(FileExistsError):
                p.submit(self.frame("first/child"))
            with self.assertRaises(MemoryError):
                p.submit(dict(self.frame("x"), memory_mb=1024))
            low = p.submit(self.frame("low"), priority=-1)
            high = p.submit(self.frame("high"), priority=10)
            extra = p.submit(self.frame("extra"))
            with self.assertRaises(RuntimeError):
                p.submit(self.frame("full"))
            self.assertEqual(p.cancel(extra)["status"], "cancelled")
            self.assertEqual(p.wait(first, 15)["status"], "done")
            self.assertEqual(p.wait(high, 15)["status"], "done")
            self.assertLess(p.status(high)["sequence"], p.wait(low, 15)["sequence"])

    def test_recovery(self):
        with Pool(workers=1) as p:
            a = p.submit(self.frame("stop"), session="a")
            b = p.submit(dict(op="patch", patch={}), session="a")
            self.running(p, a)
            self.assertEqual(p.cancel(a)["status"], "cancelled")
            self.assertEqual(p.wait(b, 15)["error"], "SessionLost")
            c = p.submit(self.frame("late"), timeout=0.001)
            self.assertEqual(p.wait(c, 15)["status"], "timeout")
            d = p.submit(self.frame("crash"))
            self.running(p, d)
            with p._cv:
                p._slots[0]["proc"].kill()
            crashed = p.wait(d, 15)
            self.assertEqual(crashed["status"], "crashed")
            self.assertEqual(crashed["code"], "WORKER_LOST")
            self.assertTrue(crashed["retryable"])
            self.assertIsInstance(crashed["exitcode"], int)
            self.assertEqual(
                p.wait(p.submit(self.frame("fresh")), 15)["status"], "done"
            )

    def test_sessions(self):
        with Pool(workers=2) as p:
            a = p.submit(self.frame("a"), session="a")
            b = p.submit(self.frame("b"), session="b")
            c = p.submit(
                dict(out=str(self.path / "c"), size=[48, 48]), session="a", priority=9
            )
            ar, br, cr = [p.wait(j, 15) for j in [a, b, c]]
            self.assertEqual(["done"] * 3, [r["status"] for r in [ar, br, cr]])
            self.assertNotEqual(ar["pid"], br["pid"])
            self.assertEqual(ar["pid"], cr["pid"])
            self.assertGreater(cr["result"]["reused"], 0)
            fresh = p.wait(p.submit(dict(op="patch", patch={})), 10)
            self.assertEqual(fresh["status"], "failed")
            p.wait(p.submit(dict(op="release"), session="a"), 10)
            self.assertNotIn("a", p.stats()["sessions"])
