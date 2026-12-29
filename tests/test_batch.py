import tempfile
import unittest
from pathlib import Path

from os_render import EXAMPLE
from os_render.durable import Queue, execute

Q = dict(scene=EXAMPLE, size=[64, 48], outputs=["rgb"], memory_mb=256)


class Batch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.q = Queue(Path(temp.name) / "queue")

    def test_atomic(self):
        for batch in (
            [],
            [Q] * 257,
            [Q, dict(Q, mode="unknown")],
            [Q, dict(Q, checkpoint_dir="private")],
        ):
            with self.assertRaises(ValueError):
                self.q.submit_many(batch)
        with self.assertRaises(ValueError):
            self.q.submit_many([Q, dict(Q, exposure=1)], keys=["a", "a"])
        self.assertEqual(self.q.stats()["counts"], {})
        self.assertFalse(self.q.submit(dict(Q, exposure=1), key="a")["duplicate"])

    def test_dispatch(self):
        reply = execute(
            self.q,
            dict(op="submit_many", agent="a", requests=[Q, Q, dict(Q, exposure=-1)]),
        )
        self.assertEqual(reply["accepted"], 2)
        self.assertEqual(reply["duplicates"], 1)
        jobs = [x["job"] for x in reply["jobs"]]
        self.assertEqual(self.q.status_many(jobs)["pending"], 2)
        with self.assertRaises(TimeoutError):
            self.q.wait_many(jobs, timeout=0)
        self.q.run(workers=2, cache_slots=2, memory_mb=512, drain=True)
        summary = self.q.wait_many(jobs, timeout=10)
        self.assertEqual(summary["counts"], {"done": 2})
        self.assertTrue(all(row["attempt"] == 1 for row in summary["jobs"]))
        self.assertEqual(self.q.submit_many([Q] * 3)["accepted"], 0)
        self.assertEqual(self.q.status(jobs[0], verify=True)["status"], "done")

    def test_many_verified(self):
        requests = [dict(Q, seed=i) for i in range(10)]
        jobs = [e["job"] for e in self.q.submit_many(requests)["jobs"]]
        self.q.run(drain=True)
        self.assertEqual(self.q.wait_many(jobs)["counts"], {"done": 10})
        self.assertEqual(self.q.submit_many(requests)["duplicates"], 10)
        (self.q.root / "results" / jobs[8] / "rgb.png").write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.q.wait_many(jobs)
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.q.submit_many(requests)

    def test_cancel_interest(self):
        first = self.q.submit(Q, agent="first")["job"]
        self.q.submit_many([Q, Q], agent="second")
        self.assertEqual(self.q.cancel(first, agent="first")["remaining_agents"], 1)
        other = Queue(self.q.root)
        with self.assertRaises(ValueError):
            other.cancel(first, agent="first")
        self.assertEqual(other.status(first)["status"], "queued")
        self.assertEqual(other.cancel(first, agent="second")["status"], "cancelled")
        self.q.retry(first, agent="retry")
        self.assertEqual(self.q.cancel(first, agent="retry")["status"], "cancelled")
