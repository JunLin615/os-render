"""Integration tests use real process workers and private scratch directories."""

import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from os_render import Session, store
from os_render._publication import LockBusy, seal
from os_render.durable import Queue, execute
from os_render.jobs import Pool


class Placement(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.q = Queue(self.root / "queue")
        self.handles = [
            store.publish(
                {"objects": [{"id": str(n), "box": [2, 2, n]}]}, self.root / "shared"
            )["scene"]
            for n in [1, 2, 3]
        ]
        self.cfg = dict(
            op="query",
            device="auto",
            memory_mb=256,
            rays=[dict(origin=[0, 0, 7], direction=[0, 0, -1])],
        )

    def test_affinity_crash_and_lru(self):
        with Pool(workers=2, cache_slots=1) as pool:

            def query(i):
                job = pool.submit(dict(self.cfg, scene=self.handles[i]))
                record = pool.wait(job, 15)
                self.assertEqual(record["status"], "done", record)
                self.assertEqual(record["result"]["backend"], "cpu-float64")
                return record

            a, b = query(0), query(1)
            self.assertNotEqual(a["pid"], b["pid"])
            for i in [0, 1, 1, 0]:
                r = query(i)
                self.assertTrue(r["cache_hit"])
                self.assertEqual(r["pid"], (a, b)[i]["pid"])
            stats = pool.stats()["workers"]
            self.assertEqual(sum(w["cache_hits"] for w in stats), 4)
            self.assertEqual(sum(w["cache_misses"] for w in stats), 2)
            # Oldest idle entry is evicted. A worker exit clears its residents.
            self.assertEqual(query(2)["pid"], b["pid"])
            with pool._cv:
                proc = pool._slots[a["worker"]]["proc"]
                proc.kill()
                proc.join(5)
            new = query(0)
            self.assertFalse(new["cache_hit"])
            self.assertNotEqual(new["pid"], a["pid"])
            self.assertNotIn("affinity", new)

    def test_auto_and_strict(self):
        req = dict(self.cfg, scene=self.handles[0], device="cuda")
        with self.assertRaisesRegex(ValueError, "float64"):
            Session().request(req)
        with self.assertRaisesRegex(ValueError, "float64"):
            self.q.submit(req)
        with Pool() as pool, self.assertRaisesRegex(ValueError, "float64"):
            pool.submit(req)

    def test_output_overlap(self):
        cfg = dict(self.cfg, scene=self.handles[0])
        a = self.q.submit(cfg)["job"]
        b = self.q.submit(dict(cfg, seed=3))["job"]
        blocked, release = threading.Event(), threading.Event()

        def slow(stage, final, row, result):
            if row["job"] == a:
                blocked.set()
                if not release.wait(20):
                    raise RuntimeError("test overlap timed out")
            return seal(stage, final, row, result)

        with patch("os_render.durable.seal", slow), ThreadPoolExecutor(1) as executor:
            broker = executor.submit(self.q.run, workers=1, memory_mb=256, drain=True)
            try:
                self.assertTrue(blocked.wait(10))
                self.assertEqual(self.q.wait(b, timeout=10)["status"], "done")
                stats = self.q.stats()
                self.assertEqual(stats["reserved_mb"], 0)
                self.assertEqual([j["job"] for j in stats["sealing"]], [a])
                with self.assertRaises(LockBusy):
                    self.q.reclaim([b])
                self.assertEqual(self.q.cancel(a)["status"], "cancelling")
            finally:
                release.set()
            self.assertEqual(broker.result(timeout=10), {"cancelled": 1, "done": 1})
        self.assertFalse((self.q.root / "results" / a).exists())
        self.assertEqual(self.q.history(b)["runs"][0]["cache_hit"], 1)
        self.assertEqual(self.q.history(a)["runs"][0]["cache_hit"], 0)
        self.assertEqual(self.q.status(b)["lane"], "cpu")
        with self.assertRaisesRegex(ValueError, "completed"):
            self.q.reclaim([a], dry_run=False)
        self.q.retry(a)
        self.q.run(drain=True)
        self.assertEqual(len(self.q.history(a)["runs"]), 2)
        self.assertGreater(self.q.reclaim([a])["files"], 0)
        self.assertEqual(self.q.reclaim([b])["files"], 0)
        self.q.reclaim([a], dry_run=False)
        self.assertEqual(list((self.q.root / "staging").iterdir()), [])

    def test_scratch_only(self):
        req = dict(
            scene=self.handles[1],
            size=[48, 48],
            outputs=["rgb"],
            views=[dict(view="top"), dict(view="front")],
        )
        a = self.q.apply(req)["job"]
        b = self.q.apply(dict(req, seed=9))["job"]
        summary = execute(self.q, dict(op="reclaim", jobs=[a, a]))
        self.assertTrue(summary["dry_run"])
        self.assertGreater(summary["bytes"], 0)
        scratch = self.q.root / "checkpoints" / a
        sentinel = self.root / "sentinel"
        sentinel.write_bytes(b"preserve")
        linked = scratch / "link"
        os.link(sentinel, linked)
        with self.assertRaisesRegex(ValueError, "hard link"):
            self.q.reclaim([a], dry_run=False)
        linked.unlink()
        self.assertEqual(sentinel.read_bytes(), b"preserve")
        path = self.q.root / "results" / b / "request.json"
        payload = path.read_bytes()
        path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.q.reclaim([a, b], dry_run=False)
        self.assertEqual(self.q.reclaim([a]), summary)
        path.write_bytes(payload)
        actual = self.q.reclaim([a], dry_run=False)
        self.assertEqual(actual, {**summary, "dry_run": False})
        self.assertEqual(self.q.reclaim([a])["bytes"], 0)
        self.assertGreater(self.q.reclaim([b])["bytes"], 0)
        self.assertEqual(self.q.status(a, verify=True)["status"], "done")
        self.assertTrue(self.q.submit(req)["duplicate"])
