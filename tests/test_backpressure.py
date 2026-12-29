"""Cooperative batch admission under load. No background broker is needed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from os_render import EXAMPLE
from os_render.durable import Queue, QueueFull, execute


class Backpressure(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.q = Queue(t.name)
        self.req = dict(scene=EXAMPLE, size=[32, 24], outputs=["rgb"], memory_mb=128)
        self.cfg = dict(workers=2, memory_mb=256)

    @patch("os_render.durable._CAPACITY", 4)
    def test_atomic_and_resident(self):
        backlog = [dict(self.req, seed=i) for i in range(4)]
        self.q.submit_many(backlog, agent="a")
        request = [dict(self.req, seed=i) for i in (5, 5, 3, 6)]
        keys = ["foo", "foo", None, "bar"]
        with self.assertRaises(QueueFull):
            self.q.submit_many(request, keys=keys, agent="b")
        with self.q._db() as db:
            for table in ("jobs", "interests", "events"):
                self.assertEqual(
                    db.execute("SELECT count(*) FROM " + table).fetchone()[0], 4
                )
            self.assertFalse(db.execute("SELECT 1 FROM bindings").fetchone())
        result = execute(
            self.q,
            dict(
                op="apply_many",
                requests=request,
                keys=keys,
                agent="b",
                broker=self.cfg,
                timeout=30,
            ),
        )
        self.assertEqual(result["counts"], {"done": 3})
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(result["duplicates"], 2)
        self.assertEqual(result["broker_runs"], 1)
        self.assertTrue(result["backpressure"])
        self.assertEqual(
            [j["duplicate"] for j in result["jobs"]], [False, True, True, False]
        )
        self.assertEqual(result["jobs"][0]["job"], result["jobs"][1]["job"])
        again = self.q.apply_many(request, keys=keys)
        self.assertEqual((again["broker_runs"], again["duplicates"]), (0, 4))
        p = Path(self.q.status(again["jobs"][0]["job"])["out"])
        (p / "rgb.png").write_bytes(b"x")
        with self.assertRaises(ValueError):
            self.q.apply_many(request, keys=keys)

    @patch("os_render.durable._CAPACITY", 2)
    def test_no_room(self):
        jobs = [dict(self.req, seed=i, memory_mb=512) for i in range(2)]
        self.q.submit_many(jobs)
        with self.assertRaisesRegex(TimeoutError, "not submitted"):
            self.q.apply(self.req, timeout=0)
        with self.assertRaises(QueueFull):
            self.q.apply(self.req, broker=self.cfg)
        self.assertEqual(self.q.stats()["counts"], {"queued": 2})
        self.assertFalse(self.q.stats()["broker"])
        self.assertEqual(self.q.apply(self.req)["status"], "done")
        self.assertEqual(self.q.stats()["counts"], {"done": 3})

    @patch("os_render.durable._CAPACITY", 3)
    def test_duplicates_and_errors(self):
        requests = [dict(self.req, seed=99), dict(self.req, seed=100)]
        with self.assertRaises(ValueError):
            self.q.apply_many(requests, keys=["one", "one"])
        self.assertEqual(self.q.stats()["counts"], {})
        with self.assertRaises(ValueError):
            self.q.apply_many(requests, timeout=-1)
        self.assertEqual(self.q.stats()["counts"], {})
        group = self.q.apply_many(
            requests + [requests[0]], reuse=False, broker=self.cfg
        )
        self.assertEqual(group["counts"], {"done": 3})
        self.assertEqual(group["accepted"], 3)
        self.assertFalse(group["backpressure"])
        self.assertTrue(all(row["attempt"] == 1 for row in group["jobs"]))

    def test_share_only_compatible_backlog(self):
        requests = [dict(self.req, seed=i) for i in range(24)]
        heavy = self.q.submit(dict(self.req, memory_mb=512))["job"]
        with self.assertRaises(ValueError):
            self.q.apply_many(requests, broker={"share_seconds": False})
        self.assertEqual(self.q.stats()["counts"], {"queued": 1})
        first = self.q.submit_many(requests)["jobs"][0]["job"]
        self.q.drive([first], workers=1, memory_mb=256, share_seconds=30)
        self.assertEqual(self.q.stats()["counts"], {"done": 24, "queued": 1})
        self.assertEqual(self.q.status(heavy)["status"], "queued")
        self.assertFalse(self.q.stats()["broker"])

    def test_rejected_configuration_leaves_no_interest(self):
        for opts in [
            dict(workers=0),
            dict(memory_mb="64"),
            dict(cache_slots=19),
            dict(worker_limit_mb=-1),
            dict(gpu_indices=[]),
            dict(gpu_indices=[0, 0]),
        ]:
            with self.subTest(opts=opts):
                with self.assertRaises(ValueError):
                    self.q.apply_many(
                        [self.req, dict(self.req, seed=7)], keys=["x", "y"], broker=opts
                    )
                with self.assertRaises(ValueError):
                    self.q.apply(self.req, key="z", broker=opts)
                self.assertEqual(self.q.stats()["counts"], {})
        with self.q._db() as db:
            for name in ("bindings", "events", "interests", "inputs", "jobs"):
                self.assertEqual(
                    db.execute("SELECT count(*) FROM " + name).fetchone()[0], 0
                )

    def test_no_extra_claim_after_completion(self):
        ids = [
            r["job"]
            for r in self.q.submit_many([dict(self.req, seed=i) for i in range(20)])[
                "jobs"
            ]
        ]
        self.q.drive(ids[:1], workers=1, memory_mb=128)
        end = self.q.status(ids[0])["updated"]
        for job in ids[1:]:
            for run in self.q.history(job)["runs"]:
                self.assertLessEqual(run["claimed"], end)
        self.assertGreater(self.q.stats()["counts"]["queued"], 0)
