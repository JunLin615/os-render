"""Process fault injection uses only disposable workers belonging to the test."""
import json
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from os_render.durable import Queue, _Broker

REQUEST = dict(scene={"objects": [{"id": "plate", "box": [6, 4, 2]}]},
               outputs=["rgb"], size=[64, 48], memory_mb=256)


def _submit_many(root, number):
    q = Queue(root)
    return [q.submit(REQUEST, agent=str(number), key=f"ticket-{i}") for i in range(8)]


def _fault(root, point):
    queue = Queue(root)
    if point == "claim":
        # Die after SQLite has committed the attempt, before the worker sees it.
        with patch("os_render.durable.Pool.submit", lambda *a, **k: os._exit(31)):
            queue.run(workers=1, drain=True)
    elif point == "sealed":
        with patch.object(_Broker, "publish", lambda *a, **k: os._exit(32)):
            queue.run(workers=1, drain=True)
    elif point == "visible":
        rename = Path.rename

        def crash_after_rename(path, target):
            result = rename(path, target)
            if path.parent.name == "staging":
                os._exit(33)
            return result

        with patch.object(Path, "rename", crash_after_rename):
            queue.run(workers=1, drain=True)


class Durable(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "queue"
        self.q = Queue(self.root)

    def test_clients(self):
        with mp.get_context("spawn").Pool(3) as pool:
            batches = pool.starmap(_submit_many, [(self.root, i) for i in range(3)])
        clients = sum(batches, [])
        self.assertEqual(sum(not j["duplicate"] for j in clients), 1)
        self.assertEqual(len({j["job"] for j in clients}), 1)
        self.assertEqual(self.q.run(drain=True), {"done": 1})
        cached = self.q.submit(REQUEST, key="ticket-1")
        self.assertTrue(cached["duplicate"])
        self.assertEqual(cached["attempt"], 1)
        self.assertTrue((Path(cached["out"]) / "rgb.png").is_file())
        with self.assertRaises(ValueError):
            self.q.submit(dict(REQUEST, exposure=1), key="ticket-1")
        independent = self.q.submit(REQUEST, reuse=False)
        self.assertNotEqual(independent["job"], cached["job"])

    def test_restart(self):
        for point, code in (("claim", 31), ("sealed", 32), ("visible", 33)):
            job = self.q.submit(REQUEST, reuse=False)["job"]
            proc = mp.get_context("spawn").Process(target=_fault, args=(self.root, point))
            proc.start()
            proc.join(20)
            if proc.is_alive():
                proc.kill()
                proc.join()
            self.assertEqual(proc.exitcode, code)
            self.assertFalse(self.q.stats()["broker"])
            self.q.run(workers=1, drain=True)
            done = self.q.wait(job, timeout=5)
            self.assertEqual(done["status"], "done", done)
            self.assertEqual(done["attempt"], 2 if point == "claim" else 1)
            if point == "claim":
                history = self.q.history(job)
                cause = history["events"][2]["detail"]
                self.assertEqual(cause["code"], "BROKER_LOST")
                self.assertTrue(cause["retry_scheduled"])
                self.assertIsNotNone(history["runs"][0]["finished"])
            self.assertEqual(len([event for event in self.q.history(job)["events"]
                                  if event["status"] == "done"]), 1)
            self.assertEqual(done["out"], done["result"]["out"])

    def test_worker_crash(self):
        poll = _Broker.poll
        killed = []

        def kill_once(broker):
            pool = broker.pool
            with pool._cv:
                if not killed and "proc" in pool._slots[0]:
                    worker = pool._slots[0]["proc"]
                    killed.append(worker.pid)
                    worker.kill()
            poll(broker)

        job = self.q.submit(REQUEST)["job"]
        with patch.object(_Broker, "poll", kill_once):
            self.q.run(workers=1, drain=True)
        self.assertTrue(killed)
        result = self.q.wait(job, timeout=5)
        self.assertEqual(result["attempt"], 2)
        self.assertEqual(result["status"], "done")
        history = self.q.history(job)
        cause = history["events"][2]["detail"]
        self.assertEqual(cause["code"], "WORKER_LOST")
        self.assertTrue(cause["retry_scheduled"] and cause["retryable"])
        self.assertIsInstance(cause["exitcode"], int)
        self.assertIsNotNone(history["runs"][0]["finished"])
        self.assertIsNotNone(history["runs"][0]["worker"])
        self.assertEqual([e["status"] for e in history["events"]],
                         ["queued", "running", "queued", "running", "publishing", "done"])

    def test_exhausted_worker_retry(self):
        poll = _Broker.poll
        killed = []

        def end_worker(broker):
            pool = broker.pool
            with pool._cv:
                if not killed and "proc" in pool._slots[0]:
                    worker = pool._slots[0]["proc"]
                    killed.append(worker.pid)
                    worker.kill()
            poll(broker)

        with patch.object(_Broker, "poll", end_worker):
            reply = self.q.apply(REQUEST, retries=0, broker=dict(workers=1))
        self.assertEqual(reply["status"], "failed")
        self.assertEqual(reply["diagnostic"]["code"], "WORKER_LOST")
        self.assertFalse(reply["diagnostic"]["retry_scheduled"])
        self.q.retry(reply["job"])
        self.q.run(workers=1, drain=True)
        self.assertEqual(self.q.status(reply["job"], verify=True)["status"], "done")

    def test_retry_and_integrity(self):
        job = self.q.submit(REQUEST)["job"]
        self.assertEqual(self.q.cancel(job)["status"], "cancelled")
        self.assertEqual(self.q.retry(job)["status"], "queued")
        with self.assertRaises(TimeoutError):
            self.q.wait(job, timeout=.01)
        self.q.run(workers=1, drain=True)
        result = self.q.wait(job, timeout=1)
        with self.assertRaises(ValueError):
            self.q.retry(job)
        (Path(result["out"]) / "rgb.png").write_bytes(b"replaced")
        with self.assertRaises(ValueError):
            self.q.submit(REQUEST)
        with self.assertRaises(ValueError):
            self.q.wait(job, timeout=1)

    def test_isolation(self):
        for q in (dict(REQUEST, scene="mutable.json"), dict(REQUEST, out="x"),
                  dict(REQUEST, cancel="x"), dict(REQUEST, outputs=[]),
                  dict(REQUEST, patch={"plate": {"material": {"texture": "x"}}}),
                  dict(REQUEST, timeline=[dict(out="x")]),
                  dict(REQUEST, timeline=[dict(patch={"plate": {"mesh_npy": {}}})]),
                  dict(REQUEST, seed=None), dict(REQUEST, size=[5000, 5000]),
                  dict(REQUEST, scene={"scene_id": "..", "store": "."})):
            with self.assertRaises(ValueError):
                self.q.submit(q)
        previous = self.root.parent / "already-in-use"
        previous.mkdir()
        (previous / "keep").write_text("keep")
        with self.assertRaises(ValueError):
            Queue(previous)
        self.assertEqual(len(list(previous.iterdir())), 1)
        job = self.q.submit(REQUEST)["job"]
        output = self.root / "results" / job
        output.mkdir()
        marker = output / "keep"
        marker.write_text("keep")
        self.q.run(drain=True)
        self.assertEqual(self.q.status(job)["status"], "failed")
        self.assertEqual(marker.read_text(), "keep")
        with self.assertRaises(FileExistsError):
            self.q.retry(job)

    def test_fairness_and_budget(self):
        a = self.q.submit(REQUEST, agent="a", priority=-1)["job"]
        b = self.q.submit(dict(REQUEST, exposure=.2), agent="a", priority=5)["job"]
        c = self.q.submit(dict(REQUEST, exposure=.1), agent="b", priority=1)["job"]
        too_big = self.q.submit(dict(REQUEST, memory_mb=1024))["job"]
        self.q.run(workers=1, memory_mb=512, drain=True)

        def seq(job):
            return self.q.history(job)["events"][1]["seq"]

        self.assertLess(seq(b), seq(c))
        self.assertLess(seq(c), seq(a))
        self.assertEqual(self.q.status(too_big)["diagnostic"]["code"], "BUDGET")

    def test_active_cancel_and_exclusive_broker(self):
        job = self.q.submit(dict(REQUEST, views=[{}] * 64))["job"]
        stop = threading.Event()
        thread = threading.Thread(target=self.q.run, kwargs=dict(workers=1, stop=stop))
        thread.start()
        try:
            end = time.monotonic() + 10
            while not self.q.status(job)["pid"]:
                self.assertLess(time.monotonic(), end)
                time.sleep(.01)
            self.assertTrue(self.q.stats()["broker"])
            with self.assertRaises(RuntimeError):
                self.q.run(drain=True)
            self.q.cancel(job)
            self.assertEqual(self.q.wait(job, timeout=10)["status"], "cancelled")
            self.assertFalse((self.root / "results" / job).exists())
        finally:
            stop.set()
            thread.join(15)
        self.assertFalse(thread.is_alive())

    def test_rebase_and_query(self):
        jobs = [self.q.submit(q)["job"] for q in (
            dict(REQUEST, op="observe", probes=2, max_images=1, id="plate"),
            dict(REQUEST, op="dataset", outputs=["rgb", "object"], count=2),
            dict(REQUEST, op="query", rays=[dict(origin=[0,0,5], direction=[0,0,-1])]),
            dict(REQUEST, timeline=[{}, {"patch": {"plate": {"translate": [0, 1, 0]}}}]),
        )]
        self.q.run(workers=2, drain=True)
        for job in jobs:
            done = self.q.wait(job, timeout=1)
            self.assertEqual(done["status"], "done", done)
            self.assertNotIn("staging", json.dumps(done))
            for file in Path(done["out"]).rglob("*.json"):
                self.assertNotIn("staging", file.read_text())
            if "manifest" in done["result"]:
                self.assertTrue(Path(done["result"]["manifest"]).is_file())


if __name__ == "__main__":
    unittest.main()
