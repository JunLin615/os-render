"""File submission, worker loss and per-device coordination without a physical GPU."""

import json
import multiprocessing as mp
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np

from os_render import capabilities, gpu_gate
from os_render.durable import Queue


def hold(key, conn):
    with gpu_gate._hold(key, lambda: None):
        conn.send(True)
        conn.recv()


class Admission(unittest.TestCase):
    def setUp(self):
        self.key = "test-" + uuid.uuid4().hex

    def owner(self):
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=hold, args=(self.key, child))
        proc.start()
        child.close()

        def cleanup():
            if proc.is_alive():
                proc.kill()
            proc.join(10)
            parent.close()

        self.addCleanup(cleanup)
        self.assertTrue(parent.poll(30) and parent.recv())
        return proc

    def test_interrupted_owner(self):
        proc = self.owner()
        calls = []

        def check():
            calls.append(True)
            if len(calls) == 2:
                proc.kill()
                proc.join(10)
                self.assertIsNotNone(proc.exitcode)

        with gpu_gate._hold(self.key, check) as receipt:
            self.assertTrue(receipt["contended"])
            self.assertEqual(receipt["abandoned"], os.name == "nt")
        with gpu_gate._hold(self.key, lambda: None) as fresh:
            self.assertFalse(fresh["contended"])

    def test_separate_cards_and_cancellation(self):
        self.owner()
        with gpu_gate._hold(self.key + "-other", lambda: None) as receipt:
            self.assertFalse(receipt["contended"])
        calls = []

        def check():
            calls.append(True)
            if len(calls) == 2:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            with gpu_gate._hold(self.key, check):
                self.fail("entered occupied card")

    def test_nested_scope_and_release(self):
        @gpu_gate.scoped
        def inner():
            return gpu_gate.acquire(lambda: None)

        @gpu_gate.scoped
        def outer():
            self.assertIs(inner(), inner())
            raise ValueError("simulated render failure")

        with patch.object(gpu_gate, "device_key", return_value=self.key) as key:
            with self.assertRaises(ValueError):
                outer()
            self.assertEqual(key.call_count, 1)
            self.assertFalse(inner()["contended"])
            self.assertEqual(key.call_count, 2)


class FileJobs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.q = Queue(self.root / "shared")
        self.request = self.root / "输入 空间" / "request.json"
        self.request.parent.mkdir()
        self.data = dict(
            out="ignored",
            checkpoint_dir="other",
            outputs=["object", "depth"],
            size=[40, 32],
            scene=dict(objects=[dict(id="box", box=[2, 2, 2])]),
        )

    def send(self, **kw):
        self.request.write_text(json.dumps(self.data), encoding="utf-8-sig")
        return self.q.apply_file(self.request, **kw)

    def test_path_resolution_and_snapshot(self):
        source = self.request.parent / "models"
        source.mkdir()
        np.save(
            source / "points.npy", np.array([[0.0, 0, 0], [2.0, 0, 0], [0.0, 2.0, 0]])
        )
        np.save(source / "faces.npy", np.array([[0, 1, 2]], dtype=np.int32))
        model = source / "object.json"
        model.write_text(
            json.dumps(
                dict(
                    objects=[
                        dict(
                            id="surface",
                            mesh_npy=dict(vertices="points.npy", triangles="faces.npy"),
                        )
                    ]
                )
            )
        )
        self.data["scene"] = "models/object.json"
        first = self.send()
        self.assertEqual(first["status"], "done", first)
        self.assertEqual(first["queue_managed"], ["out", "checkpoint_dir"])
        self.assertTrue(Path(first["out"]).is_relative_to(self.q.root / "results"))
        self.assertFalse((self.request.parent / "ignored").exists())
        self.assertFalse((self.request.parent / "other").exists())
        self.assertTrue(self.send(agent="peer")["duplicate"])
        (source / "points.npy").unlink()
        self.data["scene"] = dict(first["scene"], store="../shared/library")
        again = self.send()
        self.assertEqual(again["job"], first["job"])
        self.assertTrue(again["duplicate"])
        self.assertFalse(again["broker_runs"])

    def test_immutable_inputs(self):
        first = self.send()
        self.data["scene"]["objects"][0]["translate"] = [1, 0, 0]
        second = self.send()
        self.assertNotEqual(first["job"], second["job"])
        self.assertNotEqual(first["scene"], second["scene"])
        for reply in (first, second):
            self.assertEqual(self.q.status(reply["job"], verify=True)["status"], "done")

    def test_bad_file_never_binds(self):
        for bad in (
            dict(op="unknown"),
            dict(_frame_total=1),
            dict(scene={}),
            dict(scene=""),
        ):
            with self.subTest(bad=bad):
                before = self.data
                self.data = dict(before, **bad)
                with self.assertRaises(ValueError):
                    self.send(key="usable")
                self.data = before
        self.assertEqual(self.q.stats()["counts"], {})
        self.assertEqual(self.send(key="usable")["status"], "done")
        self.assertEqual(capabilities("queue")["supervised_file"][:2], ["queue", "run"])
