"""Immutable frame replay, including corrupted input and repeated restarts."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from os_render import Session
from os_render.durable import Queue, _Broker


class SimulatedExit(Exception):
    pass


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.queue = Queue(self.root / "queue")
        self.base = dict(
            scene=dict(
                objects=[
                    dict(id="base", box=[8, 4, 1]),
                    dict(id="tip", box=[1, 1, 1], translate=[0, 0, 1]),
                ]
            ),
            size=[80, 60],
            outputs=["object", "depth", "rgb"],
            seed=25,
        )

    def interrupt(self):
        with (
            patch.object(_Broker, "complete", side_effect=SimulatedExit),
            self.assertRaises(SimulatedExit),
        ):
            self.queue.run(workers=1, drain=True)

    def resume(self, request, job):
        self.queue.run(workers=1, drain=True)
        reply = self.queue.wait(job, timeout=3)
        self.assertEqual(reply["status"], "done", reply)
        ref = Session().request(dict(request, out=str(self.root / "ref")))
        frames = reply["result"]["frames"]
        self.assertEqual(len(frames), len(ref["frames"]))
        for i, frame in enumerate(frames):
            d = Path(reply["out"]) / str(i)
            r = self.root / "ref" / str(i)
            meta = json.loads((d / "frame.json").read_text())
            self.assertEqual(meta["settings"]["out"], str(d))
            self.assertNotIn("_frame_total", meta["settings"])
            self.assertEqual(
                meta["geometry_id"],
                json.loads((r / "frame.json").read_text())["geometry_id"],
            )
            for name in ("rgb.png", "scene.json", "instances.png", "classes.png"):
                if (r / name).exists():
                    self.assertEqual((r / name).read_bytes(), (d / name).read_bytes())
            with np.load(d / "data.npz") as a, np.load(r / "data.npz") as b:
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
        return [frame.get("frame_checkpoint") for frame in frames]

    def test_timeline(self):
        q = dict(
            self.base,
            timeline=[dict(patch={"tip": dict(translate=[x, 0, 1])}) for x in (1, 2, 3)]
            + [dict(camera={"view": "front"})],
        )
        job = self.queue.submit(q, retries=2)["job"]
        self.interrupt()
        self.assertEqual(self.queue.status(job)["progress"]["completed"], 4)
        stage = next((self.queue.root / "staging").iterdir())
        (stage / "1" / "rgb.png").write_bytes(b"corrupt")
        (self.queue.root / "checkpoints" / job / "frames" / "2.json").write_text("{}")
        rows = []

        def fail(broker, row, result):
            rows.extend(f["frame_checkpoint"] for f in result["frames"])
            raise SimulatedExit

        with patch.object(_Broker, "complete", fail), self.assertRaises(SimulatedExit):
            self.queue.run(workers=1, drain=True)
        self.assertEqual(rows, ["restored", "rebuilt", "rebuilt", "restored"])
        self.assertEqual(self.resume(q, job), ["restored"] * 4)
        self.assertEqual(self.queue.status(job)["attempt"], 3)

    def test_dataset(self):
        self.base["scene"]["objects"][0]["class_id"] = 4
        q = dict(
            self.base,
            op="dataset",
            count=3,
            randomize=["camera", "background", "light", "exposure"],
        )
        job = self.queue.submit(q)["job"]
        self.interrupt()
        stage = next((self.queue.root / "staging").iterdir())
        (stage / "1" / "classes.png").write_bytes(b"always regenerate")
        self.assertEqual(self.resume(q, job), ["restored"] * 3)

    def test_views(self):
        q = dict(self.base, views=[dict(view="top"), dict(view="iso")])
        job = self.queue.submit(q)["job"]
        self.interrupt()
        self.assertEqual(self.resume(q, job), ["restored"] * 2)
        (self.queue.root / "results" / job / "0" / "rgb.png").write_bytes(b"broken")
        for requests in ([q], [dict(self.base, seed=8), q]):
            with self.assertRaises(ValueError):
                self.queue.submit_many(requests)
        self.assertEqual(self.queue.stats()["counts"], {"done": 1})

    def test_opt_out(self):
        q = dict(self.base, timeline=[{}], resume_frames=False)
        job = self.queue.submit(q)["job"]
        self.interrupt()
        self.assertEqual(self.resume(q, job), [None])
