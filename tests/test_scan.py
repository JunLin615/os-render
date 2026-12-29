"""Primary observation must be compact, reserve unknowns and verify against geometry."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import EXAMPLE, Session
from os_render.durable import Queue

STACK = dict(
    objects=[
        dict(id="lower", box=[3, 3, 1], translate=[0, 0, -1.25]),
        dict(id="upper", box=[3, 3, 1], translate=[0, 0, 1.25]),
    ]
)
BASE = dict(
    op="scan",
    size=[241, 191],
    scene=STACK,
    targets=["upper", "lower"],
    context_bytes=10000,
)


class Scan(unittest.TestCase):
    def test_visibility_budget(self):
        s = Session()
        q = dict(BASE, views=[{"view": "top"}, {"view": "bottom"}])
        result = s.request(q)
        self.assertEqual(result["visible"], 2)
        self.assertEqual([item["view"] for item in result["results"]], [0, 1])
        for k, row in enumerate(result["results"]):
            self.assertEqual(row["pick"]["status"], "ok")
            self.assertEqual(row["id"], row["pick"]["id"])
            self.assertEqual(row["pick"]["mesh_point_mm"][2], 1.75 if k == 0 else -1.75)
        one = s.request(dict(q, max_views=1))
        self.assertEqual(one["visible"], 1)
        self.assertEqual(one["results"][1]["reason"], "view_budget")
        top = s.request(dict(BASE, camera={"view": "top"}))
        self.assertEqual(top["results"][1]["reason"], "below_threshold")
        self.assertNotIn("pick", top["results"][1])
        self.assertEqual(top["results"][1]["next"], dict(op="observe", id="lower"))

    def test_masks(self):
        s = Session()
        result = s.request(dict(BASE, verify=False))
        self.assertIsNone(result["spatial"])
        with tempfile.TemporaryDirectory() as d:
            s.request(dict(out=d, outputs=["object"], size=BASE["size"]))
            with np.load(Path(d) / "data.npz") as data:
                mask = data["object"]
            for row in result["results"]:
                y, x = np.where(mask == ["lower", "upper"].index(row["id"]))
                self.assertNotIn("pick", row)
                self.assertEqual(len(x), row["pixels"])
                self.assertEqual([min(x), min(y), max(x) + 1, max(y) + 1], row["bbox"])
                i, j = row["pixel"]
                self.assertIn((j, i), set(zip(y, x)))

    def test_tie(self):
        scene = dict(objects=[dict(o, translate=[0, 0, 0]) for o in STACK["objects"]])
        result = Session().request(dict(BASE, scene=scene))
        seen = [
            item["pick"] for item in result["results"] if item["status"] == "visible"
        ]
        self.assertTrue(seen)
        for pick in seen:
            self.assertEqual(pick["status"], "ambiguous")
            self.assertEqual({c["id"] for c in pick["candidates"]}, {"lower", "upper"})

    def test_invalid(self):
        for opt in [
            dict(targets=[]),
            dict(views=[]),
            dict(targets=["bad"]),
            dict(max_views=0),
            dict(verify=0),
            dict(max_probe_pixels=20),
            dict(clip=[1, 0, 0, 1]),
        ]:
            with self.assertRaises(ValueError):
                Session().request({**BASE, **opt})

    def test_queue(self):
        with tempfile.TemporaryDirectory() as d:
            q = Queue(d)
            job = q.submit(dict(BASE, views=[dict(view="bottom"), dict(view="top")]))[
                "job"
            ]
            q.run(workers=1, drain=True)
            report = q.wait(job, timeout=10)
            self.assertEqual(report["status"], "done", report)
            self.assertTrue((Path(report["out"]) / "scan.json").exists())
            self.assertEqual(report["result"]["visible"], 2)

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_gpu(self):
        for scene, targets in [
            (EXAMPLE, ["block"]),
            (STACK, ["lower", "upper"]),
            (STACK, None),
        ]:
            opts = dict(
                op="scan",
                scene=scene,
                size=[320, 240],
                views=[{"view": "top"}, {"view": "front"}],
            )
            if targets:
                opts["targets"] = targets
            cpu, cuda = (
                Session().request(dict(opts, device=d)) for d in ("cpu", "cuda")
            )
            self.assertEqual(cpu["visible"], cuda["visible"])
            self.assertEqual(
                [r["id"] for r in cpu["results"]], [r["id"] for r in cuda["results"]]
            )
            self.assertTrue(all(r["backend"] == "cuda" for r in cuda["views"]))
            self.assertLessEqual(cuda["readback_bytes"], 112)
            for a, b in zip(cpu["results"], cuda["results"]):
                self.assertEqual(a["bbox"], b["bbox"])
                self.assertEqual(a["pixels"], b["pixels"])
                self.assertEqual(b["pick"]["status"], "ok")
                self.assertEqual(b["pick"]["id"], b["id"])
