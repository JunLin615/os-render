"""Reusable anonymous pose jobs must not change another client's base."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from os_render import Session, store
from os_render.jobs import Pool


class Branches(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = dict(
            assets=dict(a=dict(box=[1.2, 1.1, 1])),
            objects=[
                dict(id=f"p{i}", asset="a", translate=[i % 24 * 2, i // 24 * 2, 0])
                for i in range(480)
            ],
        )
        self.data["objects"][123]["parent"] = "coupler"
        self.data["objects"][124]["parent"] = "coupler"
        self.data["objects"].extend(
            [dict(id="coupler", group=True, parent="root"), dict(id="root", group=True)]
        )
        self.h = store.publish(self.data, self.root / "source")["scene"]
        with Session() as s:
            s.request(dict(op="prepare", scene=self.h, spatial=True))
        self.camera = dict(eye=[7, 10, 30], target=[7, 10, 0], up=[0, 1, 0], span=12)
        self.both = {"root": dict(translate=[0, 0, 0.85])}
        self.one = {"p125": dict(translate=[10, 10, 1.35])}
        self.query = dict(
            op="query",
            scene=self.h,
            layers=2,
            context_bytes=12000,
            rays=[
                dict(origin=[i + 0.18, 10.03, 20], direction=[0, 0, -1])
                for i in (6, 8, 10)
            ],
        )

    def test_stateless_queries(self):
        with Pool(workers=1, cache_slots=1) as pool:

            def query(k, v=None, fail=False):
                q = dict(self.query)
                if k:
                    q["patch"] = k
                result = pool.wait(pool.submit(q), 30)
                self.assertEqual(result["status"], "failed" if fail else "done", result)
                if not fail:
                    self.assertEqual(result["cache_hit"], v)
                    reply = result["result"]
                    reference = Session().request(dict(q, scene=self.data))
                    self.assertEqual(reply["results"], reference["results"])
                    self.assertEqual(
                        reply["spatial"]["cache"], "refit" if k else "memory"
                    )

            query(self.both, False)
            query(self.one, True)
            query(None, True)
            query({"p99": dict(translate=[0, 0])}, fail=True)
            query(self.one, False)
            query(None, True)
            # Geometry changes always use a separate uncached session.
            altered = dict(self.query, patch={"p123": dict(box=[1.2, 1.1, 3])})
            reply = pool.wait(pool.submit(altered), 30)
            self.assertEqual(reply["status"], "done")
            self.assertNotIn("cache_hit", reply)
            query(None, True)

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_gpu_alternation(self):
        cfg = dict(
            scene=self.h,
            camera=self.camera,
            size=[201, 151],
            object_table="auto",
            device="cuda",
            outputs=[
                "rgb",
                "object",
                "triangle",
                "weights",
                "world",
                "normal",
                "depth",
            ],
        )
        with Pool(workers=1, cache_slots=1) as pool:
            for i, params in enumerate(
                (
                    dict(patch=self.one),
                    dict(patch=self.both),
                    {},
                    dict(
                        timeline=[
                            dict(patch=self.both),
                            dict(patch=self.one),
                            dict(device="cpu"),
                        ],
                        snapshot_storage="delta",
                    ),
                    {},
                    dict(patch=self.one),
                    dict(patch={"p124": dict(translate=[8, 10, 0.3])}),
                    {},
                )
            ):
                request = dict(cfg, **params)
                direct = self.root / f"reference-{i}"
                independent = Session().request(
                    dict(request, scene=self.data, out=direct)
                )
                out = self.root / f"actual-{i}"
                record = pool.wait(pool.submit(dict(request, out=str(out))), 45)
                self.assertEqual(record["status"], "done", record)
                self.assertEqual(record["cache_hit"], i != 0)
                result = record["result"]
                expected = independent.get("frames", [independent])
                for r, ref in zip(
                    result.get("frames", [result]), expected, strict=True
                ):
                    self.assertEqual(r["backend"], ref["backend"])
                    d, e = Path(r["out"]), Path(ref["out"])
                    left = json.loads((d / "frame.json").read_bytes())
                    right = json.loads((e / "frame.json").read_bytes())
                    self.assertEqual(left["geometry_id"], right["geometry_id"])
                    with np.load(d / "data.npz") as a, np.load(e / "data.npz") as b:
                        for k in b.files:
                            np.testing.assert_array_equal(
                                a[k], b[k], err_msg=f"{i}, {k}"
                            )
