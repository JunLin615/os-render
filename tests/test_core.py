import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import Session, compare, pick
from os_render.scene import project


class TestCore(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.s = Session()
        self.cam = dict(eye=[0, 0, 10], target=[0, 0, 0], up=[0, 1, 0], span=10)
        self.box = dict(id="a", box=[6, 4, 2])

    def draw(self, *objects, **kw):
        return self.s.request(
            dict(
                scene=dict(objects=objects),
                out=str(self.out),
                size=[100, 100],
                camera=self.cam,
                **kw,
            )
        )

    def test_geometry(self):
        r = self.draw(self.box)
        self.assertEqual(r["visibility"]["a"]["pixels"], 2400)
        with np.load(self.out / "data.npz") as data:
            np.testing.assert_allclose(data["world"][45, 52], [0.25, 0.45, 1])
            np.testing.assert_allclose(data["normal"][45, 52], [0, 0, 1])
            self.assertAlmostEqual(data["depth"][45, 52], 9)
            self.assertTrue(np.isnan(data["depth"][0, 0]))
        self.assertEqual(pick(self.out, 0, 0)["status"], "miss")
        self.cam["perspective"] = True
        r = self.draw(self.box)
        hit = pick(self.out, 52, 45)
        self.assertEqual(hit["status"], "ok")
        np.testing.assert_allclose(
            project(r["camera"], 100, 100, hit["mesh_point_mm"]), [52, 45, 9]
        )

    def test_occlusion(self):
        front = dict(
            id="front", box=[6, 4, 1], translate=[0, 0, 3], material=dict(alpha=0.3)
        )
        r = self.draw(self.box, front, dict(id="hidden", sphere=3, hidden=True))
        self.assertEqual(r["visibility"]["a"]["fraction"], 0)
        hit = pick(self.out, 52, 45)
        self.assertEqual(hit["reason"], "transparent")
        self.assertEqual(hit["candidates"][2]["id"], "a")
        self.draw(self.box, dict(self.box, id="b"))
        self.assertEqual(pick(self.out, 52, 45)["reason"], "tie")

    def test_clip(self):
        self.draw(self.box, clip=[0, 0, 1, 0], cap=True)
        self.assertEqual(pick(self.out, 52, 45)["reason"], "cap")
        with np.load(self.out / "data.npz") as data:
            self.assertAlmostEqual(data["depth"][45, 52], 10)

    def test_large_and_tiny(self):
        self.cam["eye"][0] = self.cam["target"][0] = 1e8
        self.cam["span"] = 0.01
        r = self.draw(
            dict(id="micro", translate=[1e8, 0, 0], box=[0.001, 0.002, 0.003])
        )
        self.assertEqual(r["visibility"]["micro"]["pixels"], 200)

    def test_limits(self):
        for key, val, error in [
            ("timeout", 0, TimeoutError),
            ("cancel", str(self.out), InterruptedError),
            ("max_pixels", 10, ValueError),
            ("memory_mb", 0, MemoryError),
        ]:
            with self.assertRaises(error):
                self.draw(self.box, **{key: val})

    def test_patch(self):
        r = self.draw(self.box, dict(id="other", box=[1, 1, 1], translate=[4, 0, 0]))
        b = self.out / "after"
        q = dict(
            patch={"other": {"translate": [4, 2, 0]}},
            out=str(b),
            camera=r["camera"],
            size=[100, 100],
        )
        self.assertEqual(self.s.request(q)["reused"], 1)
        self.assertEqual(compare(self.out, b)["pixels"], 200)

    def test_primitives(self):
        for item in [
            dict(curve=[[0, 0, 0], [1, 1, 0]]),
            dict(points=[[0, 0, 0]]),
            dict(vectors=[[[0, 0, 0], [1, 0, 0]]]),
        ]:
            self.assertGreater(
                self.draw(dict(id="p", **item))["visibility"]["p"]["pixels"], 0
            )

    def test_rollback_and_focus(self):
        self.draw(self.box, dict(id="tiny", box=[0.1, 0.1, 0.1], translate=[0, 0, 1.1]))
        with self.assertRaises(ValueError):
            self.s.request(dict(op="patch", patch={"tiny": dict(parent="tiny")}))
        self.assertEqual(self.s.revision, 1)
        self.assertGreater(
            self.s.request(dict(op="best", id="tiny"))["scores"]["top"], 0
        )

    def test_lock(self):
        self.cam = {}
        r = self.draw(self.box)
        b = self.out / "b"
        self.s.request(dict(camera=r["camera"], size=[100, 100], out=str(b)))
        self.assertEqual(compare(self.out, b)["pixels"], 0)

    def test_region(self):
        r = self.draw(self.box, region=[40, 40, 60, 60], scale=4)
        self.assertAlmostEqual(r["camera"]["span"], 2)
        self.assertEqual(r["visibility"]["a"]["pixels"], 6400)
