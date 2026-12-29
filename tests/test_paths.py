"""Compare chunked path rasterization with an independent line/cell oracle."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from os_render import Session
from os_render.paths import _CudaImage, handle
from os_render.scene import project


CAMERA = dict(eye=[0, 0, 10], target=[0, 0, 0], up=[0, 1, 0], span=11)
LINE = [[-4, 0, 0], [4, 0, 0]]


class Paths(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "paths"

    def draw(self, segments, **opts):
        q = dict(size=[11, 11], camera=CAMERA, segments_mm=segments, out=self.path)
        return handle(None, {**q, **opts})

    def pixel(self, x=5, y=5):
        return handle(None, dict(out=self.path, pixel=[x, y]))

    def plane(self, key):
        return np.load(self.path / (key + ".npy"))

    def test_opaque_additive_ties(self):
        near = [[0, -5, 2], [0, 5, 2]]
        colors = [[1, 0, 0], [0, 0, 1]]
        self.draw([LINE, near], colors=colors, intensity=[2., .5])
        np.testing.assert_array_equal(self.plane("linear")[5, 5], [2., 0., .5])
        hit = self.pixel()
        self.assertEqual(hit["status"], "ambiguous")
        self.assertEqual(hit["representative"]["segment"], 1)
        self.assertEqual(hit["front_count"], 1)
        self.assertEqual(self.pixel(0, 0)["status"], "miss")
        self.draw([LINE, near], colors=colors, blend="opaque")
        np.testing.assert_array_equal(self.plane("linear")[5, 5], [0., 0., 1.])
        hit = self.pixel()
        self.assertEqual(hit["segment"], 1)
        self.assertAlmostEqual(hit["depth"], 8.)
        self.assertAlmostEqual(hit["parameter"], .5)
        np.testing.assert_allclose(hit["sample_mm"], [0, 0, 2], atol=1e-12)
        self.draw([LINE, LINE], blend="opaque")
        self.assertEqual(self.pixel()["reason"], "tie")
        self.assertEqual(self.pixel()["representative"]["segment"], 0)
        self.assertEqual(self.pixel()["front_count"], 2)

    def test_screen_coverage_vs_slab_oracle(self):
        rng = np.random.default_rng(24)
        endpoints = rng.uniform(-9, 9, (297, 2, 3))
        for perspective in (True, False):
            result = self.draw(endpoints, camera={**CAMERA, "perspective": perspective})
            camera = result["camera"]
            projected = project(camera, 11, 11, endpoints)
            y, x = np.indices((11, 11))
            centers = np.stack((x, y), axis=-1)
            counts = np.zeros((11, 11), int)
            for a, b in projected[:, :, :2]:
                lo = (centers - .5 - a) / (b - a)
                hi = (centers + .5 - a) / (b - a)
                enter = np.maximum(0., np.minimum(lo, hi).max(axis=-1))
                leave = np.minimum(1., np.maximum(lo, hi).min(axis=-1))
                counts += leave > enter
            np.testing.assert_array_equal(self.plane("count"), counts)
            np.testing.assert_array_equal(self.plane("mask"), counts > 0)
            mask = counts > 0
            rows = endpoints[self.plane("segment")[mask]]
            t = self.plane("parameter")[mask, None]
            points = rows[:, 0] * (1 - t) + rows[:, 1] * t
            samples = project(camera, 11, 11, points)
            self.assertLess(abs(samples[:, :2] - centers[mask]).max(), .50000001)
            np.testing.assert_allclose(samples[:, 2], self.plane("depth")[mask], atol=1e-11)

    def test_subpixel_and_eye_clipping(self):
        self.draw([[[.49, .49, 0], [.51, .51, 0]]])
        self.assertEqual(self.plane("mask").sum(), 2)
        self.assertTrue(self.plane("mask")[5, 5])
        self.assertTrue(self.plane("mask")[4, 6])
        self.draw([[[0, 0, 11], [0, 0, 0]]],
                  near_mm=1, camera=dict(CAMERA, perspective=True))
        self.assertAlmostEqual(self.pixel()["parameter"], 2/11)
        self.assertAlmostEqual(self.pixel()["depth"], 1)
        self.draw([[[0, 0, 15], [0, 0, 11]]])
        self.assertFalse(self.plane("mask").any())
        self.draw([[[50, 0, 0], [-50, 0, 0]]])
        self.assertEqual(self.plane("mask").sum(), 11)
        self.assertAlmostEqual(self.pixel()["parameter"], .5)

    def test_source_snapshot_and_endian(self):
        file = self.root / "segments.npy"
        np.save(file, np.asarray([LINE], dtype=">f8"))
        self.draw(file, intensity=np.array([1.5], dtype=">f4"), records=[{"id":"real"}],
                  wavelength_nm=530, source={"fixture": "test"})
        np.save(file, np.asarray([[[0, 0, 0], [0, 0, 0]]], dtype=">f8"))
        hit = self.pixel()
        self.assertEqual(hit["start_mm"], LINE[0])
        self.assertEqual(hit["record"]["id"], "real")
        self.assertEqual(hit["intensity"], 1.5)
        self.assertEqual(hit["wavelength_nm"], 530)
        self.assertEqual(hit["source"]["fixture"], "test")
        self.assertGreater(self.plane("linear")[5, 5, 1], 1)
        data = self.plane("source")
        data[0, 0] = -7
        np.save(self.path / "source.npy", data)
        with self.assertRaises(ValueError):
            self.pixel()

    def test_memory_split(self):
        rows = np.repeat(np.array([LINE], float), 12000, axis=0)
        rows[-1, :, 2] = 1.
        low = self.draw(rows, memory_mb=4)
        self.assertGreater(len(json.loads((self.path / "paths.json").read_text())["hashes"]), 2)
        self.assertEqual(low["samples"], 12000 * 9)
        self.assertEqual(self.pixel()["representative"]["segment"], 11999)
        self.assertEqual(self.pixel()["front_count"], 1)
        small = self.plane("linear")
        self.draw(rows, memory_mb=128)
        np.testing.assert_array_equal(small, self.plane("linear"))

    def test_candidate_scan_and_plane_damage(self):
        rows = np.repeat(np.array([LINE], float), 2200, axis=0)
        rows[709, :, 2] = 1
        rows[2107, :, 2] = 2
        self.draw(rows, memory_mb=4)
        opts = dict(out=self.path, pixel=[5, 5], layers=4)
        hit = handle(None, opts)
        self.assertEqual(hit["status"], "ambiguous")
        self.assertTrue(hit["truncated"])
        self.assertEqual([r["segment"] for r in hit["candidates"]], [2107, 709, 0, 1])
        ids = self.plane("segment")
        ids[5, 5] = 7
        np.save(self.path / "segment.npy", ids)
        with self.assertRaises(ValueError):
            handle(None, opts)

    def test_endpoint_and_point_projections(self):
        self.draw([[[0,0,2],[0,0,2]]])
        self.assertEqual(self.plane("mask").sum(), 1)
        self.draw([[[0,0,0],[0,0,3]]], camera=dict(eye=[0,0,10],target=[0,0,0]))
        self.assertEqual(self.pixel()["parameter"], 1.)
        self.draw([[[1, 0, 0], [1, 0, 0]]], camera={})
        self.assertEqual(self.plane("mask").sum(), 1)

    def test_locked_background(self):
        frame = self.root / "base"
        base = Session().request(dict(
            scene={"objects": [{"id": "shield", "box": [3, 3, 2]}]},
            camera=CAMERA, size=[11, 11], storage="npy", outputs=["depth", "rgb"], out=str(frame)))
        result = handle(None, dict(depth_frame=str(frame), segments_mm=[LINE],
                                  overlay=True, out=str(self.path)))
        self.assertEqual(result["camera"], base["camera"])
        self.assertEqual(result["occluded"], 3)
        self.assertEqual(self.pixel()["status"], "miss")
        self.assertEqual(self.pixel(1, 5)["status"], "ok")
        with Image.open(frame / "rgb.png") as img, Image.open(self.path / "rgb.png") as overlay:
            self.assertEqual(img.getpixel((5,5)), overlay.getpixel((5,5)))
        with self.assertRaises(ValueError):
            self.draw([LINE], depth_frame=frame, size=[10, 10])
        with self.assertRaises(ValueError):
            self.draw([LINE], depth_frame=frame, camera=dict(CAMERA, span=8))

    def test_cuda_admission(self):
        result = self.draw([LINE], device="auto")
        self.assertEqual(result["backend"], "cpu")
        with self.assertRaises(MemoryError):
            self.draw([LINE], device="cuda", vram_mb=1)

        with patch("os_render.paths._AUTO_MIN", 1), patch.object(
            _CudaImage, "__init__", side_effect=ImportError("not installed")
        ):
            result = self.draw([LINE], device="auto")
            self.assertEqual(result["backend"], "cpu")
            self.assertEqual(result["fallback"], "not installed")
            with self.assertRaises(ImportError):
                self.draw([LINE], device="cuda")

    @unittest.skipUnless(os.environ.get("OS_RENDER_TEST_CUDA") == "1", "optional Dr.Jit CUDA")
    def test_cuda_exact_evidence(self):
        rng = np.random.default_rng(385)
        rows = rng.uniform(-8., 8., size=(2900, 2, 3))
        rows[0] = rows[1900] = [[-5,0,8],[5,0,8]]
        colors = rng.random((len(rows), 3))
        for blend in ("opaque", "additive"):
            opts = dict(segments_mm=rows, colors=colors, camera=dict(CAMERA, perspective=True),
                        size=[55, 55], memory_mb=5, blend=blend)
            reference = self.root / "cpu"
            handle(None, dict(opts, out=reference))
            report = handle(None, dict(opts, out=self.path, device="cuda"))
            self.assertEqual(report["backend"], "cuda")
            for key in ("depth", "parameter", "segment", "mask", "count", "front_count"):
                np.testing.assert_array_equal(np.load(reference / (key + ".npy")), self.plane(key))
            np.testing.assert_allclose(np.load(reference / "linear.npy"), self.plane("linear"),
                                       rtol=2e-13, atol=1e-13)
            self.assertEqual(self.pixel(27, 27)["status"], "ambiguous")

        self.draw([[[0, 0, 12], [0, 0, 13]]], device="cuda")
        self.assertEqual(self.pixel()["status"], "miss")

    def test_invalid_and_budget(self):
        for opts in (dict(intensity=-1), dict(colors=[[np.nan, 1, 1]]),
                     dict(wavelength_nm=[-1]), dict(near_mm=-1),
                     dict(device="bad"), dict(max_pixels=10), dict(records=[])):
            with self.assertRaises(ValueError):
                self.draw([LINE], **opts)
        with self.assertRaises(MemoryError):
            self.draw([LINE], memory_mb=1)
        with self.assertRaises(TimeoutError):
            self.draw([LINE], timeout=1e-12)
        with self.assertRaises(InterruptedError):
            self.draw([LINE], cancel=self.root)
        with self.assertRaises(ValueError):
            self.draw(self.root / "not-array.bin")
        with self.assertRaises(ValueError):
            self.draw([[[np.nan, 0, 0], [0, 0, 0]]])
        self.draw([LINE])
        (self.path / ".paths-incomplete").touch()
        with self.assertRaises(ValueError):
            self.pixel()


if __name__ == "__main__":
    unittest.main()
