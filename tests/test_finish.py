import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import EXAMPLE, Session
from os_render.finish import creases
from os_render.scene import geometry


class Shading(unittest.TestCase):
    def test_creases(self):
        v, f = geometry(EXAMPLE["objects"][0])
        w, g, n = creases(v, f, 25)
        self.assertEqual(len(w), 24)
        np.testing.assert_array_equal(w[g], v[f])
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
        self.assertEqual(len(np.unique(n, axis=0)), 6)
        v, f = geometry(dict(height=3))
        w, g, n = creases(v, f, 25)
        np.testing.assert_array_equal(w[g], v[f])
        sides = abs(n[:, 2]) < 0.5
        np.testing.assert_allclose(n[sides, :2], w[sides, :2] / 0.1, atol=1e-7)
        np.testing.assert_allclose(np.abs(n[~sides, 2]), 1)

    def test_denied(self):
        for opt in [
            dict(device="cpu", denoise=True),
            dict(device="cuda", denoise=True, outputs=["depth"]),
            dict(smooth_angle=90),
        ]:
            with self.assertRaises(ValueError):
                Session().request(
                    dict(op="estimate", scene=EXAMPLE, mode="studio", **opt)
                )

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_denoise_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            s = Session()
            q = dict(
                scene=EXAMPLE,
                size=[144, 92],
                spp=4,
                passes=2,
                mode="studio",
                device="cuda",
                smooth_angle=25,
                outputs=[
                    "rgb",
                    "linear",
                    "object",
                    "depth",
                    "world",
                    "face",
                    "triangle",
                ],
                checkpoint_dir=d,
            )
            folder = Path(d) / "test"
            s.request(dict(q, out=str(folder)))
            with np.load(folder / "data.npz") as f:
                raw = dict(f)
            r = s.request(dict(q, out=str(folder), denoise=True))
            self.assertEqual(r["studio_plan"]["denoiser"], "optix")
            self.assertEqual(r["studio_plan"]["resumed_tile_passes"], 2)
            with np.load(folder / "data.npz") as f:
                for key in raw:
                    if key == "rgb":
                        self.assertTrue((raw[key] != f[key]).any())
                    else:
                        np.testing.assert_array_equal(raw[key], f[key])
