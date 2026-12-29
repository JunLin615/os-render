import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import EXAMPLE, Session
from os_render.checkpoint import schedule


class Planning(unittest.TestCase):
    def test_tiles(self):
        planned = schedule(dict(spp=63, passes=7), 3840, 2160, 321, 1024)
        self.assertLessEqual(planned["gpu_estimate_mb"], 1024)
        self.assertGreater(planned["tiles"], 1)
        self.assertGreaterEqual(planned["passes"], 7)
        s = Session()
        q = dict(
            op="estimate",
            scene=EXAMPLE,
            size=[3840, 2160],
            mode="studio",
            outputs=["rgb"],
            device="cuda",
            max_pixels=9_000_000,
        )
        self.assertTrue(s.request(q)["fits_ram_estimate"])
        for options in [
            dict(mode="solid"),
            dict(tile_size=0),
            dict(tile_size=1),
            dict(spp=1.5),
            dict(max_batch_samples=0),
            dict(outputs=["rgb", "depth"]),
        ]:
            with self.assertRaises(ValueError):
                s.request({**q, **options})
        with self.assertRaises(MemoryError):
            schedule({}, 500, 500, 400, 400)
        plan = schedule(dict(max_batch_samples=1), 5, 8, 400, 401)
        self.assertEqual(plan["tiles"], 40)
        self.assertEqual(plan["passes"], 16)
        self.assertEqual(
            schedule(dict(ordered_samples=True, spp=21), 10, 10, 400, 512)["passes"], 21
        )


@unittest.skipUnless(importlib.util.find_spec("mitsuba"), "requires studio")
class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.q = dict(
            scene=EXAMPLE,
            mode="studio",
            size=[49, 37],
            max_depth=4,
            spp=5,
            passes=3,
            tile_size=[26, 21],
            seed=52,
            outputs=["linear"],
            out=str(self.folder / "frame"),
            threads=1,
        )
        self.root = self.folder / "progress"

    def draw(self, device="cpu", **extras):
        r = Session().request({**self.q, "device": device, **extras})
        with np.load(self.folder / "frame/data.npz") as f:
            return r["studio_plan"], f["linear"]

    def resume(self, device):
        seen = []

        def stop(n, pixels):
            seen.append(n)
            if n == 4:
                raise InterruptedError("intentional")

        with self.assertRaises(InterruptedError):
            self.draw(device, on_pass=stop, checkpoint_dir=str(self.root))
        self.assertEqual(seen, [2, 4])
        self.assertFalse((self.folder / "frame/frame.json").exists())
        self.assertEqual(len(list(self.root.glob("*/*.npz"))), 4)
        next(self.root.glob("*/*.npz")).write_bytes(b"bad tile")
        r, image = self.draw(device, checkpoint_dir=str(self.root))
        self.assertEqual(r["resumed_tile_passes"], 6)
        self.assertEqual(r["invalid_tiles"], 1)
        self.assertEqual(r["written_tiles"], 6)
        expected, truth = self.draw(device)
        np.testing.assert_allclose(image, truth, atol=0, rtol=0)
        self.assertTrue(np.isfinite(image).all())
        self.assertGreater(float(np.ptp(image)), 0.1)
        self.assertEqual(expected["tiles"], 4)
        r2, _ = self.draw(device, checkpoint_dir=str(self.root))
        self.assertEqual(r2["written_tiles"], 0)
        self.assertEqual(r2["resumed_tile_passes"], 12)
        r3, _ = self.draw(device, checkpoint_dir=str(self.root), seed=53)
        self.assertNotEqual(r3["checkpoint_id"], r2["checkpoint_id"])
        self.assertEqual(r3["resumed_tile_passes"], 0)

    def test_scalar_resume(self):
        self.resume("cpu")

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_gpu_resume(self):
        self.resume("cuda")

    def test_camera_alignment(self):
        # Light transport noise should not be a proxy for camera displacement.
        # Segment a bright emitter, then check both sensors against ray-centre IDs.
        self.q.update(
            scene=dict(
                objects=[
                    dict(
                        id="emitter",
                        box=[4, 3, 2],
                        material=dict(color=[1, 1, 1], emission=30),
                    )
                ]
            ),
            spp=64,
            outputs=["linear", "object"],
        )
        for perspective in (False, True):
            _, a = self.draw(camera=dict(perspective=perspective))
            _, b = self.draw(camera=dict(perspective=perspective), tile_size=100)
            with np.load(self.folder / "frame/data.npz") as f:
                mask = f["object"] >= 0
            boundary = np.zeros_like(mask)
            for offset in (-1, 1):
                for axis in (0, 1):
                    boundary |= mask != np.roll(mask, offset, axis=axis)
            for image in (a, b):
                mismatch = (image.mean(2) > 15) != mask
                self.assertFalse((mismatch & ~boundary).any())
                self.assertLess(mismatch.sum(), 0.01 * mask.size)
