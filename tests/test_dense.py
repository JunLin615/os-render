import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import EXAMPLE, Session, pick


def many(n):
    return dict(
        assets={"box": dict(box=[1.4, 1.5, 0.5])},
        objects=[
            dict(id=f"p{i}", asset="box", translate=[(i % 11) * 2, (i // 11) * 2, 0])
            for i in range(n)
        ],
    )


class Dense(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def frame(self, s, label="result", **q):
        folder = self.root / label
        info = s.request({"out": str(folder), "size": [173, 149], **q})
        with np.load(folder / "data.npz") as f:
            return info, dict(f)

    def test_grouped(self):
        for n in [1, 13, 121]:
            s = Session()
            config = dict(camera=dict(view="top"))
            a, full = self.frame(s, scene=many(n), **config)
            batch = dict(
                outputs=[
                    "object",
                    "triangle",
                    "depth",
                    "weights",
                    "world",
                    "normal",
                    "rgb",
                ]
            )
            _, front = self.frame(s, **config, **batch)
            self.assertEqual(self.frame(s, **config, **batch)[0]["reused"], n)
            for name in front:
                np.testing.assert_allclose(front[name], full[name], equal_nan=True)
            _, patched = self.frame(
                s, patch={"p0": dict(translate=[-2, 2, 1])}, camera=a["camera"], **batch
            )
            self.assertGreater((patched["object"] != front["object"]).sum(), 0)

    def test_caps_do_not_pollute(self):
        s = Session()
        opts = dict(camera=dict(view="top"))
        _, before = self.frame(s, scene=many(100), **opts)
        _, cut = self.frame(s, clip=[0, 0, 1, 0], cap=True, **opts)
        self.assertTrue(cut["cap"].any())
        _, again = self.frame(s, **opts)
        for key in before:
            np.testing.assert_array_equal(before[key], again[key])

    def test_overlap(self):
        s = Session()
        q = many(121)
        q["objects"][0]["translate"] = q["objects"][1]["translate"]
        info, full = self.frame(s, scene=q, camera=dict(view="top"))
        _, fast = self.frame(
            s, "fast", camera=info["camera"], outputs=["object", "triangle"]
        )
        np.testing.assert_array_equal(fast["object"], full["object"])
        self.assertFalse((fast["object"] == 1).any())
        y, x = np.argwhere(fast["object"] == 0)[5].tolist()
        self.assertEqual(pick(self.root / "result", x, y)["status"], "ambiguous")

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_device(self):
        from os_render import drjit_backend

        dr = drjit_backend()

        s = Session()
        scene = many(121)
        outputs = [
            "object",
            "triangle",
            "face",
            "weights",
            "world",
            "depth",
            "normal",
            "linear",
            "rgb",
        ]
        q = dict(size=[193, 119], outputs=outputs, camera=dict(perspective=True))
        first = s.device_frame(dict(scene=scene, **q))
        self.assertEqual(first["ids"], [x["id"] for x in scene["objects"]])
        self.assertEqual(first["backend"], "cuda-primary")
        raw = first["arrays"]
        self.assertEqual(sorted(raw), sorted(outputs))
        self.assertTrue(all(v.__dlpack_device__() == (2, 0) for v in raw.values()))
        dl = dr.cuda.TensorXf(raw["linear"].__dlpack__())
        self.assertEqual(dl.shape, (119, 193, 3))
        _, host = self.frame(s, **q, device="cuda")
        for name, tensor in raw.items():
            np.testing.assert_array_equal(np.asarray(tensor), host[name])
        _, cpu = self.frame(s, **q)
        same = (cpu["object"] == host["object"]) & (cpu["triangle"] == host["triangle"])
        self.assertGreater(float(same.mean()), 0.999)
        np.testing.assert_allclose(cpu["world"][same], host["world"][same], atol=2e-5)
        np.testing.assert_allclose(cpu["linear"][same], host["linear"][same], atol=1e-6)
        patch = {"p31": {"material": {"color": [1, 0, 0]}, "triangle_faces": [27] * 12}}
        updated = s.device_frame(dict(patch=patch, **q))
        mask = host["object"] == 31
        self.assertTrue(mask.any())
        self.assertTrue((np.asarray(updated["arrays"]["face"])[mask] == 27).all())
        self.assertTrue((np.asarray(updated["arrays"]["linear"])[mask, 1] == 0).all())
        self.assertEqual(updated["reused"], 121)
        same = s.device_frame(dict(q, include_ids=False))
        self.assertIsNone(same["ids"])
        self.assertEqual(same["objects"], 121)
        self.assertEqual(same["gpu_update"]["strategy"], "reuse")
        self.assertLessEqual(same["vram_increment_mb"], first["vram_increment_mb"])
        with self.assertRaisesRegex(MemoryError, "GPU memory"):
            s.device_frame(dict(q, vram_mb=1))
        np.testing.assert_array_equal(np.asarray(dl), host["linear"])
        with self.assertRaises(ValueError):
            s.device_frame(dict(out="invalid"))
        with self.assertRaises(ValueError):
            s.device_frame(dict(scene=EXAMPLE, outputs=["hits"]))
