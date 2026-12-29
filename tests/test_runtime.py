import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import EXAMPLE, Session
from os_render.runtime import diagnostic


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.s = Session()
        self.s.request(dict(op="load", scene=EXAMPLE))

    def draw(self, name, **q):
        return self.s.request(dict(size=[100, 80], out=str(self.path / name), **q))

    def test_selective(self):
        result = self.draw("light", outputs=["rgb"])
        self.assertEqual(result["files"], ["rgb.png"])
        self.assertFalse((self.path / "light/data.npz").exists())
        counts = self.draw("stats", outputs=["visibility"])
        self.assertEqual(counts["files"], [])
        self.assertEqual(counts["visibility"]["block"]["fraction"], 1)
        self.draw("compressed", storage="compressed", outputs=["object", "depth"])
        with np.load(self.path / "compressed/data.npz") as f:
            self.assertEqual(sorted(f.files), ["depth", "object"])

    def test_compact_pick(self):
        for persp in (False, True):
            opts = dict(camera=dict(perspective=persp))
            self.draw("light", outputs=["rgb"], **opts)
            self.draw("full", **opts)

            def hit(folder):
                return self.s.request(
                    dict(op="pick", pixel=[50, 36], out=str(self.path / folder))
                )

            before, after = hit("full"), hit("light")
            self.assertEqual(before["status"], "ok")
            self.assertEqual(after["triangle"], before["triangle"])
            np.testing.assert_allclose(after["weights"], before["weights"])
        self.s.request(dict(op="patch", patch={"block": dict(translate=[1, 0, 0])}))
        with self.assertRaisesRegex(ValueError, "stale"):
            hit("light")

    def test_mmap(self):
        paths = {}
        for key, arr in dict(
            vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles=[[0, 1, 2]],
        ).items():
            paths[key] = str(self.path / (key + ".npy"))
            np.save(paths[key], arr)
        scene = dict(objects=[dict(id="surface", mesh_npy=paths)])
        self.draw(
            "data",
            scene=scene,
            outputs=["object", "depth"],
            storage="npy",
            camera=dict(view="top"),
        )
        with open(self.path / "data/frame.json") as f:
            meta = json.load(f)
        self.assertEqual(sorted(meta["files"]), ["depth.npy", "object.npy"])
        self.assertEqual(np.load(self.path / "data/object.npy", mmap_mode="r").max(), 0)
        self.s.request(dict(op="load", scene=EXAMPLE))

    def test_dataset_mmap(self):
        self.draw("ds", op="dataset", count=2, storage="npy")
        self.assertTrue((self.path / "ds/1/instances.png").exists())

    def test_diagnostic(self):
        self.assertEqual(diagnostic(MemoryError("GPU memory"))["code"], "GPU_MEMORY")
        self.assertEqual(self.s.request(dict(op="validate"))["triangles"], 12)
        with self.assertRaises(ValueError):
            self.draw("no", outputs=["xyz"])
        with self.assertRaises(MemoryError):
            self.draw("no", device="cuda", outputs=["rgb"], vram_mb=1)
        self.assertEqual(
            self.draw("yes", device="auto", outputs=["rgb"], vram_mb=1)["backend"],
            "cpu",
        )

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_gpu(self):
        for perspective in (False, True):
            for d in ("cpu", "cuda"):
                self.draw(
                    d,
                    device=d,
                    camera=dict(perspective=perspective),
                    outputs=["object", "depth", "normal"],
                )
            with (
                np.load(self.path / "cpu/data.npz") as a,
                np.load(self.path / "cuda/data.npz") as b,
            ):
                np.testing.assert_array_equal(a["object"], b["object"])
                np.testing.assert_allclose(a["depth"], b["depth"], atol=5e-5)
        for d in ["cpu", "cuda"]:
            self.draw(d, device=d, outputs=["linear"])
        with (
            np.load(self.path / "cpu/data.npz") as a,
            np.load(self.path / "cuda/data.npz") as b,
        ):
            np.testing.assert_allclose(a["linear"], b["linear"], atol=1e-5)
        q = dict(mode="studio", device="cuda", spp=4, outputs=["linear"])
        self.draw("first", **q)
        self.assertTrue(self.draw("second", **q)["compiled_reused"])
        with (
            np.load(self.path / "first/data.npz") as a,
            np.load(self.path / "second/data.npz") as b,
        ):
            np.testing.assert_allclose(a["linear"], b["linear"], atol=1e-5)

    def test_compact_identity(self):
        self.draw(
            "old",
            scene={"objects": [dict(id="a", instance="A", box=[2, 2, 2])]},
            outputs=["object"],
        )
        self.s.request(dict(op="patch", patch={"a": {"instance": "B"}}))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.s.request(dict(op="pick", out=str(self.path / "old"), pixel=[50, 36]))

    def test_compact_clip(self):
        self.draw(
            "clip",
            scene=dict(
                objects=[
                    dict(
                        id="front",
                        box=[2, 2, 1],
                        translate=[0, 0, 3],
                        material=dict(alpha=0.1),
                    ),
                    dict(id="back", box=[2, 2, 1]),
                ]
            ),
            outputs=["rgb"],
            clip=[0, 0, 1, 1],
            camera=dict(view="top"),
        )
        hit = self.s.request(
            dict(op="pick", out=str(self.path / "clip"), pixel=[51, 35])
        )
        self.assertEqual(hit["status"], "ok")
        self.assertEqual(hit["id"], "back")

    def test_input_paths(self):
        from os_render.jobs import _conflicts, _paths

        q = {"timeline": [{"scene": "shared.json"}]}
        self.assertTrue(
            _conflicts(_paths(q), _paths(dict(op="snapshot", out="shared.json")))
        )

    def test_dataset_labels(self):
        from PIL import Image

        q = dict(
            op="dataset",
            scene=dict(objects=[dict(id="a", class_id=17, box=[1, 1, 1])]),
            count=2,
            seed=71,
            randomize=["camera", "exposure", "light"],
        )
        a = self.draw("labels", **q)
        b = self.draw("labels2", **q)
        self.assertEqual(a["frames"], b["frames"])
        with Image.open(self.path / "labels/0/classes.png") as image:
            self.assertEqual(set(np.unique(np.asarray(image))), {0, 17})
