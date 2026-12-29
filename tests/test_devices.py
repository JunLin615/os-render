"""Device isolation without changing process-wide CUDA state in the client."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from os_render import EXAMPLE
from os_render.durable import Queue
from os_render.jobs import Pool
from os_render.runtime import gpu_bindings, gpu_info


@patch("os_render.runtime.shutil.which", return_value="nvidia-smi")
@patch(
    "os_render.runtime.subprocess.check_output",
    return_value="0, GPU-first, Card X, 8192, 6800\n1, GPU-second, Card Y, 16384, 14450",
)
class Bindings(unittest.TestCase):
    def test_devices(self, *_):
        with patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(
                gpu_bindings([1, 0]), [(1, "GPU-second"), (0, "GPU-first")]
            )
            self.assertNotIn("token", gpu_info()[0])
            for bad in ([2], [1, 1], [True], ["0"], [], 1):
                with self.assertRaises(ValueError):
                    gpu_bindings(bad)
            with Pool(workers=2, gpu_indices=[1, 0]) as p:
                self.assertEqual(p.gpu_count, 2)
                self.assertEqual(
                    [r["gpu_index"] for r in p.stats()["workers"]], [None, None, 1, 0]
                )

    def test_respect_mask(self, *_):
        for mask, expected in [
            ("-1", []),
            ("", []),
            ("1", [1]),
            ("GPU-sec,GPU-first", [1, 0]),
            ("0,-1,1", [0]),
        ]:
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=mask):
                self.assertEqual([r["index"] for r in gpu_info()], expected)
                for i in (0, 1):
                    if i not in expected:
                        with self.assertRaises(ValueError):
                            gpu_bindings([i])
                if expected:
                    self.assertEqual(
                        gpu_bindings([expected[0]])[0][1], mask.split(",")[0]
                    )


@unittest.skipUnless(
    os.environ.get("OS_RENDER_GPU_TEST") == "1", "actual CUDA device required"
)
class Actual(unittest.TestCase):
    def test_isolation(self):
        outer = os.environ.get("CUDA_VISIBLE_DEVICES")
        index = gpu_info()[0]["index"]
        q = dict(
            device="cuda", outputs=["rgb", "object"], size=[180, 152], scene=EXAMPLE
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with Pool(workers=1, gpu_indices=[index]) as p:
                tasks = [p.submit(dict(q, out=str(root / str(i)))) for i in range(2)]
                results = [p.wait(job, 60) for job in tasks]
                self.assertEqual(len(set(r["pid"] for r in results)), 1)
                for r in results:
                    self.assertEqual(r["status"], "done", r)
                    self.assertEqual(r["result"]["backend"], "cuda-primary")
                    self.assertEqual(r["gpu_index"], index)
            report = Queue(root / "queue").apply(
                q, broker=dict(gpu_indices=[index], workers=1)
            )
            self.assertEqual(report["status"], "done", report)
            self.assertEqual(report["result"]["backend"], "cuda-primary")
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), outer)
