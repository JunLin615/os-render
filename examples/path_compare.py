"""Matched CPU/CUDA path benchmark. Deliberately opt in by running this module."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from os_render.paths import handle
from .path_bench import generate, peak_bytes


def compare(root, n):
    generate(root, n)
    request = dict(
        op="paths", segments_mm=root / "rays.npy", wavelength_nm=root / "lambda.npy",
        intensity=.003, size=[960, 540], camera=dict(
            eye=[0, 0, 24], target=[0, 0, 0], up=[0, 1, 0], span=9),
        vram_mb=1024, memory_mb=384, timeout=180,
    )
    elapsed = {}
    for device in ("cpu", "cuda"):
        start = time.perf_counter()
        frame = handle(None, dict(request, out=root / device, device=device))
        elapsed[device] = time.perf_counter() - start
        assert frame["backend"] == device

    import drjit as dr

    def planes(key):
        return [np.load(root / device / (key + ".npy"), mmap_mode="r") for device in ("cpu", "cuda")]

    for key in ("segment", "count", "mask", "front_count", "depth", "parameter"):
        np.testing.assert_array_equal(*planes(key))
    a, b = planes("linear")
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
    with Image.open(root / "cpu/rgb.png") as reference, Image.open(root / "cuda/rgb.png") as gpu:
        display_diff = np.any(np.asarray(reference) != np.asarray(gpu), axis=2)
    return dict(
        segments=n, samples=frame["samples"], seconds=elapsed,
        speedup=elapsed["cpu"] / elapsed["cuda"],
        evidence_equal=True, max_linear_error=float(np.max(abs(a - b))),
        rgb_changed_pixels=int(display_diff.sum()), process_peak_bytes=peak_bytes(),
        drjit_cuda_peak_bytes=dr.detail.malloc_watermark(dr.JitBackend.CUDA),
        vram_estimate_mb=frame["vram_estimate_mb"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("out/path-compare"))
    parser.add_argument("--segments", type=int, default=100000)
    args = parser.parse_args()
    if not 1 <= args.segments <= 1_000_000:
        parser.error("segments must be in [1,1000000]")
    print(json.dumps(compare(args.out, args.segments)))
