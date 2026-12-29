"""Seeded illustrative field, not an optical simulation. No extra dependencies."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from os_render.paths import handle


def peak_bytes():
    if sys.platform != "win32":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == "darwin" else rss * 1024
    import ctypes as ct

    class Counters(ct.Structure):
        _fields_ = [("cb", ct.c_ulong), ("faults", ct.c_ulong),
                    ("peak", ct.c_size_t), ("remaining", ct.c_size_t * 7)]

    stats = Counters()
    stats.cb = ct.sizeof(stats)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(stats), stats.cb):
        raise ct.WinError()
    return stats.peak


def generate(folder, n):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261228)
    segments = np.lib.format.open_memmap(folder / "rays.npy", mode="w+", dtype="f8", shape=(n, 2, 3))
    wavelength = np.lib.format.open_memmap(folder / "lambda.npy", mode="w+", dtype="f4", shape=(n,))
    for start in range(0, n, 16384):
        sl = slice(start, min(start + 16384, n))
        group = rng.integers(0, 3, len(segments[sl]))
        wavelength[sl] = np.choose(group, [455., 530., 628.])
        x = rng.uniform(-7.1, 6.94, len(group))
        z, offset = rng.normal(size=(2, len(group)))
        for side in (0, 1):
            u = x + .16 * side
            focus = u - (group - 1) * 1.2
            y = np.sin(.7 * focus) * 1.8 + .075 * offset * focus + .045 * z
            segments[sl, side, :] = np.stack((u, y, z), axis=1)
    segments.flush()
    wavelength.flush()


def bench(folder, n):
    before = time.perf_counter()
    generate(folder, n)
    t = time.perf_counter()
    report = handle(None, dict(
        op="paths",
        out=folder / "frame",
        segments_mm=folder / "rays.npy",
        wavelength_nm=folder / "lambda.npy",
        intensity=.003,
        source={"kind": "synthetic", "seed": 20261228},
        size=[960, 540],
        camera=dict(eye=[0, 0, 24], target=[0, 0, 0], up=[0, 1, 0], span=9),
        memory_mb=384, timeout=180,
    ))
    elapsed = time.perf_counter() - t
    report.update(generate_seconds=round(t - before, 4),
                  wall_seconds=round(elapsed, 4), segments_per_second=round(n / elapsed),
                  peak_process_bytes=peak_bytes())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("out/path-bench"))
    parser.add_argument("--segments", type=int, default=1_000_000)
    args = parser.parse_args()
    if not 1 <= args.segments <= 1_000_000:
        parser.error("segments must be in [1,1000000]")
    print(json.dumps(bench(args.out, args.segments)))
