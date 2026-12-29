"""Measure a real high-resolution studio job and sample the first NVIDIA GPU."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np

from os_render import Session

from .stress import memory


def sample(stop, records, folder):
    binary = shutil.which("nvidia-smi")
    if not binary:
        return
    with (folder / "telemetry.jsonl").open("w") as log:
        while not stop.is_set():
            try:
                text = subprocess.check_output(
                    [
                        binary,
                        "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                    text=True,
                )
                size, busy, temp, power = text.splitlines()[0].split(", ")
                row = dict(
                    t=time.monotonic(),
                    total_mib=int(size),
                    busy=int(busy),
                    temperature=int(temp),
                    watts=float(power),
                )
                records.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if row["temperature"] >= 84:
                    (folder / "cancel").touch()
                    break
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
            stop.wait(0.6)


def render(scene, root, spp, vram, size, tile, smooth_angle, denoise, checkpoint_every):
    root.mkdir(exist_ok=True, parents=True)
    samples = []
    stop = Event()
    monitor = Thread(target=sample, args=(stop, samples, root), daemon=True)
    opts = dict(
        scene=str(scene),
        device="cuda",
        mode="studio",
        preset="precision",
        exposure=0.15,
        seed=402,
        size=size,
        max_pixels=size[0] * size[1],
        spp=spp,
        max_depth=16,
        outputs=["rgb", "linear"],
        vram_mb=vram,
        memory_mb=2048,
        checkpoint_dir=str(root / "progress"),
        out=str(root / "image"),
        timeout=900,
        cancel=str(root / "cancel"),
    )
    if tile:
        opts.update(tile_size=tile)
    opts.update(
        smooth_angle=smooth_angle, denoise=denoise, checkpoint_every=checkpoint_every
    )
    monitor.start()
    s = Session()
    start = time.perf_counter()
    try:
        result = s.request(opts)
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        monitor.join()
    with np.load(root / "image" / "data.npz") as arrays:
        linear = arrays["linear"]
        assert (
            linear.shape == (size[1], size[0], 3)
            and np.isfinite(linear).all()
            and np.ptp(linear) > 0
        )
        radiance = np.percentile(linear, [0.1, 50, 99.9]).tolist()
    active = [r for r in samples if r["busy"] >= 50]
    report = dict(
        seconds=elapsed,
        size=size,
        requested_vram_mb=vram,
        frame=result,
        host=memory(),
        radiance=radiance,
        sample_count=len(samples),
        busy_samples=len(active),
    )
    if samples:
        report.update(
            gpu=dict(
                peak_total_mib=max(r["total_mib"] for r in samples),
                sampled_delta_mib=max(r["total_mib"] for r in samples)
                - samples[0]["total_mib"],
                peak_percent=max(r["busy"] for r in samples),
                peak_temperature=max(r["temperature"] for r in samples),
                peak_watts=max(r["watts"] for r in samples),
            )
        )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(elapsed, result["studio_plan"], report.get("gpu"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--spp", type=int, default=64)
    p.add_argument("--vram", type=int, default=2048)
    p.add_argument("--size", type=int, nargs=2, default=[3840, 2160])
    p.add_argument("--tile", type=int, nargs=2)
    p.add_argument("--smooth-angle", type=float, default=0)
    p.add_argument("--denoise", action="store_true")
    p.add_argument("--checkpoint-every", type=int, default=1)
    render(**vars(p.parse_args()))
