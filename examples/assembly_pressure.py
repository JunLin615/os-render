"""Sustained moving-camera scans and object updates with independent rebuilds."""

import argparse
import json
import os
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np

from os_render import Session, store

from .stress import memory, repeated
from .ultra import sample


def run(root, n, frames, moves):
    root.mkdir(parents=True, exist_ok=True)
    src = repeated(n)
    handle = store.publish(src, root / "store")["scene"]
    pre = Session().request(
        dict(op="prepare", scene=handle, spatial=True, memory_mb=4096)
    )
    scene = Session()
    scene.request(dict(op="load", scene=handle))
    stats = []
    stop = Event()
    t = Thread(target=sample, args=(stop, stats, root), daemon=True)
    t.start()
    report = dict(parts=n, triangles=12 * n, frames=frames, moves=moves, pre=pre)
    side = int(np.ceil(n**0.5))
    centre = side // 2 * (side + 1)
    indices = [centre + a * side + b for a, b in [(-7, 0), (9, -4), (1, 6), (-3, 11)]]
    assert min(indices) > 0 and max(indices) < n
    ids = [f"part-{i}" for i in indices]
    size = [1280, 800]
    common = dict(size=size, memory_mb=4096, max_pixels=1_100_000, device="cuda")
    request = dict(common, op="scan", targets=ids, context_bytes=10000)
    try:
        start = time.perf_counter()
        first = scene.request(dict(request, camera=dict(view="top")))
        report["cold"] = time.perf_counter() - start
        assert first["visible"] == len(ids) and first["spatial"]["cache"] == "mmap", (
            first
        )
        assert first["readback_bytes"] == len(ids) * 24
        fixed = first["views"][0]["camera"]
        print("initialized", n, report["cold"], first["spatial"], flush=True)
        frame_request = dict(
            common, outputs=["object", "depth", "triangle", "linear"], camera=fixed
        )
        scan = []
        patch = []
        seen = confirmed = 0
        measurements = []
        for i in range(frames):
            theta = i * 0.01
            eye = [
                side + side * 0.32 * np.sin(theta),
                side + side * 0.32 * np.cos(theta),
                side * 5.0,
            ]
            before = time.perf_counter()
            r = scene.request(dict(request, camera=dict(eye=eye, up=[0, 1, 0])))
            scan.append(time.perf_counter() - before)
            assert (
                r["readback_bytes"] == 24 * len(ids)
                and r["spatial"]["cache"] == "memory"
            )
            for row in r["results"]:
                if row["status"] == "visible":
                    seen += 1
                if row.get("pick", {}).get("status") == "ok":
                    assert row["pick"]["id"] == row["id"]
                    confirmed += 1
            if i % 100 == 0:
                measurements.append([i, memory()])
            if (root / "cancel").exists():
                raise InterruptedError("cancelled")
        report.update(
            observed=seen,
            confirmed=confirmed,
            readback_bytes=frames * 24 * len(ids),
            samples=measurements,
        )
        print("scan", len(scan), np.percentile(scan, [50, 95]), confirmed, flush=True)
        original = scene.device_frame(frame_request)
        warm = memory()
        for i in range(moves):
            which = i % len(ids)
            index = indices[which]
            step = dict(
                translate=[
                    2 * (index % side) + 0.31 * np.sin(i * 0.31 + 0.3),
                    2 * (index // side) + 0.28 * np.cos(i * 0.21),
                    0.1 * (index % 7),
                ]
            )
            src["objects"][index].update(step)
            before = time.perf_counter()
            result = scene.device_frame(dict(frame_request, patch={ids[which]: step}))
            patch.append(time.perf_counter() - before)
            assert result["gpu_update"] == dict(
                strategy="vertex_patch", vertices=8, triangles=0, objects=1
            ), result["gpu_update"]
            if (root / "cancel").exists():
                raise InterruptedError("cancelled")
        report.update(
            warm=warm, after_motion=memory(), last_update=result["gpu_update"]
        )
        print("motion", len(patch), np.percentile(patch, [50, 95]), flush=True)
        before = time.perf_counter()
        reference = Session().device_frame(dict(frame_request, scene=src))
        report["full_rebuild"] = time.perf_counter() - before
        for k, raw in result["arrays"].items():
            np.testing.assert_array_equal(
                np.asarray(raw), np.asarray(reference["arrays"][k])
            )
        assert (
            result["geometry_id"] == reference["geometry_id"]
            and original["geometry_id"] != result["geometry_id"]
        )
        report["p50_p95_p99_ms"] = {
            k: (np.percentile(v, [50, 95, 99]) * 1000).tolist()
            for k, v in [("scan", scan), ("motion", patch)]
        }
        report["pixel_equal"] = True
    finally:
        stop.set()
        t.join()
    if stats:
        report.update(
            peak={
                k: max(sample[k] for sample in stats)
                for k in ("total_mib", "busy", "temperature", "watts")
            }
        )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(
        report["p50_p95_p99_ms"], report.get("peak"), report["full_rebuild"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--frames", type=int, default=1000)
    p.add_argument("--moves", type=int, default=50)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
