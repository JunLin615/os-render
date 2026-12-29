"""Cross-check sparse maps by analytic truth, independent frame rendering and queue history."""

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from threading import Event, Thread

import numpy as np

from os_render.durable import Queue

from .fault_recovery import _watch
from .tiled_observation import ImageMap, render
from .ultra import sample


def initialize(barrier):
    global gate
    gate = barrier


def client(i, opts):
    gate.wait(timeout=90)
    x, y = 1000 * (i % 5), 1000 * ((3 * i) % 5)
    # A small interest or an overlapping 16 MP window, with duplicate full images.
    region = (
        None
        if i % 4 == 0
        else [x, y, x + 4000, y + 4000]
        if i % 4 != 2
        else [3998, 3998, 4002, 4002]
    )
    k = opts["request"]["scale"]
    if region:
        region = [v * k // 8 for v in region]
    start = time.perf_counter()
    result = render(**opts, agent=f"image-{i}", region=region)
    index = ImageMap(result["index"])
    assert result["backend"] == "cuda-primary"
    x, y, _, _ = result["region"]
    patch = index.read([x, y, x + 4, y + 4])
    check_grid(patch["object"], patch["depth"], k, x, y)
    return dict(result, pid=os.getpid(), seconds=time.perf_counter() - start)


def check_grid(ids, depth, k, x=0, y=0):
    # A 1.60 x 1.65 mm top on a 2 mm pitch. Test the X and Y footprint independently.
    col = np.arange(x, x + ids.shape[1])
    row = np.arange(y, y + ids.shape[0])[:, None]
    hit = (np.abs(2 * ((col % k + 0.5) / k) - 1) < 0.8) & (
        np.abs(2 * ((row % k + 0.5) / k) - 1) < 0.825
    )
    truth = (999 - row // k) * 1000 + col // k
    np.testing.assert_array_equal(ids, np.where(hit, truth, -1))
    assert np.isnan(depth[~hit]).all() and np.isfinite(depth[hit]).all()
    err = np.abs(depth[hit] - (4000 - (0.45 + 0.1 * (truth[hit] % 7))))
    assert err.max(initial=0) < 0.002
    return int(hit.sum()), float(err.max(initial=0))


def interrupt_owner(root, opts, ctx):
    queue = Queue(root / "queue")
    owner = ctx.Process(target=render, kwargs=dict(opts, agent="first"))
    owner.start()
    start = time.perf_counter()
    try:
        while owner.is_alive() and time.perf_counter() - start < 150:
            state = queue.stats()
            published = state["counts"].get("done", 0)
            if published >= 2 and state["running"]:
                job = state["running"][0]["job"]
                row = queue.status(job)
                n = row.get("progress", {}).get("completed", 0)
                if row["status"] == "running" and row.get("pid") and 0 < n < 4:
                    watch = _watch(row["pid"])
                    before = time.perf_counter()
                    owner.kill()
                    owner.join(10)
                    assert (
                        watch() and owner.exitcode != 0 and not (root / "maps").exists()
                    )
                    return job, dict(
                        published=published,
                        partial=n,
                        worker_exit_ms=(time.perf_counter() - before) * 1000,
                    )
            time.sleep(0.01)
        raise RuntimeError("missed mid-group interruption")
    finally:
        if owner.is_alive():
            owner.kill()
        owner.join()


def large(root, reuse, clients, scale, interrupt):
    width = 1000 * scale
    tile = 125 * scale
    source = json.loads((reuse / "handle.json").read_bytes())
    assert source["parts"] == 1_000_000 and 2 <= clients <= 16
    opts = dict(
        root=root,
        tile=[125, 125],
        group_size=4,
        request=dict(
            scene=source["scene"],
            size=[1000, 1000],
            scale=scale,
            outputs=["object", "depth"],
            camera=dict(
                eye=[999, 999, 4000], target=[999, 999, 0], up=[0, 1, 0], span=2000
            ),
            device="cuda",
            memory_mb=12288,
            vram_mb=5600,
            timeout=240,
        ),
        max_output_mb=5120,
        broker=dict(workers=2, memory_mb=16384, share_seconds=60),
    )
    stats = []
    stop = Event()
    monitor = Thread(target=sample, args=(stop, stats, root), daemon=True)
    monitor.start()
    start = time.perf_counter()
    try:
        ctx = get_context("spawn")
        target, loss = interrupt_owner(root, opts, ctx) if interrupt else (None, None)
        if loss:
            print("owner stopped", loss, flush=True)
        with ProcessPoolExecutor(
            max_workers=clients,
            mp_context=ctx,
            initializer=initialize,
            initargs=(ctx.Barrier(clients),),
        ) as exe:
            work = [exe.submit(client, i, opts) for i in range(clients)]
            replies = [task.result() for task in work]
    finally:
        stop.set()
        monitor.join()
    applied = time.perf_counter() - start
    assert len({row["pid"] for row in replies}) == clients
    assert sum(r["accepted"] for r in replies) == (0 if interrupt else 16)
    (root / "clients.json").write_text(json.dumps(replies, indent=2))
    print("processed", clients, applied, flush=True)
    t = time.perf_counter()
    again = render(**opts, agent="verify")
    warm = time.perf_counter() - t
    assert (
        again["index"] == replies[0]["index"]
        and again["duplicates"] == 16
        and again["accepted"] == 0
    )
    image = ImageMap(again["index"])
    assert again["tiles"] == 64 and again["size"] == [width, width]
    queue = Queue(root / "queue")
    jobs = {e["job"] for e in image.data["entries"]}
    assert queue.stats()["counts"] == {"done": 16} and len(jobs) == 16
    runs = {job: queue.history(job)["runs"] for job in jobs}
    assert all(len(run) == (2 if j == target else 1) for j, run in runs.items())
    if loss:
        restored = queue.status(target)["result"]["frames"]
        loss["restored"] = sum(
            step["frame_checkpoint"] == "restored" for step in restored
        )
        assert loss["restored"] >= loss["partial"]
    runs = list(runs.values())
    dirs = [Path(queue.status(job)["out"]) for job in jobs]
    files = [p for folder in dirs for p in folder.rglob("*") if p.is_file()]
    published = sum(p.stat().st_size for p in files)
    labels = [p for p in files if p.name == "objects.bin"]
    assert len(labels) == 16
    steps = Counter()
    for e in image.data["entries"]:
        meta = json.loads(image._file(e, "frame.json").read_bytes())
        steps[meta["gpu_update"]["strategy"]] += 1
    t = time.perf_counter()
    fg = 0
    worst = 0
    for y in range(0, width, tile):
        for x in range(0, width, tile * 2):
            arrays = image.read([x, y, x + tile * 2, y + tile])
            for i in range(0, tile, 100):
                n, err = check_grid(
                    arrays["object"][i : i + 100],
                    arrays["depth"][i : i + 100],
                    scale,
                    x=x,
                    y=i + y,
                )
                fg += n
                worst = max(worst, err)
            del arrays
    verified = time.perf_counter() - t
    assert fg == (36_000_000 if scale == 8 else 168_000_000)
    # Include all seam intersections, two samples on each side and missed gutters.
    pixels = [
        [x + i, y + j]
        for y in range(tile, width, tile)
        for x in range(tile, width, tile)
        for i in (-3, -1, 0, 2)
        for j in (-3, -1, 0, 2)
    ]
    pixels.extend(
        np.random.default_rng(310)
        .integers(0, width, size=(4096 - len(pixels), 2))
        .tolist()
    )
    t = time.perf_counter()
    hits = image.pick(pixels)
    picks = time.perf_counter() - t
    corners = []
    points = []
    k = scale
    for (x, y), result in zip(pixels, hits, strict=True):
        if (
            abs((x % k + 0.5) * 2 / k - 1) > 0.8
            or abs((y % k + 0.5) * 2 / k - 1) > 0.825
        ):
            assert result["status"] == "miss"
            continue
        obj = (999 - y // k) * 1000 + x // k
        corners.append([x, y])
        points.append(result["mesh_point_mm"])
        assert result["status"] == "ok" and result["id"] == f"part-{obj}"
        np.testing.assert_allclose(
            result["mesh_point_mm"],
            [(x + 0.5) * 2 / k - 1, 1999 - (y + 0.5) * 2 / k, 0.45 + 0.1 * (obj % 7)],
            atol=1e-9,
            rtol=0,
        )
    uv = np.asarray(image.project(points))
    np.testing.assert_allclose(uv[:, :2], corners, atol=1e-8, rtol=0)
    report = dict(
        projected=len(uv),
        loss=loss,
        parts=1_000_000,
        triangles=12_000_000,
        device=again["backend"],
        size=again["size"],
        clients=clients,
        requests=sum(r["groups"] for r in replies) + (16 if interrupt else 0),
        deduplicated=sum(r["duplicates"] for r in replies),
        groups=len(jobs),
        attempts=sum(map(len, runs)),
        tiles=again["tiles"],
        cache_hits=sum(bool(r.get("cache_hit")) for job_runs in runs for r in job_runs),
        gpu_updates=dict(steps),
        labels=len(labels),
        label_bytes=sum(p.stat().st_size for p in labels),
        published_bytes=published,
        metadata_bytes=Path(again["index"]).stat().st_size,
        verified_pixels=width * width,
        foreground=fg,
        max_depth_error_mm=worst,
        seam_pixels=784,
        picks=dict(Counter(h["status"] for h in hits)),
        seconds=dict(
            queue_and_client_windows=applied,
            verified_replay=warm,
            analytic=verified,
            picks=picks,
        ),
        peak_sample={
            key: max(r[key] for r in stats)
            for key in ("total_mib", "temperature", "watts", "busy")
        }
        if stats
        else None,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reuse", type=Path, required=True)
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--scale", type=int, choices=[8, 16], default=8)
    parser.add_argument("--interrupt", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(exist_ok=False, parents=True)
    report = large(**vars(args))
    (args.root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
