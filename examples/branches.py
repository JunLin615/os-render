"""Independent agents branch from one immutable grid. Every result checks 16 poses."""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from os_render import Session, store
from os_render.durable import Queue

from .pose_batches import plan
from .stress import repeated


def targets(side, index):
    changed = (index * 11 + 7) % 16
    x0 = side // 2 - 2
    for i in range(16):
        x, y = x0 + i % 4, x0 + i // 4
        k = y * side + x
        z = 0.1 * (k % 7)
        edit = None
        if i == changed and index % 7:
            z = 0.05 + 0.48 * ((index * 19) % 257) / 257
            edit = dict(translate=[2 * x, 2 * y, z])
        yield f"part-{k}", k, x, y, z + 0.45, edit


def prepare_client(gate):
    global _gate
    _gate = gate


def submit(root, handle, side, agent, jobs, clients, broker, group_size, replay_group):
    _gate.wait(timeout=120)
    q = Queue(root / "spool")
    batch = []
    keys = []
    for i in range(agent, jobs, clients):
        rows = list(targets(side, i))
        data = dict(scene=handle, seed=i, timeout=180, memory_mb=8192)
        edits = {name: step for name, _, _, _, _, step in rows if step}
        if edits:
            data["patch"] = edits
        if i % 4 == 1:
            data.update(
                op="query",
                context_bytes=100000,
                layers=2,
                rays=[
                    dict(
                        origin=[2 * x + 0.125, 2 * y + 0.0625, 10], direction=[0, 0, -1]
                    )
                    for _, _, x, y, _, _ in rows
                ],
            )
        else:
            t = side - 1
            data.update(
                size=[128, 128],
                device="cpu" if i % 4 == 3 else "cuda",
                vram_mb=5600,
                outputs=["depth", "object"],
                camera=dict(eye=[t, t, 40], target=[t, t, 0], up=[0, 1, 0], span=16),
            )
        keys.append(i)
        batch.append(data)
    reset = {
        name: dict(translate=[2 * x, 2 * y, 0.1 * (k % 7)])
        for name, k, x, y, _, _ in targets(side, 0)
    }
    batch, positions = plan(batch, group_size=group_size, reset=reset)
    if replay_group:
        for request in batch:
            if "timeline" in request:
                request["resume_frames"] = False
    if broker:
        result = q.apply_many(batch, agent=f"fork-{agent}", broker=broker, timeout=1200)
        assert result["counts"] == {"done": len(batch)}
    else:
        result = q.submit_many(batch, agent=f"fork-{agent}")
    assert result["accepted"] == len(batch)
    records = result.pop("jobs")
    return (
        os.getpid(),
        {
            i: (records[slot]["job"], frame)
            for i, (slot, frame) in zip(keys, positions, strict=True)
        },
        result,
    )


def run(
    root,
    side=256,
    clients=8,
    jobs=48,
    reuse=None,
    workers=3,
    cooperate=False,
    share_seconds=0,
    group_size=1,
    replay_group=False,
    reference=None,
):
    if (
        not 32 <= side <= 1000
        or side % 2
        or not 1 <= clients <= 32
        or jobs > 1024
        and not cooperate
        or not clients <= jobs <= clients * 256
    ):
        raise ValueError(
            "even side 32..1000, 1..256 jobs per client, use --cooperate for >1024 jobs"
        )
    root.mkdir(exist_ok=False, parents=True)
    if reuse:
        source = json.loads((reuse / "handle.json").read_text())
        assert source["parts"] == side * side
        handle = source["scene"]
    else:
        handle = store.publish(repeated(side * side), root / "library")["scene"]
    (root / "handle.json").write_text(json.dumps(dict(parts=side * side, scene=handle)))
    with Session() as s:
        s.request(
            dict(op="prepare", scene=handle, memory_mb=12288, spatial=True, timeout=300)
        )
    queue = Queue(root / "spool")
    started = time.perf_counter()
    ids = {}
    pids = set()
    runs = waits = 0
    broker = dict(
        memory_mb=(workers + 1) * 8192, workers=workers, share_seconds=share_seconds
    )
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=clients,
        mp_context=ctx,
        initializer=prepare_client,
        initargs=(ctx.Barrier(clients),),
    ) as exe:
        work = [
            exe.submit(
                submit,
                root,
                handle,
                side,
                k,
                jobs,
                clients,
                broker if cooperate else None,
                group_size,
                replay_group,
            )
            for k in range(clients)
        ]
        for task in work:
            pid, chunk, info = task.result()
            runs += info.get("broker_runs", 0)
            waits += info.get("backpressure", False)
            pids.add(pid)
            ids.update(chunk)
    assert len(set(ids.values())) == jobs and len(pids) == clients
    unique = list(dict.fromkeys(job for job, _ in ids.values()))
    t = time.perf_counter()
    print(
        "applied" if cooperate else "submitted",
        len(ids),
        len(pids),
        round(t - started, 4),
        flush=True,
    )
    if cooperate:
        timing = dict(apply=t - started, broker_runs=runs, backpressure_clients=waits)
        assert queue.stats()["counts"] == {"done": len(unique)}
    else:
        summary = queue.drive(unique, **broker, timeout=900)
        timing = dict(submit=t - started, drive=time.perf_counter() - t)
        assert summary["counts"] == {"done": len(unique)}, summary["counts"]
    stats = Counter()
    seconds = []
    digest = hashlib.sha256()
    groups = {}
    label_bytes = 0
    label_tables = 0
    for i in range(jobs):
        job, frame = ids[i]
        if job not in groups:
            state = queue.wait(job, timeout=1)
            row = queue.history(job)["runs"]
            assert state["attempt"] == len(row) == 1
            if row[0].get("cache_hit"):
                stats["hits"] += 1
            seconds.append(row[0]["seconds"])
            location = Path(state["out"])
            if (location / "objects.bin").exists():
                label_bytes += (location / "objects.bin").stat().st_size
                label_tables += 1
            if frame is not None:
                assert (location / "objects.index").exists()
                groups[job] = (
                    location,
                    json.loads((location / "render.json").read_bytes())["frames"],
                )
            else:
                result = state["result"]
        if frame is not None:
            base, frames = groups[job]
            location = base / str(frame)
            result = frames[frame]
            assert Path(result["out"]).resolve() == location.resolve()
            assert not (location / "objects.bin").exists()
        stats[result["backend"]] += 1
        if i % 4 == 1:
            assert result["backend"] == "cpu-float64"
            for ray, (name, k, x, y, z, _) in zip(
                result["results"], targets(side, i), strict=True
            ):
                hit = ray["hits"][0]
                assert (
                    ray["status"] == "ok"
                    and hit["id"] == name
                    and abs(hit["mesh_point_mm"][2] - z) < 1e-8
                )
                digest.update(json.dumps(hit, sort_keys=True).encode())
        else:
            assert result["backend"] == ("cpu" if i % 4 == 3 else "cuda-primary")
            if result["gpu_update"]:
                stats[result["gpu_update"]["strategy"]] += 1
            with np.load(location / "data.npz") as arrays:
                label, depth = arrays["object"], arrays["depth"]
                digest.update(label.tobytes())
                digest.update(depth.tobytes())
                for name, k, x, y, z, _ in targets(side, i):
                    u = 64 + 8 * (2 * x - side + 1) + 1
                    v = 64 - 8 * (2 * y - side + 1)
                    assert (
                        label[v, u] == k and abs(float(depth[v, u]) - (40 - z)) < 0.0003
                    ), (i, name, label[v, u], depth[v, u], 40 - z)
    result = dict(
        parts=side * side,
        jobs=jobs,
        queue_jobs=len(unique),
        group_size=group_size,
        replay_group=replay_group,
        label_bytes=label_bytes,
        label_tables=label_tables,
        clients=clients,
        client_pids=len(pids),
        cpu_workers=workers,
        share_seconds=share_seconds,
        validation=16 * jobs,
        counts=dict(stats),
        **timing,
        total=time.perf_counter() - started,
        worker_p50_p95_ms=(np.percentile(seconds, [50, 95]) * 1000).tolist(),
        sha256=digest.hexdigest(),
    )
    if reference:
        original = json.loads((reference / "report.json").read_bytes())
        assert all(
            result[k] == original[k] for k in ("parts", "jobs", "sha256", "validation")
        )
        result["matches_reference"] = True
    (root / "report.json").write_text(
        json.dumps(
            dict(
                **result,
                jobs_by_index={i: job for i, (job, _) in ids.items()},
                frames_by_index={
                    i: frame for i, (_, frame) in ids.items() if frame is not None
                },
            ),
            indent=2,
        )
    )
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--side", type=int, default=256)
    p.add_argument("--jobs", type=int, default=48)
    p.add_argument("--clients", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--cooperate", action="store_true")
    p.add_argument("--share-seconds", type=int, default=0)
    p.add_argument("--group-size", type=int, default=1)
    p.add_argument(
        "--replay-group",
        action="store_true",
        help="retry failed timelines as a whole without per-frame receipts",
    )
    p.add_argument("--reference", type=Path)
    run(**vars(p.parse_args()))
