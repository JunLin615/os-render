"""Multi-process load and failure accounting for a single shared queue.

Use an empty destination. Each request is sent by different client processes.
Timing includes IPC, scene verification, output hashing and durable publication.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from threading import Event

import numpy as np

from os_render import Session, store
from os_render.durable import Queue

from .stress import lattice, repeated


def request(handles, index, gpu, ordered_studio=False):
    assembly, grid = handles
    choice = index % 8
    q = dict(
        scene=assembly,
        object_table="auto",
        size=[384, 256],
        memory_mb=768,
        timeout=180,
        outputs=["rgb"],
        exposure=(index % 19) * 0.025,
        seed=index,
    )
    if choice in (0, 2, 5):
        rng = np.random.default_rng(index)
        q.update(
            scene=grid,
            op="query",
            rays=[
                dict(origin=[float(x), float(y), 1600], direction=[0, 0, -1])
                for x, y in rng.uniform([10, 10], [1010, 500], (24, 2))
            ],
        )
    elif choice in (1, 4) and gpu:
        q.update(
            scene=grid,
            size=[960, 640],
            device="cuda",
            camera=dict(eye=[index * 2.0, -1400, 1500]),
            memory_mb=1280,
        )
    elif choice == 7 and gpu:
        q.update(
            mode="studio",
            size=[640, 400],
            device="cuda",
            spp=24,
            passes=3,
            max_depth=5,
            memory_mb=1024,
            vram_mb=2048,
        )
        if ordered_studio:
            # Preserve the three checkpoint writes of the batched-sample case.
            q.update(ordered_samples=True, checkpoint_every=8)
    else:
        q.update(camera=dict(view="top" if choice == 6 else "iso"))
        if not gpu:
            q["exposure"] = index * 0.001
    return q


_start_gate = None


def _set_start_gate(gate):
    global _start_gate
    _start_gate = gate


def submit(
    directory,
    handles,
    client,
    clients,
    each,
    copies,
    gpu,
    ordered_studio=False,
    submit_size=None,
):
    q = Queue(directory)
    if _start_gate is not None:
        _start_gate.wait(timeout=120)
    t = time.perf_counter()
    jobs = []
    duplicate = 0
    limit = each if submit_size is None else submit_size
    for start in range(0, copies * each, limit):
        # The request stream and ownership stay identical across batch sizes.
        batch = [
            request(
                handles,
                (client * each + offset) % (clients * each),
                gpu,
                ordered_studio,
            )
            for offset in range(start, min(start + limit, copies * each))
        ]
        result = q.submit_many(batch, agent=f"client-{client}")
        jobs.extend(row["job"] for row in result["jobs"])
        duplicate += result["duplicates"]
    return dict(
        client=client,
        pid=os.getpid(),
        jobs=jobs,
        duplicate=duplicate,
        start=t,
        seconds=time.perf_counter() - t,
    )


def sample(directory, stop, out, path):
    q = Queue(directory)
    gpu = shutil.which("nvidia-smi")
    last = 0
    with path.open("w") as stream:
        while not stop.is_set():
            now = time.monotonic()
            data = q.stats()
            data.update(t=now)
            if gpu and now - last >= 0.5:
                last = now
                try:
                    text = subprocess.check_output(
                        [
                            gpu,
                            "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits",
                        ],
                        timeout=3,
                        text=True,
                    )
                    mem, util, temp, power = text.splitlines()[0].split(", ")
                    data.update(
                        memory=int(mem),
                        utilization=int(util),
                        temperature=int(temp),
                        power=float(power),
                    )
                except (ValueError, OSError, subprocess.SubprocessError):
                    pass
            stream.write(json.dumps(data) + "\n")
            stream.flush()
            out.append(data)
            stop.wait(0.07)


def run(
    root,
    clients,
    workers,
    each,
    copies,
    gpu,
    ordered_studio=False,
    burst=False,
    submit_size=None,
):
    if submit_size is not None and not 1 <= submit_size <= 256:
        raise ValueError("submit_size must be in 1..256")
    if ordered_studio and not gpu:
        raise ValueError("ordered Studio requires --gpu")
    if not (
        2 <= clients <= 32
        and 1 <= each <= 256
        and 1 <= copies <= clients
        and clients * each <= 1024
    ):
        raise ValueError(
            "require 2..32 clients, 1..256 unique jobs per client, <=1024 total jobs, copies<=clients"
        )
    root.mkdir(parents=True, exist_ok=False)
    queue = Queue(root / "queue")
    start = time.perf_counter()
    handles = [
        store.publish(scene, root / "store")["scene"]
        for scene in [repeated(10000), lattice(root / "inputs")]
    ]
    prepared = Session().request(dict(op="prepare", scene=handles[0]))
    prebuilt = Session().request(
        dict(
            op="query",
            scene=handles[1],
            rays=[dict(origin=[550, 220, 1600], direction=[0, 0, -1])],
        )
    )["spatial"]
    print("Prepared shared geometry and index", prepared["bytes"], prebuilt, flush=True)
    stop = Event()
    samples = []
    t = time.perf_counter()
    memory_mb = workers * 768 + 1280
    with ThreadPoolExecutor(max_workers=2) as threads:
        service = threads.submit(
            queue.run,
            workers=workers,
            memory_mb=memory_mb,
            worker_limit_mb=4096,
            cache_slots=2,
            stop=stop,
        )
        stats = threads.submit(
            sample, queue.root, stop, samples, root / "samples.jsonl"
        )
        try:
            context = get_context("spawn")
            gate = context.Barrier(clients) if burst else None
            with ProcessPoolExecutor(
                max_workers=clients,
                mp_context=context,
                initializer=_set_start_gate,
                initargs=(gate,),
            ) as pool:
                futures = [
                    pool.submit(
                        submit,
                        queue.root,
                        handles,
                        i,
                        clients,
                        each,
                        copies,
                        gpu,
                        ordered_studio,
                        submit_size,
                    )
                    for i in range(clients)
                ]
                producers = [future.result(timeout=180) for future in futures]
            if burst:
                assert len({p["pid"] for p in producers}) == clients
            submit_seconds = time.perf_counter() - t
            jobs = [job for p in producers for job in p["jobs"]]
            keys = list(dict.fromkeys(jobs))
            assert len(keys) == clients * each and len(jobs) == len(keys) * copies
            assert set(Counter(jobs).values()) == {copies}
            assert sum(p["duplicate"] for p in producers) == len(jobs) - len(keys)
            print(
                "Accepted",
                len(jobs),
                "submissions as",
                len(keys),
                "jobs",
                submit_seconds,
                flush=True,
            )
            while True:
                if service.done():
                    raise RuntimeError(service.result())
                if time.perf_counter() - t > 900:
                    raise TimeoutError("soak test timeout")
                state = queue.status_many(keys)
                if state["pending"] == 0:
                    break
                time.sleep(0.1)
            verified = queue.wait_many(keys, timeout=30)
            elapsed = time.perf_counter() - t
        finally:
            stop.set()
        totals = service.result(timeout=60)
        stats.result(timeout=10)
    records = [queue.status(job) for job in keys]
    errors = [r for r in records if r["status"] != "done"]
    if errors:
        (root / "errors.json").write_text(json.dumps(errors, indent=2))
        raise RuntimeError(str(errors[0])[:700])
    assert totals == verified["counts"] == {"done": len(keys)}
    assert all(r["attempt"] == 1 for r in records)
    assert len(list((queue.root / "results").iterdir())) == len(keys)
    assert all(s["reserved_mb"] <= memory_mb for s in samples)
    assert max(sum(a["lane"] == "gpu" for a in s["running"]) for s in samples) <= 1
    counts = Counter()
    cache = Counter()
    for row in records:
        result = row["result"]
        counts[result.get("backend", "query")] += 1
        if result.get("op") == "query" or "backend" not in result:
            report = json.loads((Path(row["out"]) / "query.json").read_text())
            assert len(report["results"]) == 24 and all(
                r["status"] == "ok" for r in report["results"]
            )
            cache[report["spatial"]["cache"]] += 1
        else:
            assert result["fallback"] is None
            if result["backend"] == "cuda-studio":
                assert result["studio_plan"]["ordered_samples"] == ordered_studio
                assert result["studio_plan"]["passes"] == (24 if ordered_studio else 3)
            cache["scene_hits"] += int(result["scene_reused"])
            cache["packed"] += int(result["prepared"] == "mmap")
            cache["studio_hits"] += int(result["compiled_reused"])

    def peaks(field):
        values = [r[field] for r in samples if field in r]
        return max(values, default=None)

    latencies = [r["updated"] - r["created"] for r in records]
    workers_seen = {a["pid"] for s in samples for a in s["running"] if a["pid"]}
    report = dict(
        clients=clients,
        producers=len({p["pid"] for p in producers}),
        ordered_studio=ordered_studio,
        burst=burst,
        submit_size=submit_size or each,
        transactions_requested=clients
        * ((copies * each - 1) // (submit_size or each) + 1),
        submission_by_client=[
            dict(
                client=p["client"],
                pid=p["pid"],
                duplicate=p["duplicate"],
                start=p["start"] - t,
                seconds=p["seconds"],
            )
            for p in producers
        ],
        cpu_workers=workers,
        workers_seen=len(workers_seen),
        max_active=max(len(s["running"]) for s in samples),
        submissions=len(jobs),
        deduplicated=len(jobs) - len(keys),
        verified=totals,
        attempts=sum(r["attempt"] for r in records),
        timing=dict(
            setup=t - start,
            submit=submit_seconds,
            start_spread_ms=(
                max(p["start"] for p in producers) - min(p["start"] for p in producers)
            )
            * 1000,
            client_p50_p95_max=np.percentile(
                [p["seconds"] for p in producers], [50, 95, 100]
            ).tolist(),
            all_verified=elapsed,
            p50_p95_p99=np.percentile(latencies, [50, 95, 99]).tolist(),
            throughput=len(keys) / elapsed,
        ),
        backends=counts,
        cache=cache,
        memory_mb=memory_mb,
        peak_reserved_mb=peaks("reserved_mb"),
        gpu=dict(
            peak_total_mib=peaks("memory"),
            utilization=peaks("utilization"),
            temperature=peaks("temperature"),
            watts=peaks("power"),
        ),
        storage=store.info(root / "store"),
    )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--clients", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--each", type=int, default=40)
    p.add_argument("--copies", type=int, default=5)
    p.add_argument(
        "--submit-size",
        type=int,
        help="1..256 requests per submit_many call, defaults to --each",
    )
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--ordered-studio", action="store_true")
    p.add_argument(
        "--burst",
        action="store_true",
        help="wait for every client process before submitting",
    )
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
