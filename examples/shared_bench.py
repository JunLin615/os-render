"""Paired process-local and shared preparation on the same immutable scene."""

import argparse
import hashlib
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from os_render import Session, store

from .stress import memory, repeated


def reader(handle, folder, started, loaded, report):
    try:
        s = Session()
        started.wait(timeout=120)
        start = time.perf_counter()
        state = s.request(dict(op="load", scene=handle))
        seconds = time.perf_counter() - start
        loaded.wait(timeout=120)
        sample = memory()
        begin = time.perf_counter()
        params = dict(
            size=[800, 520],
            outputs=["object", "depth", "triangle"],
            memory_mb=2048,
            camera=dict(view="top"),
            out=str(folder),
        )
        result = s.request(params)
        first = time.perf_counter() - begin
        times = []
        for _ in range(4):
            now = time.perf_counter()
            again = s.request(params)
            assert again["reused"] == result["objects"]
            times.append(time.perf_counter() - now)
        digest = hashlib.sha256()
        with np.load(folder / "data.npz") as arrays:
            for k in sorted(arrays):
                digest.update(np.ascontiguousarray(arrays[k]))
        trace = s.request(
            dict(
                op="query",
                memory_mb=2048,
                rays=[dict(origin=[20.3, 16.1, 30], direction=[0, 0, -1])],
            )
        )
        hit = trace["results"][0]
        assert hit["status"] == "ok", hit
        report.put(
            dict(
                pid=os.getpid(),
                prepared=state["prepared"],
                load=seconds,
                first=first,
                warm=float(np.median(times)),
                spatial=trace["spatial"]["cache"],
                hit=hit["hits"][0]["id"],
                digest=digest.hexdigest(),
                loaded=sample,
                after=memory(),
            )
        )
    except BaseException as exc:
        report.put(dict(error=repr(exc)))
        started.abort()
        loaded.abort()
        raise


def run_group(handle, root, count):
    ctx = get_context("spawn")
    report = ctx.Queue()
    started, loaded = ctx.Barrier(count), ctx.Barrier(count)
    workers = [
        ctx.Process(
            target=reader, args=(handle, root / str(i), started, loaded, report)
        )
        for i in range(count)
    ]
    t = time.perf_counter()
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=150)
            if worker.exitcode != 0:
                raise RuntimeError(f"reader {worker.pid} failed {worker.exitcode}")
        records = [report.get(timeout=5) for _ in workers]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join()
        report.close()
    assert len({r["pid"] for r in records}) == count
    return dict(
        seconds=time.perf_counter() - t,
        readers=records,
        median_load=float(np.median([r["load"] for r in records])),
        median_frame=float(np.median([r["first"] for r in records])),
        median_warm=float(np.median([r["warm"] for r in records])),
        private_mb=sum(r["after"].get("private", 0) for r in records) / 1e6,
    )


def run(root, n, readers):
    root.mkdir(parents=True, exist_ok=False)
    handle = store.publish(repeated(n), root / "inputs")["scene"]
    baseline = run_group(handle, root / "raw", readers)
    assert all(r["prepared"] == "absent" for r in baseline["readers"])
    print(
        "Raw median load and frame",
        baseline["median_load"],
        baseline["median_frame"],
        flush=True,
    )
    prep = Session().request(
        dict(op="prepare", scene=handle, spatial=True, memory_mb=4096)
    )
    mapped = run_group(handle, root / "mapped", readers)
    assert all(
        r["prepared"] == "mmap" and r["spatial"] == "mmap" for r in mapped["readers"]
    )
    combined = baseline["readers"] + mapped["readers"]
    assert (
        len({r["hit"] for r in combined}) == len({r["digest"] for r in combined}) == 1
    )
    report = dict(
        n=n,
        workers=readers,
        raw=baseline,
        prepared=prep,
        mapped=mapped,
        storage=store.info(root / "inputs"),
    )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    for r in [baseline, mapped]:
        print({k: v for k, v in r.items() if k != "readers"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--readers", type=int, default=4)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
