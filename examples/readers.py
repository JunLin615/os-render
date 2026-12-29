"""Simultaneous independent readers of one prepared grid and spatial index."""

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


def read(handle, out, gate, side):
    try:
        s = Session()
        now = time.perf_counter
        gate.wait(timeout=180)
        a = now()
        state = s.request(dict(op="load", scene=handle))
        assert state["prepared"] == "mmap"
        b = now()
        loaded = memory()
        x = side // 2
        idx = x * (side + 1)
        origin = [x * 2 + 0.125, x * 2 + 0.03, 8]
        q = dict(
            op="query",
            memory_mb=12288,
            layers=2,
            rays=[dict(origin=origin, direction=[0, 0, -1])],
        )
        query = s.request(q)
        hit = query["results"][0]["hits"][0]
        assert query["spatial"]["cache"] == "mmap" and hit["id"] == f"part-{idx}"
        assert abs(hit["mesh_point_mm"][2] - 0.45 - 0.1 * (idx % 7)) < 1e-9
        c = now()
        params = dict(
            out=out,
            outputs=["object", "depth"],
            size=[128, 128],
            camera=dict(
                eye=[x * 2, x * 2, 40], target=[x * 2, x * 2, 0], up=[0, 1, 0], span=16
            ),
            memory_mb=12288,
            object_table="auto",
        )
        assert s.request(params)["object_table"] == "indexed"
        d = now()
        warm = []
        for _ in range(5):
            t = now()
            again = s.request(params)
            warm.append(now() - t)
            assert again["reused"] == side**2
        with np.load(out / "data.npz") as arrays:
            assert arrays["object"][63, 64] == idx
            assert (
                abs(float(arrays["depth"][63, 64]) - (40 - 0.45 - 0.1 * (idx % 7)))
                < 1e-5
            )
        gate.wait(timeout=180)
        data = dict(
            pid=os.getpid(),
            load=b - a,
            query=c - b,
            frame=d - c,
            to_first=d - a,
            warm=np.median(warm),
            loaded=loaded,
            after=memory(),
            hit=hit["id"],
            digest=hashlib.sha256((out / "data.npz").read_bytes()).hexdigest(),
            prepared=state.get("prepared"),
            records=state.get("records"),
            geometry=json.loads((out / "frame.json").read_text())["geometry_id"],
        )
        (out / "reader.json").write_text(json.dumps(data))
        s.close()
    except BaseException:
        gate.abort()
        raise


def run(root, reuse=None, side=1000, readers=4):
    if not 32 <= side <= 1000 or not 1 <= readers <= 32:
        raise ValueError("use a side of 32..1000 and 1..32 readers")
    root.mkdir(exist_ok=False, parents=True)
    if reuse is not None:
        source = json.loads((reuse / "handle.json").read_text())
        handle = source["scene"]
        assert source["parts"] == side * side
    else:
        handle = store.publish(repeated(side * side), root / "library")["scene"]
    (root / "handle.json").write_text(json.dumps(dict(parts=side * side, scene=handle)))
    with Session() as s:
        prepared = s.request(
            dict(op="prepare", scene=handle, spatial=True, memory_mb=12288, timeout=300)
        )
    ctx = get_context("spawn")
    gate = ctx.Barrier(readers)
    procs = []
    start = time.perf_counter()
    try:
        for i in range(readers):
            p = ctx.Process(target=read, args=(handle, root / str(i), gate, side))
            p.start()
            procs.append(p)
        for p in procs:
            p.join(260)
            if p.exitcode != 0:
                raise RuntimeError(f"reader {p.pid} failed with {p.exitcode}")
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
            p.join()
    rows = [
        json.loads((root / str(i) / "reader.json").read_text()) for i in range(readers)
    ]
    assert len({r["pid"] for r in rows}) == len(rows)
    for key in ("hit", "digest", "geometry"):
        assert len({r[key] for r in rows}) == 1
    assert rows[0]["geometry"] == prepared["geometry_id"]
    summary = dict(
        parts=side**2,
        readers=readers,
        wall=time.perf_counter() - start,
        medians={
            k: float(np.median([r[k] for r in rows]))
            for k in ("load", "query", "frame", "to_first", "warm")
        },
        private_mb={
            phase: sum(r[phase]["private"] for r in rows) / 1e6
            if "private" in rows[0][phase]
            else None
            for phase in ("loaded", "after")
        },
        digest=rows[0]["digest"],
    )
    (root / "report.json").write_text(
        json.dumps(dict(**summary, processes=rows, prepared=prepared), indent=2)
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--side", type=int, default=1000)
    p.add_argument("--readers", type=int, default=4)
    run(**vars(p.parse_args()))
