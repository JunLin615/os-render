"""Compare fixed-camera editing, world-space checks and full independent rebuilds."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from os_render import Session, store

from .stress import memory, repeated


def run(root, n=100000, moves=8, device="cpu"):
    root.mkdir(exist_ok=False, parents=True)
    scene = repeated(n)
    side = int(np.ceil(np.sqrt(n)))
    handle = store.publish(scene, root / "store")["scene"]
    Session().request(dict(op="prepare", scene=handle, memory_mb=3584, spatial=True))
    s = Session()
    s.request(dict(op="load", scene=handle))
    y, x = side // 2, side // 2
    index = y * side + x
    target = f"part-{index}"
    view = dict(
        eye=[side, side, 2 * side],
        target=[side, side, 0],
        span=side * 2.01,
        up=[0, 1, 0],
    )
    opts = dict(
        camera=view,
        device=device,
        size=[1024, 768],
        outputs=["object", "depth", "triangle", "rgb"],
        memory_mb=3584,
    )
    q = dict(
        op="query",
        rays=[
            dict(origin=[2 * x + dx, 2 * y + 0.11, 4], direction=[0, 0, -1])
            for dx in [-2.1, -0.74, 0.11, 0.74, 2.1]
        ],
        layers=3,
        memory_mb=3584,
    )
    t = time.perf_counter()
    s.request(dict(opts, out=str(root / "initial")))
    first = s.request(q)
    cold = time.perf_counter() - t
    rows = []
    print("initial", cold, first["spatial"], flush=True)
    for i in range(moves):
        change = dict(
            translate=[
                2 * x + 0.68 * np.cos(i * 0.91),
                2 * y + 0.53 * np.sin(i * 0.73),
                0.02 * i,
            ]
        )
        scene["objects"][index].update(change)
        a = time.perf_counter()
        s.request(dict(op="patch", patch={target: change}))
        b = time.perf_counter()
        frame = s.request(dict(opts, out=str(root / "frame")))
        c = time.perf_counter()
        result = s.request(q)
        d = time.perf_counter()
        costs = [1000 * (v - u) for u, v in [(a, b), (b, c), (c, d), (a, d)]]
        rows.append(dict(ms=costs, spatial=result["spatial"], reused=frame["reused"]))
        if i % 5 == 0:
            print(
                i,
                [round(t, 2) for t in costs],
                result["spatial"],
                frame["reused"],
                flush=True,
            )
    start = time.perf_counter()
    fresh = Session()
    fresh.request(dict(opts, scene=scene, out=str(root / "reference")))
    reference = fresh.request(q)
    full = time.perf_counter() - start
    assert result["results"] == reference["results"]
    with (
        np.load(root / "frame" / "data.npz") as inc,
        np.load(root / "reference" / "data.npz") as expected,
    ):
        for key in expected.files:
            np.testing.assert_array_equal(inc[key], expected[key])
    geoms = [
        json.loads((root / p / "frame.json").read_text())["geometry_id"]
        for p in ("frame", "reference")
    ]
    assert geoms[0] == geoms[1]
    summary = dict(
        parts=n,
        triangles=n * 12,
        device=device,
        moves=moves,
        first_s=cold,
        fresh_s=full,
        p50_p95_ms=np.percentile([x["ms"] for x in rows], [50, 95], axis=0).tolist(),
        fields=["patch", "frame_to_disk", "query", "total"],
        memory=memory(),
        equal=True,
    )
    print(json.dumps(summary))
    (root / "report.json").write_text(json.dumps(dict(**summary, steps=rows), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--moves", type=int, default=8)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(**vars(p.parse_args()))
