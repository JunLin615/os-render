"""Reproducible spatial pressure test. Run as python -m examples.spatial_bench."""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from os_render import Session
from os_render.observe import handle, pixel_query


def peak_mb():
    if sys.platform == "win32":
        import ctypes as c

        class Counters(c.Structure):
            _fields_ = [
                ("size", c.c_uint32),
                ("faults", c.c_uint32),
                ("peak", c.c_size_t),
                ("rest", c.c_size_t * 7),
            ]

        counters = Counters()
        if not c.windll.psapi.GetProcessMemoryInfo(
            c.c_void_p(-1), c.byref(counters), c.sizeof(counters)
        ):
            raise OSError("cannot measure peak RSS")
        return counters.peak / 1e6
    import resource

    return (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024)
        / 1e6
    )


def grid(nx, ny, root):
    v = np.zeros(((nx + 1) * (ny + 1), 3))
    v[:, 0] = np.tile(np.arange(nx + 1), ny + 1)
    v[:, 1] = np.repeat(np.arange(ny + 1), nx + 1)
    v[:, 2] = np.sin(v[:, 0] * 0.01) * np.cos(v[:, 1] * 0.01)
    f = np.empty((nx * ny * 2, 3), np.int32)
    a = np.arange(nx * ny, dtype=np.int32)
    a += a // nx
    f[::2] = np.column_stack([a, a + 1, a + nx + 2])
    f[1::2] = np.column_stack([a, a + nx + 2, a + nx + 1])
    np.save(root / "v.npy", v)
    np.save(root / "f.npy", f)
    paths = {"vertices": str(root / "v.npy"), "triangles": str(root / "f.npy")}
    return {"objects": [{"id": "surface", "mesh_npy": paths}]}


def boxes(nx, ny):
    return {
        "assets": {"cube": {"box": [0.85, 0.85, 1]}},
        "objects": [
            {
                "id": f"tile-{i}",
                "asset": "cube",
                "translate": [i % nx + 0.5, i // nx + 0.5, 0],
            }
            for i in range(nx * ny)
        ],
    }


def bench(case, root, quick):
    nx, ny = (1000, 500) if case == "grid" else (100, 100)
    scene = grid(nx, ny, root) if case == "grid" else boxes(nx, ny)
    session = Session()
    session.request({"op": "load", "scene": scene})
    meshes = session._compile()
    # The benchmark supplies the immutable contract of a store-backed scene.
    for m in meshes:
        for k in ("vertices", "triangles"):
            m[k].flags.writeable = False
    session.store_root, session.scene_id = root, case
    rng = np.random.default_rng(42)
    rays = [
        {"origin": [int(x) + 0.23, int(y) + 0.41, 8.0], "direction": [0, 0, -1]}
        for x, y in rng.random((4096, 2)) * [nx, ny]
    ]
    q = {"op": "query", "context_bytes": 10_000_000, "rays": rays[:4], "timeout": 240}
    report = {"case": case, "triangles": sum(len(m["triangles"]) for m in meshes)}

    def call(label, n):
        start = time.perf_counter()
        data = handle(session, meshes, {**q, "rays": rays[:n]})
        report[label] = round(time.perf_counter() - start, 6)
        assert all(
            r["status"] == "ok" and r["count"] == (1 if case == "grid" else 2)
            for r in data["results"]
        )
        if "spatial" in data:
            report[label + "_cache"] = data["spatial"]["cache"]

    call("cold4", 4)
    call("warm32", 32)
    meta = {
        "size": [1, 1],
        "mode": "solid",
        "source": {},
        "settings": {},
        "camera": {
            "eye": rays[0]["origin"],
            "target": [*rays[0]["origin"][:2], 0],
            "up": [0, 1, 0],
            "span": 1,
            "perspective": False,
        },
    }
    start = time.perf_counter()
    hit = pixel_query(
        meshes,
        meta,
        [0, 0],
        **({"session": session} if hasattr(session, "_spatial") else {}),
    )
    report["pick"] = round(time.perf_counter() - start, 6)
    assert hit["status"] == "ok"
    if not quick:
        call("warm4096", 4096)
        session._spatial = None
        call("reopen4", 4)
    report["index_bytes"] = sum(
        p.stat().st_size for p in (root / "spatial").glob("*.bvh")
    )
    report["process_peak_mb"] = round(peak_mb(), 2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["grid", "assembly"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(bench(args.case, Path(folder), args.quick)))
