"""Measure prepared-scene pose edits, GPU self-observation and float64 queries."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from os_render import Session, store

from .stress import memory, repeated


def run(root, reuse=None, side=1000, moves=40, cpu=False):
    if not 32 <= side <= 1000 or moves < 2:
        raise ValueError("side 32..1000 and at least 2 moves required")
    root.mkdir(parents=True, exist_ok=False)
    n = side * side
    common = dict(memory_mb=12288, timeout=300)
    if reuse:
        previous = json.loads((reuse / "handle.json").read_text())
        assert previous["parts"] == n
        handle = previous["scene"]
    else:
        handle = store.publish(repeated(n), root / "store")["scene"]
    (root / "handle.json").write_text(json.dumps(dict(scene=handle, parts=n)))
    t = time.perf_counter
    report = dict(parts=n, triangles=n * 12, moves=moves, gpu=not cpu)
    report["prepared"] = Session().request(
        dict(op="prepare", scene=handle, spatial=True, **common)
    )
    s = Session()
    start = t()
    assert s.request(dict(op="load", scene=handle))["prepared"] == "mmap"
    report["load_s"] = t() - start
    report["loaded_memory"] = memory()
    print("loaded", report["load_s"], report["loaded_memory"], flush=True)
    centre = side // 2
    q = dict(
        **common,
        vram_mb=5600,
        size=[128, 128],
        outputs=["object", "depth"],
        include_ids=False,
    )
    rows = []
    ids = []
    for i in range(-1, moves):
        ix = centre + (i + 1) % 5 - 2
        iy = centre + ((i + 1) // 5) % 5 - 2
        idx = ix + iy * side
        name = f"part-{idx}"
        x = 2 * ix
        y = 2 * iy
        z = 0.1 * (idx % 7) if i < 0 else 0.32 + math.sin(i * 0.192) * 0.22
        camera = dict(eye=[x, y, 2 * side], target=[x, y, 0], up=[0, 1, 0], span=8)
        update = {name: dict(translate=[x, y, z])}
        req = dict(
            **common,
            op="query",
            rays=[
                dict(origin=[x + 0.21875, y - 0.09375, 2 * side], direction=[0, 0, -1])
            ],
            layers=2,
        )
        a = t()
        if i >= 0:
            s.request(dict(op="patch", patch=update))
        b = t()
        if not cpu:
            frame = s.device_frame(dict(q, camera=camera))
            ids.append(frame["geometry_id"])
            report["acceleration_groups"] = frame.get("acceleration_groups")
            if i >= 0:
                assert frame["gpu_update"] == dict(
                    strategy="vertex_patch", vertices=8, triangles=0, objects=1
                )
            arrays = frame["arrays"]
            assert np.asarray(arrays["object"])[65, 67] == idx
            error = abs(
                float(np.asarray(arrays["depth"])[65, 67]) - (2 * side - z - 0.45)
            )
            assert error < 0.0005, error
        c = t()
        result = s.request(req)
        d = t()
        ray = result["results"][0]
        assert ray["status"] == "ok" and ray["hits"][0]["id"] == name, ray
        hit = ray["hits"][0]
        assert abs(hit["mesh_point_mm"][2] - z - 0.45) < 1e-10
        assert result["spatial"]["cache"] == ("mmap" if i < 0 else "refit")
        dur = [
            1000 * (stop - start) for start, stop in ((a, b), (b, c), (c, d), (a, d))
        ]
        if i >= 0:
            rows.append(dur)
        if i in (-1, 0, moves - 1) or i % 20 == 0:
            print(i, [round(x, 2) for x in dur], memory(), flush=True)
    assert cpu or len(set(ids)) == moves + 1
    report.update(
        fields=["patch", "gpu_and_check", "query", "total"],
        memory=memory(),
        first_move_ms=rows[0],
        warm_p50_p95_ms=np.percentile(rows[1:], [50, 95], axis=0).tolist(),
        matches=moves + 1,
        geometry_ids=ids,
        ms=rows,
    )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(report["warm_p50_p95_ms"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--side", type=int, default=1000)
    p.add_argument("--moves", type=int, default=40)
    p.add_argument("--cpu", action="store_true")
    run(**vars(p.parse_args()))
