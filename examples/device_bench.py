"""End-to-end CUDA/OptiX primary surfaces, host transfer and file timing."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter as now

import numpy as np

from os_render import Session, store
from os_render.runtime import gpu_info

from .stress import lattice, memory, repeated


def bench(root, case, n, size, frames, all_channels):
    root.mkdir(parents=True, exist_ok=True)
    scene = lattice(root / "inputs", n) if case == "mesh" else repeated(n)
    start = now()
    handle = store.publish(scene, root / "store")["scene"]
    published = now() - start
    del scene
    prep = None
    if case == "parts":
        prep = Session().request(dict(op="prepare", scene=handle, memory_mb=3072))
    s = Session()
    start = now()
    load = s.request(dict(op="load", scene=handle))
    load_time = now() - start
    outputs = ["linear", "object", "depth"]
    if all_channels:
        outputs += ["normal", "world", "rgb", "weights", "triangle", "face"]
    options = dict(
        outputs=outputs,
        size=size,
        max_pixels=size[0] * size[1],
        vram_mb=3584,
        memory_mb=3584,
    )
    before = gpu_info()
    start = now()
    first = s.device_frame(options)
    cold = now() - start
    assert first["backend"] == "cuda-primary"
    print(case, n, "load", load_time, load["prepared"], "first", cold, flush=True)
    for name, a in first["arrays"].items():
        assert a.__dlpack_device__()[0] == 2, name
        assert a.shape[:2] == (size[1], size[0])
    cam = first["camera"]
    del first
    times = []
    moved = []
    copy = []
    prev = None
    for step in range(frames):
        moving = step % 2 == 1
        if moving:
            target = np.asarray(cam["target"])
            offset = np.subtract(cam["eye"], target)
            theta = np.pi * step / frames
            mat = np.array(
                [
                    [np.cos(theta), -np.sin(theta), 0],
                    [np.sin(theta), np.cos(theta), 0],
                    [0, 0, 1],
                ]
            )
            camera = dict(cam, eye=(mat @ offset + target).tolist())
        else:
            camera = cam
        start = now()
        frame = s.device_frame(dict(options, camera=camera))
        elapsed = now() - start
        (moved if moving else times).append(elapsed)
        assert frame["reused"] == (1 if case == "mesh" else n)
        if step % 10 == 0 or step == frames - 1:
            start = now()
            values = {k: np.array(v, copy=True) for k, v in frame["arrays"].items()}
            copy.append(now() - start)
            if not moving:
                if prev is not None:
                    np.testing.assert_array_equal(values["object"], prev)
                prev = values["object"]
            mask = values["object"] >= 0
            assert mask.any() and np.isfinite(values["depth"][mask]).all()
            assert np.isnan(values["depth"][~mask]).all()
            if all_channels:
                assert np.isfinite(values["normal"][mask]).all()
                np.testing.assert_allclose(values["weights"][mask].sum(1), 1, atol=2e-6)
        del frame
    after = gpu_info()
    disk = []
    for _ in range(3):
        start = now()
        s.request(dict(options, device="cuda", camera=cam, out=str(root / "disk")))
        disk.append(now() - start)
    with np.load(root / "disk/data.npz") as f:
        np.testing.assert_array_equal(f["object"], prev)

    def stats(rows):
        return dict(
            count=len(rows),
            p50_ms=round(float(np.median(rows)) * 1000, 3),
            p95_ms=round(float(np.percentile(rows, 95)) * 1000, 3),
        )

    report = dict(
        case=case,
        n=n,
        size=size,
        outputs=outputs,
        scene_id=handle["scene_id"],
        published=published,
        load=load_time,
        preparation=prep,
        backend="cuda-primary",
        cold=cold,
        fixed=stats(times),
        moving=stats(moved),
        copy=stats(copy),
        files=stats(disk),
        bytes_per_frame=sum(x.nbytes for x in values.values()),
        memory=memory(),
        before=before,
        after=after,
    )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                name: report[name]
                for name in ("fixed", "moving", "copy", "files", "memory", "after")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("case", choices=["mesh", "parts"])
    p.add_argument("n", type=int)
    p.add_argument("--size", nargs=2, type=int, default=[1280, 800])
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--all-channels", action="store_true")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    args = p.parse_args()
    if args.frames < 2:
        p.error("at least 2 frames")
    bench(**vars(args))
