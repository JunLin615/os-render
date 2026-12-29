"""Compare two installed Studio runtimes on the same mesh stage in ABBA order."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(request, folder):
    from importlib.metadata import version

    import os_render

    q = read(request)
    required = q["device"] + "-studio"
    with os_render.Session() as session:
        start = time.monotonic()
        result = session.request(dict(q, out=str(folder)))
        elapsed = time.monotonic() - start
    frames = result["frames"]
    assert len(frames) == len(q["views"])
    assert all(f["backend"] == required and not f["fallback"] for f in frames)
    plans = [f["studio_plan"] for f in frames]
    times = [f["seconds"] for f in frames]
    entry = dict(
        version=os_render.capabilities()["version"],
        runtime={k: version(k) for k in ("numpy", "drjit", "mitsuba", "pillow")},
        device=required,
        seconds=elapsed,
        warm_median_s=statistics.median(times[2:]),
        times=times,
        scene_cache=[p.get("scene_cache") for p in plans],
        built=[p.get("shape_groups_built") for p in plans],
        reused=[p.get("shape_groups_reused") for p in plans],
    )
    (folder / "run.json").write_text(json.dumps(entry))


def difference(root, frames, index):
    worst = 0
    abs_sum = changed = total = 0
    max_linear = 0.0
    for i in range(frames):
        paths = [root / str(k) / str(i) for k in (0, index)]
        data = []
        for path in paths:
            with Image.open(path / "rgb.png") as image:
                data.append(np.asarray(image.convert("RGB"), dtype=np.int16))
        assert data[0].shape == data[1].shape and np.ptp(data[0]) > 0
        delta = np.abs(data[0] - data[1])
        worst = max(worst, int(delta.max()))
        changed += int(np.count_nonzero(delta))
        abs_sum += int(delta.sum())
        total += delta.size
        x, y = [np.load(path / "linear.npy", allow_pickle=False) for path in paths]
        assert (
            x.shape == y.shape == data[0].shape
            and np.isfinite(x).all()
            and np.isfinite(y).all()
        )
        max_linear = max(max_linear, float(np.max(np.abs(x - y))))
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)
    assert worst <= 1 and changed / total < 1e-4
    return dict(
        max_rgb_error=worst,
        changed_channels=changed,
        channels=total,
        mae=abs_sum / total,
        max_linear_error=max_linear,
    )


def compare(opts):
    root = opts.root.resolve()
    if not (4 <= opts.frames <= 64 and 1 <= opts.copies <= 64 and opts.stride >= 1):
        raise ValueError("need 4..64 frames, 1..64 copies and a positive stride")
    stage = read(opts.stage)
    views = read(opts.views)["views"]
    cameras = [views[(i * opts.stride) % len(views)] for i in range(opts.frames)]
    originals = stage["objects"].copy()
    if opts.copies > 1:
        if any(
            "parent" in o
            or "matrix" in o
            or "vertices" not in o
            or "triangles" not in o
            for o in originals
        ):
            raise ValueError(
                "copies require flat triangle meshes with world-space vertices"
            )
        for i in range(1, opts.copies):
            for obj in originals:
                if obj["id"] in opts.singleton:
                    continue
                vertices = np.asarray(obj["vertices"]) + [0.0, opts.pitch * i, 0.0]
                stage["objects"].append(
                    dict(obj, id=f"copy{i}/" + obj["id"], vertices=vertices.tolist())
                )
    q = dict(
        scene=stage,
        views=cameras,
        mode="studio",
        device=opts.device,
        seed=802,
        threads=2,
        outputs=["rgb", "linear"],
        storage="npy",
        size=[192, 120],
        spp=opts.spp,
        vram_mb=2300,
        memory_mb=4096,
        max_depth=8,
        smooth_angle=25,
        timeout=600,
    )
    root.mkdir(parents=True, exist_ok=False)
    request = root / "request.json"
    request.write_text(json.dumps(q, allow_nan=False))
    runs = []
    for i, exe in enumerate(
        (opts.baseline, opts.candidate, opts.candidate, opts.baseline)
    ):
        folder = root / str(i)
        subprocess.run(
            [
                str(exe.resolve()),
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                str(request),
                str(folder),
            ],
            check=True,
            timeout=750,
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        )
        row = read(folder / "run.json")
        if i:
            row.update(difference(root, opts.frames, i))
        if i in (1, 2):
            assert row["scene_cache"][0] == "cold" and row["built"][0] > 0
            assert all(x == 0 for x in row["built"][1:])
            assert all(x == row["built"][0] for x in row["reused"][1:])
        runs.append(row)
        print(
            i,
            row["version"],
            row["warm_median_s"],
            row.get("changed_channels"),
            flush=True,
        )
    assert all(r["runtime"] == runs[0]["runtime"] for r in runs)
    assert (
        runs[0]["version"] == runs[3]["version"]
        and runs[1]["version"] == runs[2]["version"]
    )
    before, after = [
        statistics.median(v for i in pair for v in runs[i]["times"][2:])
        for pair in ((0, 3), (1, 2))
    ]
    summary = dict(
        runs=runs,
        frames=opts.frames,
        device=opts.device,
        spp=opts.spp,
        copies=opts.copies,
        triangles=sum(len(o["triangles"]) for o in stage["objects"]),
        request_sha256=digest(request),
        stage_sha256=digest(opts.stage),
        views_sha256=digest(opts.views),
        baseline_median_s=before,
        candidate_median_s=after,
        ratio=before / after,
    )
    (root / "report.json").write_text(json.dumps(summary, indent=2))
    print("warm", before, after, before / after)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        for key in ("baseline", "candidate", "stage", "views", "root"):
            p.add_argument(key, type=Path)
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        p.add_argument("--frames", type=int, default=8)
        p.add_argument("--spp", type=int, default=4)
        p.add_argument("--copies", type=int, default=1)
        p.add_argument("--pitch", type=float, default=30.0)
        p.add_argument("--singleton", action="append", default=[])
        p.add_argument("--stride", type=int, default=7)
        compare(p.parse_args())
