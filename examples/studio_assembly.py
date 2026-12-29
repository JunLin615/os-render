"""Move a single instance inside an actual large mmap-backed Studio assembly."""

import argparse
import json
import math
import os
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np

from os_render import Session

from .stress import memory
from .ultra import sample


def run(root, reuse, device, moves, vram):
    root.mkdir(exist_ok=False, parents=True)
    data = json.loads((reuse / "handle.json").read_bytes())
    n = data["parts"]
    side = math.isqrt(n)
    if side * side != n or n <= 4096 or moves < 2:
        raise ValueError(
            "provide a square megascene fixture with >4096 parts and at least two moves"
        )
    center = side // 2
    index = center * side + center
    name = f"part-{index}"
    xy = 2 * center
    orig = (index % 7) * 0.1
    camera = dict(eye=[xy, xy, 16], target=[xy, xy, 0], up=[0, 1, 0], span=10)
    fixed = dict(camera, eye=[xy + 7, xy - 9, 16])
    common = dict(memory_mb=12288, timeout=360)
    settings = dict(
        **common,
        mode="studio",
        device=device,
        studio_rig=fixed,
        camera=camera,
        vram_mb=vram,
        outputs=["rgb", "linear"],
        storage="npy",
        size=[224, 144],
        ordered_samples=True,
        max_depth=4,
        spp=4,
        seed=110,
        object_table="auto",
    )
    snapshots = []
    shots = []
    stop = Event()
    meter = Thread(target=sample, args=(stop, snapshots, root), daemon=True)
    if device == "cuda":
        meter.start()

    def capture(session, tag, **extra):
        before = time.monotonic()
        request = dict(settings, out=str(root / tag), cancel=str(root / "cancel"))
        request.update(extra)
        report = session.request(request)
        elapsed = time.monotonic() - before
        plan = report["studio_plan"]
        assert report["backend"] == device + "-studio" and not report["fallback"]
        frame = np.load(root / tag / "linear.npy", allow_pickle=False)
        assert np.isfinite(frame).all() and np.ptp(frame) > 0
        record = dict(
            tag=tag,
            seconds=elapsed,
            geometry=json.loads((root / tag / "frame.json").read_bytes())[
                "geometry_id"
            ],
            groups=plan["shape_groups"],
            scanned=plan["geometry_blocks_scanned"],
            rebuilt=plan["shape_groups_built"],
            reused=plan["shape_groups_reused"],
            cache=plan["scene_cache"],
            vram_increment_mb=report.get("vram_increment_mb"),
            memory=memory(),
        )
        shots.append(record)
        (root / "progress.json").write_text(json.dumps(record))
        if len(shots) < 5 or tag == "recheck":
            print(
                tag,
                round(elapsed, 4),
                record["cache"],
                record["rebuilt"],
                record["reused"],
                flush=True,
            )
        return frame

    try:
        with Session() as prepare:
            manifest = prepare.request(
                dict(op="prepare", scene=data["scene"], spatial=True, **common)
            )
            print("prepared", manifest.get("cache"), flush=True)
        with Session() as session:
            loaded = session.request(dict(op="load", scene=data["scene"]))
            assert loaded["prepared"] == "mmap"
            estimate = session.request(dict(settings, op="estimate"))
            print(
                "estimated",
                estimate.get("triangles"),
                estimate.get("gpu_base_estimate_mb"),
                flush=True,
            )
            initial = capture(session, "start")
            assert shots[-1]["rebuilt"] == math.ceil(n / 4096)
            capture(
                session,
                "change-camera",
                camera=dict(camera, eye=[xy + 4, xy, 16], perspective=True),
            )
            assert shots[-1]["cache"] == "compiled" and not shots[-1]["scanned"]
            if device == "cuda":
                assert (
                    shots[-1]["vram_increment_mb"]
                    == 320
                    < shots[0]["vram_increment_mb"]
                )
            capture(
                session,
                "change-light",
                studio_rig=dict(fixed, eye=[xy - 7, xy - 9, 16]),
            )
            assert shots[-1]["cache"] == "geometry" and not shots[-1]["rebuilt"]
            probe = dict(
                **common,
                op="query",
                rays=[
                    dict(origin=[xy + 0.21875, xy - 0.09375, 16], direction=[0, 0, -1])
                ],
                layers=2,
            )
            assert session.request(probe)["results"][0]["status"] == "ok"
            errors = []
            movement = []
            for i in range(moves):
                z = 1.0 + 0.8 * i / moves
                change = {name: dict(translate=[xy, xy, z])}
                session.request(dict(op="patch", patch=change))
                frame = capture(session, f"move-{i}")
                assert (
                    shots[-1]["cache"] == "partial"
                    and shots[-1]["scanned"] == shots[-1]["rebuilt"] == 1
                )
                ray = session.request(probe)["results"][0]
                assert ray["status"] == "ok" and ray["hits"][0]["id"] == name
                errors.append(abs(ray["hits"][0]["mesh_point_mm"][2] - z - 0.45))
                movement.append(float(np.max(np.abs(frame - initial))))
            assert max(errors) < 1e-10 and min(movement) > 0
            assert len({entry["geometry"] for entry in shots}) == moves + 1
            session.request(
                dict(op="patch", patch={name: dict(translate=[xy, xy, orig])})
            )
            final = capture(session, "recheck")
            assert shots[-1]["geometry"] == shots[0]["geometry"]
            np.testing.assert_allclose(initial, final, atol=1e-5, rtol=1e-5)
    finally:
        if device == "cuda":
            stop.set()
            meter.join()
    values = [t["seconds"] for t in shots if t["tag"].startswith("move-")]
    report = dict(
        parts=n,
        triangles=12 * n,
        device=device,
        moves=moves,
        groups=shots[0]["groups"],
        cold_seconds=shots[0]["seconds"],
        changed_camera_seconds=shots[1]["seconds"],
        changed_light_seconds=shots[2]["seconds"],
        move_p50_p95=np.percentile(values, [50, 95]).tolist(),
        max_depth_error_mm=max(errors),
        min_motion_delta=min(movement),
        restored_max_linear_error=float(np.max(np.abs(final - initial))),
        peak_card_mib=max((s["total_mib"] for s in snapshots), default=None),
        peak_temperature=max((s["temperature"] for s in snapshots), default=None),
    )
    (root / "frames.json").write_text(json.dumps(shots, indent=2))
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reuse", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--moves", type=int, default=16)
    p.add_argument("--vram", type=int, default=5200)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
