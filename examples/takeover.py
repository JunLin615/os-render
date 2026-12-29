"""Run multiple OS processes on one durable timeline and interrupt its owner."""

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from os_render import Session, store
from os_render.durable import Queue
from os_render.scene import load

from .fault_recovery import _watch


def client(root, job, label, memory_mb=1600):
    queue = Queue(root / "spool")
    (root / (label + ".ready")).touch()
    start = time.monotonic()
    summary = queue.drive([job], workers=1, memory_mb=memory_mb, timeout=300)
    assert summary["counts"] == {"done": 1}, summary
    summary.update(label=label, seconds=time.monotonic() - start)
    (root / (label + ".json")).write_text(json.dumps(summary))


def run(root, device="cuda", frames=48, followers=6, snapshots="full"):
    if not 8 <= frames <= 512 or not 1 <= followers <= 32:
        raise ValueError("use 8..512 frames and 1..32 followers")
    root.mkdir(exist_ok=False, parents=True)
    assembly = [
        dict(id="base", box=[14, 8, 0.4], translate=[0, 0, -0.2]),
        dict(
            id="slider",
            box=[1, 1, 1],
            translate=[0, 0, 0.5],
            material=dict(color=[0.24, 0.06, 0.02]),
        ),
    ]
    for i in range(512):
        assembly.append(
            dict(
                id=f"land-{i}",
                box=[0.07, 0.10, 0.2],
                translate=[(i % 64 - 31.5) * 0.18, 2.0 + (i // 64) * 0.2, 0.1],
            )
        )
    scene = store.publish(dict(objects=assembly), root / "store")["scene"]
    Session().request(dict(op="prepare", scene=scene))
    camera = dict(eye=[0, 0, 12], target=[0, 0, 0], up=[0, 1, 0], span=10)
    shifts = [(i % 33 - 16) * 0.25 for i in range(frames)]
    timeline = [
        dict(patch={"slider": dict(translate=[x, 0, 0.5])}) if i % 3 != 2 else {}
        for i, x in enumerate(shifts)
    ]
    request = dict(
        scene=scene,
        device=device,
        outputs=["object", "depth", "rgb"],
        camera=camera,
        timeline=timeline,
        snapshot_storage=snapshots,
        size=[1024, 640],
        timeout=240,
        memory_mb=1024,
    )
    queue = Queue(root / "spool")
    job = queue.submit(request, retries=2, agent="owner")["job"]
    ctx = get_context("spawn")
    children = []

    def start(name):
        proc = ctx.Process(target=client, args=(root, job, name))
        proc.start()
        children.append(proc)
        return proc

    t0 = time.monotonic()
    try:
        owner = start("owner")
        while True:
            status = queue.status(job)
            if status.get("pid"):
                break
            if not owner.is_alive() or time.monotonic() - t0 > 45:
                raise RuntimeError(status)
            time.sleep(0.02)
        watch = _watch(status["pid"])
        for i in range(followers):
            start("follower" + str(i))
        while True:
            status = queue.status(job)
            progress = status.get("progress", {})
            if (
                progress.get("completed", 0) >= 6
                and len(list(root.glob("follower*.ready"))) == followers
            ):
                break
            if status["status"] != "running" or time.monotonic() - t0 > 90:
                raise RuntimeError("missed interruption point " + status["status"])
            time.sleep(0.01)
        crash = time.monotonic()
        owner.kill()
        owner.join(10)
        assert watch(), "orphaned worker"
        exit_ms = (time.monotonic() - crash) * 1000
        for child in children[1:]:
            child.join(max(1, 330 - (time.monotonic() - t0)))
            assert child.exitcode == 0, child.exitcode
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
            child.join()
    out = queue.wait(job, timeout=5)
    elapsed = time.monotonic() - t0
    assert out["status"] == "done" and out["attempt"] == 2
    restored = 0
    reports = out["result"]["frames"]
    assert len(reports) == frames
    proofs = []
    for i, r in enumerate(reports):
        restored += r["frame_checkpoint"] == "restored"
        if timeline[i]:
            x = shifts[i]
        d = Path(r["out"])
        assert (
            d == Path(out["out"]) / str(i)
            and Path(json.loads((d / "frame.json").read_text())["settings"]["out"]) == d
        )
        assert load(d / "scene.json")["objects"][1]["translate"] == [x, 0, 0.5]
        assert r["size"] == [1024, 640] and r["object_table"] == "indexed"
        assert r["backend"] == ("cuda-primary" if device == "cuda" else "cpu")
        with np.load(d / "data.npz") as a:
            rows, cols = np.nonzero(a["object"] == 1)
            assert len(cols) == 64 * 64
            assert cols.mean() == 511.5 + 64 * x and rows.mean() == 319.5
            depth_error = float(np.abs(a["depth"][rows, cols] - 11).max())
            assert depth_error < 1e-4
            proofs.append(
                dict(
                    index=i,
                    frame=r["frame_checkpoint"],
                    center=float(cols.mean()),
                    depth_error=depth_error,
                )
            )
    assert restored >= progress["completed"] and restored < frames
    assert (
        len(list((queue.root / "results").iterdir())) == 1
        and not queue.stats()["broker"]
    )
    readers = [json.loads(f.read_text()) for f in root.glob("follower*.json")]
    summary = dict(
        device=device,
        frames=frames,
        snapshots=snapshots,
        snapshot_bytes=sum(
            p.stat().st_size for p in Path(out["out"]).rglob("scene.json")
        )
        + sum(p.stat().st_size for p in Path(out["out"]).glob("timeline.bin")),
        followers=len(readers),
        owner_exited=owner.exitcode,
        worker_exit_ms=exit_ms,
        at_kill=progress,
        restored=restored,
        rendered=frames - restored,
        attempts=out["attempt"],
        publications=1,
        seconds=elapsed,
        max_depth_error_mm=max(d["depth_error"] for d in proofs),
        validated=len(proofs),
    )
    (root / "report.json").write_text(
        json.dumps(
            dict(
                **summary,
                readers=readers,
                frames_verified=proofs,
                history=queue.history(job),
            ),
            indent=2,
        )
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--followers", type=int, default=6)
    p.add_argument("--snapshots", choices=["full", "delta"], default="full")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
