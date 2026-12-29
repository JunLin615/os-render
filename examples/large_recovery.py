"""Two forced owner losses and one damaged receipt during a real GPU timeline."""

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from os_render import Session, frame_objects, store
from os_render.durable import Queue

from .fault_recovery import _watch
from .stress import repeated
from .takeover import client


def run(root, side=1000, frames=256, followers=8, reuse=None):
    if not 32 <= frames <= 512 or not 1 <= followers <= 24 or not 70 <= side <= 1000:
        raise ValueError("requires 32..512 frames, 1..24 followers and side 70..1000")
    root.mkdir(parents=True, exist_ok=False)
    budget = 12288
    if reuse:
        prior = json.loads((reuse / "handle.json").read_text())
        assert prior["parts"] == side * side
        h = prior["scene"]
    else:
        h = store.publish(repeated(side * side), root / "library")["scene"]
    (root / "handle.json").write_text(json.dumps(dict(parts=side * side, scene=h)))
    with Session() as s:
        s.request(
            dict(op="prepare", scene=h, spatial=True, memory_mb=budget, timeout=300)
        )
    index = side // 2 * (side + 1)
    name = f"part-{index}"
    center = 2 * (side // 2)
    zs = [0.02 + (i * 11 % 55) * 0.01 + i * 0.0001 for i in range(frames)]
    q = dict(
        scene=h,
        device="cuda",
        size=[512, 320],
        outputs=["rgb", "depth", "object"],
        memory_mb=budget,
        vram_mb=5600,
        timeout=240,
        context_bytes=1024,
        object_table="shared",
        snapshot_storage="delta",
        camera=dict(
            eye=[center, center, 40], target=[center, center, 0], up=[0, 1, 0], span=20
        ),
        timeline=[dict(patch={name: dict(translate=[center, center, z])}) for z in zs],
    )
    queue = Queue(root / "spool")
    job = queue.submit(q, agent="fixture", retries=3)["job"]
    ctx = get_context("spawn")
    children = []
    events = []
    started = time.perf_counter()

    def spawn(label):
        p = ctx.Process(target=client, args=(root, job, label, budget))
        p.start()
        children.append(p)
        return p

    folder = queue.root / "checkpoints" / job / "frames"
    try:
        for attempt in (1, 2):
            leader = spawn(f"owner{attempt}")
            watching = None
            while True:
                status = queue.status(job)
                if not leader.is_alive() or time.perf_counter() - started > 240:
                    raise RuntimeError(str(status)[:500])
                if status["attempt"] == attempt and status.get("pid"):
                    if watching is None:
                        watching = _watch(status["pid"])
                        if attempt == 2:
                            for i in range(followers):
                                spawn(f"follower{i}")
                    progress = status.get("progress", {}).get("completed", 0)
                    if progress >= frames * (1 if attempt == 1 else 3) // 8 and (
                        attempt == 1
                        or len(list(root.glob("follower*.ready"))) == followers
                    ):
                        break
                time.sleep(0.01)
            if attempt == 2:
                assert (
                    json.loads((folder / "1.json").read_text())["receipt"]["result"][
                        "frame_checkpoint"
                    ]
                    == "rebuilt"
                )
                assert (
                    json.loads((folder / "0.json").read_text())["receipt"]["result"][
                        "frame_checkpoint"
                    ]
                    == "restored"
                )
            before = time.perf_counter()
            leader.kill()
            leader.join(10)
            assert watching(), "worker did not exit"
            events.append(
                dict(
                    owner=leader.pid,
                    worker=status["pid"],
                    completed=progress,
                    worker_exit_ms=(time.perf_counter() - before) * 1000,
                )
            )
            if attempt == 1:
                # No other owner exists yet. Damage a disposable journal record.
                (folder / "1.json").write_bytes(b"interrupted")
            print(events[-1], flush=True)
        for p in children[2:]:
            p.join(max(1, 340 - (time.perf_counter() - started)))
            assert p.exitcode == 0, p.exitcode
    finally:
        for p in children:
            if p.is_alive():
                p.kill()
            p.join()
    result = queue.wait(job, timeout=5)
    elapsed = time.perf_counter() - started
    assert result["status"] == "done" and result["attempt"] == 3, result["status"]
    reply = result["result"]
    length = len(json.dumps(reply))
    assert (
        length <= q["context_bytes"] and reply["truncated"] and reply["count"] == frames
    )
    batch = Path(result["out"])
    manifest = Path(reply["manifest"])
    assert manifest == batch / "render.json"
    detailed = json.loads(manifest.read_bytes())["frames"]
    assert len(detailed) == frames
    restored = 0
    errors = []
    for i, report in enumerate(detailed):
        directory = batch / str(i)
        assert Path(report["out"]) == directory and report["backend"] == "cuda-primary"
        assert (
            report["object_table"] == "shared"
            and not (directory / "objects.bin").exists()
        )
        restored += report["frame_checkpoint"] == "restored"
        with np.load(directory / "data.npz") as arrays:
            assert arrays["object"][162, 257] == index
            errors.append(abs(float(arrays["depth"][162, 257]) - (40 - zs[i] - 0.45)))
    assert max(errors) < 0.0003
    assert restored >= events[-1]["completed"] and restored < frames
    assert (
        len(list((queue.root / "results").iterdir())) == 1
        and not queue.stats()["broker"]
    )
    for i in (0, 1, restored - 1, restored, frames - 1):
        d = batch / str(i)
        assert frame_objects(d)[index]["id"] == name
        with Session() as fresh:
            pick = fresh.request(
                dict(
                    op="pick",
                    scene=d / "scene.json",
                    out=d,
                    pixel=[257, 162],
                    memory_mb=budget,
                )
            )
            assert (
                pick["id"] == name
                and abs(pick["mesh_point_mm"][2] - zs[i] - 0.45) < 1e-8
            ), pick
    stats = dict(
        frames=frames,
        parts=side * side,
        followers=followers,
        seconds=elapsed,
        attempts=result["attempt"],
        published=1,
        corrupted_rebuilt=True,
        restored=restored,
        recomputed=frames - restored,
        checked=len(errors),
        fresh_picks=5,
        max_depth_error_mm=max(errors),
        context_bytes=length,
        events=events,
        manifest_bytes=manifest.stat().st_size,
        label_bytes=(batch / "objects.bin").stat().st_size
        + (batch / "objects.index").stat().st_size,
        snapshot_bytes=(batch / "timeline.bin").stat().st_size
        + sum((batch / str(i) / "scene.json").stat().st_size for i in range(frames)),
    )
    (root / "report.json").write_text(
        json.dumps(dict(**stats, history=queue.history(job)), indent=2)
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--side", type=int, default=1000)
    p.add_argument("--frames", type=int, default=256)
    p.add_argument("--followers", type=int, default=8)
    p.add_argument("--reuse", type=Path)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
