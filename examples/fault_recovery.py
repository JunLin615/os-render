"""Kill only a broker spawned here, while a real Studio frame is accumulating."""

import argparse
import ctypes
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from os_render import Session
from os_render.durable import Queue
from os_render.limits import WorkerGuard, init_child


def allocate(conn):
    conn.send("ready")
    conn.recv()
    init_child(256)
    try:
        block = bytearray(384_000_000)
    except MemoryError:
        conn.send("rejected")
    else:
        conn.send(len(block))


def hard_limit():
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=allocate, args=(child,))
    worker.start()
    child.close()
    try:
        if not parent.poll(15) or parent.recv() != "ready":
            raise RuntimeError("worker startup failed")
        guard = WorkerGuard(worker, 256)
        try:
            parent.send(1)
            if not parent.poll(20):
                raise TimeoutError("limit probe timeout")
            result = parent.recv()
            worker.join(10)
            assert worker.exitcode == 0 and result == "rejected", result
            return dict(
                policy=guard.policy, cap_mb=256, allocation_mb=384, result=result
            )
        finally:
            guard.close()
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join()
        parent.close()


def broker(directory):
    Queue(directory).run(workers=1, drain=True, memory_mb=2048)


def _watch(pid):
    if os.name == "nt":
        from ctypes import wintypes as wt

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        kernel.OpenProcess.restype = wt.HANDLE
        kernel.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
        kernel.CloseHandle.argtypes = [wt.HANDLE]
        handle = kernel.OpenProcess(0x100000, False, pid)
        if not handle:
            raise ctypes.WinError()

        def exited():
            try:
                return kernel.WaitForSingleObject(handle, 5000) == 0
            finally:
                kernel.CloseHandle(handle)

        return exited

    def gone():
        for _ in range(500):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.01)
        return False

    return gone


def run(root, device, ordered=True):
    started = time.perf_counter()
    limits = hard_limit()
    root.mkdir(parents=True, exist_ok=False)
    queue = Queue(root / "spool")
    scene = dict(
        objects=[
            dict(
                id="housing",
                box=[5, 3, 0.5],
                translate=[0, 0, -0.4],
                material=dict(kind="metal", roughness=0.35, color=[0.31, 0.35, 0.43]),
            ),
            dict(
                id="insert",
                box=[2, 2, 0.75],
                translate=[0, 0, 0.25],
                material=dict(kind="plastic", color=[0.54, 0.08, 0.025]),
            ),
            dict(
                id="prism",
                box=[0.8, 1, 0.7],
                translate=[1.55, 0, 0.45],
                material=dict(kind="glass", color=[0.88, 0.98, 1]),
            ),
        ]
    )
    q = dict(
        mode="studio",
        device=device,
        outputs=["linear", "rgb"],
        spp=48,
        ordered_samples=ordered,
        passes=12,
        seed=52,
        max_depth=8,
        size=[1024, 672] if device == "cuda" else [192, 112],
        tile_size=[512, 336] if device == "cuda" else [96, 56],
        scene=scene,
        threads=4,
        timeout=180,
    )
    job = queue.submit(q, agent="recovery-check", retries=1)["job"]
    supervisor = get_context("spawn").Process(target=broker, args=(queue.root,))
    supervisor.start()
    try:
        path = queue.root / "checkpoints" / job
        while True:
            if not supervisor.is_alive() or time.perf_counter() - started > 90:
                raise RuntimeError(queue.status(job))
            tiles = list(path.glob("*/*.npz"))
            if len(tiles) >= 3:
                pid = queue.status(job)["pid"]
                if pid:
                    break
            time.sleep(0.005)
        gone = _watch(pid)
        crash = time.perf_counter()
        supervisor.kill()
        supervisor.join(10)
        assert supervisor.exitcode not in (None, 0)
        assert gone(), "orphaned worker"
        cleanup = time.perf_counter() - crash
        assert not (queue.root / "results" / job).exists()
    finally:
        if supervisor.is_alive():
            supervisor.kill()
        supervisor.join()
    start = time.perf_counter()
    broker(queue.root)
    result = queue.status(job, verify=True)
    assert result["status"] == "done" and result["attempt"] == 2, result
    resumed = time.perf_counter() - start
    plan = result["result"]["studio_plan"]
    assert 3 <= plan["resumed_tile_passes"] < plan["tiles"] * plan["passes"], plan
    again = queue.submit(q, agent="verification")
    assert again["duplicate"] and again["job"] == job
    events = [r["status"] for r in queue.history(job)["events"]]
    assert (
        events.count("done") == 1 and len(list((queue.root / "results").iterdir())) == 1
    )
    ref = root / "reference"
    Session().request(dict(q, out=str(ref)))
    with np.load(Path(result["out"]) / "data.npz") as a, np.load(ref / "data.npz") as b:
        max_error = float(np.max(np.abs(a["linear"] - b["linear"])))
        different = int(np.count_nonzero(a["rgb"] != b["rgb"]))
        if ordered:
            np.testing.assert_array_equal(a["rgb"], b["rgb"])
            np.testing.assert_array_equal(a["linear"], b["linear"])
        else:
            np.testing.assert_allclose(a["linear"], b["linear"], atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(a["rgb"], b["rgb"], atol=1, rtol=0)
    report = dict(
        guard=limits,
        device=device,
        job=job,
        size=q["size"],
        timing=dict(
            before_crash=crash - started,
            worker_exit=cleanup,
            restart_to_verified=resumed,
            total=time.perf_counter() - started,
        ),
        events=events,
        resumed=plan["resumed_tile_passes"],
        written=plan["written_tiles"],
        tiles=plan["tiles"],
        passes=plan["passes"],
        max_error=max_error,
        changed_channels=different,
        ordered_samples=ordered,
        duplicate=again["duplicate"],
        worker_exited=True,
    )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new_root", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument(
        "--batched",
        action="store_true",
        help="test floating-point tolerance with multiple samples per pass",
    )
    args = p.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(args.new_root, args.device, not args.batched)
