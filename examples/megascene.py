"""One million physical box instances. Analytic per-pixel and per-pose checks."""

import argparse
import gc
import json
import os
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np

from os_render import Session, frame_objects, store

from .stress import memory, repeated
from .ultra import sample


def run(root, side=1000, frames=64, device="cuda", reuse=None):
    if not 260 <= side <= 1000:
        raise ValueError("side requires 260..1000")
    root.mkdir(parents=True, exist_ok=False)
    stats = []
    stop = Event()
    thread = Thread(target=sample, args=(stop, stats, root), daemon=True)
    thread.start()
    n = side * side
    t = time.perf_counter()
    start = t
    data = dict(parts=n, triangles=n * 12, pixels=4 * n, device=device, timing={})

    def tick(name):
        nonlocal t
        now = time.perf_counter()
        data["timing"][name] = round(now - t, 6)
        t = now
        data["memory"] = memory()
        (root / "progress.json").write_text(json.dumps(data, indent=2))
        print(
            name,
            data["timing"][name],
            data["memory"]["rss"] if "rss" in data["memory"] else "",
            flush=True,
        )
        if (root / "cancel").exists():
            raise InterruptedError("cancelled")

    try:
        if reuse is not None:
            source = json.loads((reuse / "handle.json").read_text())
            assert source["parts"] == n
            handle = source["scene"]
            assert store.verify(handle)["objects"] == n
        else:
            scene = repeated(n)
            for i, obj in enumerate(scene["objects"]):
                obj["class_id"] = i % 23 + 1
            handle = store.publish(scene, root / "store")["scene"]
            del scene
        (root / "handle.json").write_text(json.dumps(dict(parts=n, scene=handle)))
        tick("publish_or_reopen")
        data["prepared"] = Session().request(
            dict(op="prepare", scene=handle, spatial=True, memory_mb=12288, timeout=300)
        )
        gc.collect()
        tick("prepare")
        s = Session()
        data["load"] = s.request(dict(op="load", scene=handle))
        assert data["load"]["prepared"] == "mmap"
        tick("load")
        view = dict(
            eye=[side - 1, side - 1, side * 4.0],
            target=[side - 1, side - 1, 0],
            up=[0, 1, 0],
            span=2 * side,
        )
        q = dict(
            device=device,
            object_table="auto",
            memory_mb=12288,
            vram_mb=5600,
            timeout=240,
            max_pixels=4000000,
        )
        ds = s.request(
            dict(
                q,
                op="dataset",
                size=[2 * side, 2 * side],
                outputs=["object", "depth"],
                storage="npy",
                out=str(root / "ds"),
                views=[view],
            )
        )
        data["reply_bytes"] = len(json.dumps(ds))
        assert ds["mask_format"] == "npy32" and ds["instance_count"] == n
        d = root / "ds" / "0"
        meta = json.loads((d / "frame.json").read_text())
        data["backend"] = meta["backend"]
        data["metadata_bytes"] = (d / "frame.json").stat().st_size
        data["index_bytes"] = (d / "objects.bin").stat().st_size
        assert meta["object_table"] == "indexed"
        objects = frame_objects(d, meta)
        assert len(objects) == n and all(
            m["id"] == f"part-{i}" for i, m in enumerate(objects)
        )
        assert meta["backend"] == ("cuda-primary" if device == "cuda" else "cpu")
        del meta
        tick("dataset")
        labels = np.load(d / "instances.npy", mmap_mode="r")
        ids = np.load(d / "object.npy", mmap_mode="r")
        depth = np.load(d / "depth.npy", mmap_mode="r")
        boxes = np.load(d / "boxes.npy", mmap_mode="r")
        matrices = np.load(root / "ds" / "poses.npy", mmap_mode="r")
        classes = np.load(root / "ds" / "classes.npy", mmap_mode="r")
        truth = (
            (np.arange(n).reshape(side, side)[::-1, :])
            .repeat(2, axis=0)
            .repeat(2, axis=1)
        )
        data["mismatches"] = int(np.count_nonzero(ids != truth))
        assert labels.dtype == np.uint32 and np.array_equal(labels, truth + 1)
        assert np.array_equal(ids, truth)
        err = np.abs(depth - (side * 4.0 - (0.45 + 0.1 * (truth % 7))))
        data["max_depth_error_mm"] = float(err.max())
        assert data["max_depth_error_mm"] < 0.002
        idx = np.arange(n)
        x = (idx % side) * 2
        y = (side - 1 - idx // side) * 2
        np.testing.assert_array_equal(
            boxes, np.column_stack([idx + 1, x, y, x + 2, y + 2])
        )
        np.testing.assert_array_equal(classes[1:], idx % 23 + 1)
        np.testing.assert_array_equal(
            matrices[1:, :3, 3],
            np.column_stack([x, 2 * (idx // side), 0.1 * (idx % 7)]),
        )
        data.update(
            poses_verified=n,
            boxes_verified=n,
            classes_verified=n,
            mask_max=int(labels.max()),
        )
        tick("verify")
        keys = [
            (side // 2 + a) * side + side // 2 + b
            for a, b in [(-3, 4), (-1, -2), (3, 1), (2, -4)]
        ]
        targets = [f"part-{k}" for k in keys]
        req = dict(q, op="scan", targets=targets, size=[512, 512], context_bytes=10000)
        samples = []
        checks = 0
        for i in range(frames):
            camera = dict(
                view,
                span=28,
                eye=[
                    side - 1 + 50 * np.cos(i * 0.1),
                    side - 1 + 40 * np.sin(i * 0.1),
                    side * 4.0,
                ],
            )
            a = time.perf_counter()
            r = s.request(dict(req, camera=camera))
            samples.append((time.perf_counter() - a) * 1000)
            for row in r["results"]:
                assert (
                    row["pick"]["status"] == "ok" and row["pick"]["id"] == row["id"]
                ), row
                checks += 1
            assert r["readback_bytes"] == (96 if device == "cuda" else 0)
            if not i:
                data["spatial"] = r["spatial"]
        data["scan_p50_p95_ms"] = np.percentile(samples, [50, 95]).tolist()
        data["verified_picks"] = checks
        tick("scans")
        index = keys[-1]
        x = 2 * (index % side) + 0.15
        y = 2 * (index // side) - 0.12
        step = {targets[-1]: dict(translate=[x, y, 0.5])}
        r = s.request(dict(req, camera=dict(view, span=28), patch=step))
        assert r["spatial"]["cache"] == "refit"
        hit = r["results"][-1]["pick"]
        assert (
            hit["status"] == "ok"
            and hit["id"] == targets[-1]
            and abs(hit["mesh_point_mm"][2] - 0.95) < 1e-10
        )
        data["motion"] = dict(spatial=r["spatial"], point=hit["mesh_point_mm"])
        tick("verified_motion")
        if device == "cuda":
            # Re-poll actual free VRAM after a topology-preserving update.
            # A resident scene must not be budgeted as a fresh upload.
            data["resident"] = []
            for i in range(4):
                if i % 2:
                    s.request(
                        dict(
                            op="patch",
                            patch={targets[-1]: dict(translate=[x + 0.01 * i, y, 0.5])},
                        )
                    )
                devices = s.request(dict(op="devices"))
                result = s.device_frame(
                    dict(
                        q,
                        size=[512, 512],
                        camera=dict(view, span=28),
                        include_ids=False,
                        outputs=["object", "weights"],
                    )
                )
                assert result["ids"] is None and result["objects"] == n
                update = result["gpu_update"]
                assert update["strategy"] == ("vertex_patch" if i % 2 else "reuse")
                data["resident"].append(
                    dict(
                        devices=devices["gpus"],
                        update=update,
                        incremental_mb=result["vram_increment_mb"],
                    )
                )
                del result
            tick("resident")
        rng = np.random.default_rng(74)
        selected = rng.choice(n, 4096, replace=False)
        pixels = np.column_stack(
            [2 * (selected % side), 2 * (side - 1 - selected // side) + 1]
        ).tolist()
        s.request(dict(op="load", scene=handle))
        tick("reload")
        batch_reports = []
        for i in range(2):
            report = s.request(
                dict(
                    op="pick",
                    out=str(d),
                    report_dir=str(root / "evidence"),
                    pixels=pixels,
                    memory_mb=12288,
                    context_bytes=768,
                )
            )
            assert report["counts"] == dict(ok=len(pixels))
            batch_reports.append(report)
            tick("picks_cold" if i == 0 else "picks_warm")
        data["batch_picks"] = batch_reports
        answers = json.loads(Path(report["manifest"]).read_bytes())["results"]
        for k, r in zip(selected, answers, strict=True):
            assert (
                r["id"] == f"part-{k}"
                and abs(r["mesh_point_mm"][2] - (0.45 + 0.1 * (k % 7))) < 1e-9
            )
            assert abs(sum(r["weights"]) - 1) < 1e-9
        tick("pick_verification")
    finally:
        stop.set()
        thread.join()
    data["total_s"] = time.perf_counter() - start
    if stats:
        data["peak"] = {
            k: max(row[k] for row in stats)
            for k in ("total_mib", "busy", "temperature", "watts")
        }
    (root / "report.json").write_text(json.dumps(data, indent=2))
    print(data["scan_p50_p95_ms"], checks, data.get("peak"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--side", type=int, default=1000)
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
