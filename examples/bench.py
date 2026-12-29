"""Measured end-to-end benchmarks; run with the studio extra on NVIDIA."""

import json
import statistics
import time
from pathlib import Path

import numpy as np

from os_render import Session
from os_render.jobs import Pool
from os_render.runtime import gpu_info

root = Path("out/bench")


def run():
    root.mkdir(parents=True, exist_ok=True)
    report = {"gpus": gpu_info()}
    s = Session()
    s.request(dict(op="load", scene="out/product.json"))

    def bench(name, q, n=5):
        path = root / name
        times = []
        for i in range(n):
            start = time.perf_counter()
            result = s.request(dict(out=str(path), **q))
            times.append(time.perf_counter() - start)
        report[name] = dict(
            seconds=times,
            median_hot=statistics.median(times[1:]),
            p95_hot=float(np.percentile(times[1:], 95)),
            backend=result["backend"],
            compiled_reused=result["compiled_reused"],
            reused=result["reused"],
            bytes=sum(
                (path / k).stat().st_size for k in ["frame.json", *result["files"]]
            ),
        )
        print(name, report[name], flush=True)
        (root / "bench.json").write_text(json.dumps(report, indent=2))

    standard = dict(
        mode="studio", size=[480, 300], spp=8, seed=42, preset="precision", threads=6
    )
    for device in ["cpu", "cuda"]:
        bench(device + "_rgb", dict(**standard, device=device, outputs=["rgb"]))
        bench(device + "_all", dict(**standard, device=device), 3)
    for device in ["cuda", "cpu"]:
        bench(
            device + "_hd",
            dict(
                mode="studio",
                size=[1280, 800],
                spp=32,
                passes=4,
                preset="precision",
                threads=6,
                max_pixels=1200000,
                device=device,
                outputs=["rgb"],
                seed=42,
            ),
            4 if device == "cuda" else 3,
        )
    packet = Path("out/plate.json")
    if not packet.exists():
        packet = Path(
            json.loads(Path("out/flight.json").read_text())["plate"]["packet"]
        )
    plate = json.loads(packet.read_text())
    s.request(dict(op="load", scene=plate))
    for device in ["cpu", "cuda"]:
        bench(
            device + "_preview",
            dict(device=device, size=[800, 520], outputs=["rgb"]),
            7,
        )
        bench(
            device + "_plate",
            dict(
                device=device,
                size=[800, 520],
                outputs=["rgb", "object", "depth", "normal", "triangle", "weights"],
            ),
        )
    with (
        np.load(root / "cpu_plate/data.npz") as a,
        np.load(root / "cuda_plate/data.npz") as b,
    ):
        both = (a["object"] >= 0) & (b["object"] >= 0)
        report["plate_parity"] = dict(
            object_mismatch=int((a["object"] != b["object"]).sum()),
            triangle_mismatch=int((a["triangle"] != b["triangle"]).sum()),
            max_depth_difference_mm=float(
                np.max(np.abs(a["depth"][both] - b["depth"][both]))
            ),
            pixels=int(both.sum()),
        )
    with Pool(workers=2, memory_mb=3072) as pool:
        results = []
        for i in range(2):
            start = time.perf_counter()
            ids = [
                pool.submit(
                    dict(
                        **standard,
                        device=device,
                        outputs=["rgb"],
                        out=str(root / f"worker{j}"),
                        **({"scene": "out/product.json"} if not i else {}),
                    ),
                    session=str(j),
                )
                for j, device in enumerate(["cuda", "cpu", "cpu"])
            ]
            rows = [pool.wait(job, 60) for job in ids]
            assert all(r["status"] == "done" for r in rows), rows
            assert len({r["pid"] for r in rows}) == 3
            results.append(dict(seconds=time.perf_counter() - start, rows=rows))
        report["mixed_pool"] = results
    print("parity", report["plate_parity"])
    (root / "bench.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
