"""Replayable scale tests. Run this file with either the old or new installed runtime."""

import argparse
import ctypes
import json
import os
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from os_render import Session


def memory():
    if os.name == "nt":

        class Counts(ctypes.Structure):
            _fields_ = [("size", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
                (k, ctypes.c_size_t)
                for k in (
                    "peak",
                    "rss",
                    "a",
                    "b",
                    "c",
                    "d",
                    "commit",
                    "peakcommit",
                    "private",
                )
            ]

        x = Counts()
        x.size = ctypes.sizeof(x)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(x), x.size
        ):
            raise ctypes.WinError()
        return dict(
            peak_rss=x.peak, rss=x.rss, private=x.private, peak_commit=x.peakcommit
        )
    import resource

    return {"peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def repeated(n):
    side = int(np.ceil(n**0.5))
    return dict(
        assets={"block": {"box": [1.6, 1.65, 0.9]}},
        objects=[
            dict(
                id=f"part-{i}",
                asset="block",
                translate=[2 * (i % side), 2 * (i // side), 0.1 * (i % 7)],
            )
            for i in range(n)
        ],
    )


def lattice(path, n=1024):
    path.mkdir(parents=True, exist_ok=True)
    w, h = n + 1, n // 2 + 1
    v = path / f"points-{n}.npy"
    f = path / f"triangles-{n}.npy"
    if not (v.exists() and f.exists()):
        y, x = np.indices((h, w), dtype=float)
        z = (
            0.016
            * n
            * (np.sin(x * 26 / n) * np.cos(y * 24 / n) + 0.22 * np.sin(y * 144 / n))
        )
        np.save(v, np.column_stack([x.ravel(), y.ravel(), z.ravel()]))
        i = (np.arange((h - 1) * w, dtype=np.int32).reshape(h - 1, w)[:, :-1]).ravel()
        faces = (i[:, None] + np.array([0, 1, w, 1, w + 1, w], dtype=np.int32)).reshape(
            -1, 3
        )
        np.save(f, faces)
    return dict(
        objects=[
            dict(
                id="lattice",
                mesh_npy=dict(vertices=str(v.resolve()), triangles=str(f.resolve())),
            )
        ]
    )


def bench(root, kind, n, device, frames, size):
    scene = lattice(root / "inputs", n) if kind == "mesh" else repeated(n)
    s = Session()
    start = time.perf_counter()
    s.request(dict(op="load", scene=scene))
    load = time.perf_counter() - start
    report = dict(
        version=version("os-render"),
        host=platform.platform(),
        device=device,
        case=kind,
        n=n,
        size=size,
        triangles=n * n if kind == "mesh" else 12 * n,
        load=load,
        after_load=memory(),
        frames=[],
    )
    label = f"{kind}-{n}-{device}"
    out = root / report["version"] / label

    def draw(name, **request):
        t = time.perf_counter()
        r = s.request(
            dict(
                out=str(out / name),
                device=device,
                outputs=["rgb", "object", "depth", "triangle"],
                size=size,
                max_pixels=size[0] * size[1],
                memory_mb=3072,
                **request,
            )
        )
        row = dict(
            wall=time.perf_counter() - t,
            name=name,
            reused=r["reused"],
            backend=r["backend"],
            **memory(),
        )
        report["frames"].append(row)
        print(label, row, flush=True)
        return r

    first = draw("cold", camera=dict(view="iso"))
    for i in range(frames):
        draw("warm", camera=first["camera"])
    draw("alternate", camera=dict(view="top"))
    if kind == "parts":
        draw(
            "patch",
            patch={f"part-{n // 2}": dict(material={"color": [0.95, 0.01, 0.11]})},
            camera=dict(view="top"),
        )
    report["median_warm"] = statistics.median(
        x["wall"] for x in report["frames"] if x["name"] == "warm"
    )
    report["peak_rss"] = memory()["peak_rss"]
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(
        "load / median / peak MB",
        load,
        report["median_warm"],
        report["peak_rss"] / 1e6,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["mesh", "parts"])
    p.add_argument("n", type=int)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--size", type=int, nargs=2, default=[800, 520])
    p.add_argument("--root", type=Path, default=Path("out/scale"))
    args = p.parse_args()
    bench(args.root, args.kind, args.n, args.device, args.frames, args.size)
