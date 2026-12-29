"""Exercise one immutable scene with separate core, CUDA and portable installations.

Use CPython 3.12 and the local wheel set. No host third-party packages required.
The source is the authoritative scene from examples.megascene. No derived files
are copied from the original library.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(bundle, source, root, portable=None):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    manifest = json.loads((bundle / "bundle.json").read_bytes())
    [wheel] = [
        v for name, v in manifest["files"].items() if name.startswith("os_render-")
    ]
    old = json.loads((source / "handle.json").read_bytes())
    assert old["parts"] == 1000000
    library = root / "library"
    original = Path(old["scene"]["store"])
    for folder in ("scenes", "blobs"):
        if (original / folder).is_dir():
            shutil.copytree(original / folder, library / folder)
    scene = dict(store=str(library), scene_id=old["scene"]["scene_id"])
    result = dict(wheel=wheel, scene=scene, clients={})

    def invoke(argv, *requests):
        p = subprocess.run(
            argv,
            input="".join(json.dumps(q) + "\n" for q in requests),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
            cwd=root,
            timeout=600,
        )
        if p.returncode:
            raise RuntimeError((p.stdout[-1000:], p.stderr[-1000:]))
        responses = [json.loads(line) for line in p.stdout.splitlines()]
        assert len(responses) == max(1, len(requests))
        for reply in responses:
            if reply.get("status") == "error":
                raise RuntimeError(reply)
        return responses

    clients = ["cpu", "cuda"]
    if portable:
        clients.append("portable")
    for i, name in enumerate(clients):
        device = "cpu" if name == "cpu" else "cuda"
        if name == "portable":
            install = portable.resolve()
            (doctor,) = invoke(
                [
                    str(install / "python.exe"),
                    "-I",
                    "-B",
                    "-S",
                    str(install / "verify_runtime.py"),
                    "--device",
                    device,
                ]
            )
            assert (
                wheel
                in json.loads((install / "runtime.json").read_bytes())[
                    "wheel_sha256"
                ].values()
            )
            cmd = doctor["command"]
        else:
            cmd = [
                sys.executable,
                "-I",
                "-B",
                "-S",
                str(bundle.resolve() / "bootstrap.py"),
                "--layout",
                "unpack",
                "--device",
                device,
                "--env",
                str(root / name),
            ]
            (doctor,) = invoke(cmd)
            cmd = doctor["install"]["command"]
        assert doctor["status"] == "ready" and bool(
            doctor["packages"]["mitsuba"]
        ) == bool(i)
        if i:
            assert (
                doctor["checks"]["cuda"]["verified"]
                and doctor["checks"]["studio_cuda"]["verified"]
            )
        folder = str(root / ("frame-" + name))
        prep, frame, pick, plan = invoke(
            cmd + ["serve"],
            dict(op="prepare", scene=scene, spatial=True, memory_mb=12288, timeout=300),
            dict(
                size=[128, 128],
                camera=dict(
                    eye=[999, 999, 40], target=[999, 999, 0], up=[0, 1, 0], span=16
                ),
                device=device,
                outputs=["object", "depth"],
                storage="npy",
                object_table="auto",
                memory_mb=12288,
                vram_mb=5600,
                out=folder,
                timeout=120,
            ),
            dict(op="pick", out=folder, pixel=[74, 57], memory_mb=12288),
            dict(op="store_prune", store=str(library), min_age_seconds=0),
        )
        assert prep["created"] == (i == 0)
        assert prep["spatial"]["cache"] == ("created" if i == 0 else "mmap")
        assert (
            not plan["eligible_bytes"]
            and plan["protected_bytes"] == prep["bytes"] + prep["record_bytes"]
        )
        assert frame["backend"] == ("cuda-primary" if i else "cpu")
        assert pick.get("status") == "ok" and pick["id"] == "part-500500", pick
        request = dict(
            scene={"objects": [{"id": "t", "box": [4, 3, 1]}]},
            size=[48, 36],
            memory_mb=256,
            outputs=["object"],
            device="cpu",
        )
        (task,) = invoke(
            cmd + ["queue", "client", str(root / "queue")],
            dict(op="apply", agent=name, request=request, broker=dict(workers=1)),
        )
        assert task["status"] == "done"
        result["clients"][name] = dict(
            backend=frame["backend"],
            prepared=prep,
            checked_bytes=plan["protected_bytes"],
            pick=pick["id"],
            job=task["job"],
            duplicate=task["duplicate"],
        )
        print(
            name,
            frame["backend"],
            prep["source"],
            prep["spatial"]["cache"],
            pick["id"],
            flush=True,
        )
    data = list(result["clients"].values())
    for key in ("codec_id", "geometry_id", "cache_key"):
        assert len({item["prepared"][key] for item in data}) == 1
    assert data[0]["job"] != data[1]["job"]
    result["seconds"] = time.perf_counter() - begin
    (root / "report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "source", "root"):
        p.add_argument(arg, type=Path)
    p.add_argument("--portable", type=Path)
    run(**vars(p.parse_args()))
