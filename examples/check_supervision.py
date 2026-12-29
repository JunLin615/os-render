"""Exercise installed CLI clients sharing one queue and compare a separate direct render.

The driver only uses the standard library. Pass an absolute install.command JSON
array as --argv when the engine lives in a different environment.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def run(root, device, clients, frames, argv):
    if not (2 <= clients <= 32 and 2 <= frames <= 512):
        raise ValueError("expected 2..32 clients and 2..512 frames")
    if argv is not None and not (
        isinstance(argv, list) and argv and all(isinstance(x, str) and x for x in argv)
    ):
        raise ValueError("expected a nonempty install.command argument list")
    cmd = argv or [sys.executable, "-I", "-B", "-m", "os_render"]
    root = root.resolve()
    root.mkdir(parents=True)
    inputs = root / "input"
    inputs.mkdir()
    model = dict(
        objects=[
            dict(id="rail", box=[12, 4, 1]),
            dict(id="slider", box=[1, 2, 1], translate=[0, 0, 1]),
        ]
    )
    (inputs / "model.json").write_text(json.dumps(model), encoding="utf-8")
    request = dict(
        scene="model.json",
        size=[160, 120],
        outputs=["object", "depth"],
        storage="npy",
        device=device,
        out="reference",
        checkpoint_every=1,
        timeline=[
            dict(patch={"slider": dict(translate=[(i % 9) - 4, 0, 1])})
            for i in range(frames)
        ],
    )
    source = inputs / "request.json"
    source.write_text(json.dumps(request), encoding="utf-8")
    queue = root / "queue"

    def invoke(label, args):
        p = subprocess.run(
            cmd + list(map(str, args)),
            cwd=inputs if label == "direct" else root,
            capture_output=True,
            timeout=1200,
        )
        (root / (label + ".json")).write_bytes(p.stdout)
        (root / (label + ".log")).write_bytes(p.stderr)
        require(
            p.returncode == 0, f"{label} exited {p.returncode}. See its JSON and log"
        )
        return json.loads(p.stdout)

    def submit(i):
        name = f"agent-{i}"
        return invoke(
            name, ["queue", "run", queue, source, "--agent", name, "--workers", "1"]
        )

    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=clients + 1) as pool:
        direct = pool.submit(invoke, "direct", [source])
        receipts = list(pool.map(submit, range(clients)))
        direct.result()
    first = receipts[0]
    require(
        all(
            x["status"] == "done"
            and x["job"] == first["job"]
            and x["out"] == first["out"]
            and x["queue_managed"] == ["out"]
            for x in receipts
        ),
        "clients disagreed on the managed publication",
    )
    require(
        sum(not x["duplicate"] for x in receipts) == 1, "submission did not deduplicate"
    )
    repeat = submit(clients)
    require(
        repeat["job"] == first["job"]
        and repeat["status"] == "done"
        and repeat["duplicate"]
        and not repeat["broker_runs"],
        "cache hit started new work",
    )
    out = Path(first["out"])
    require(
        list((queue / "results").iterdir()) == [out], "unexpected output directories"
    )
    marker = read(out / "publication.json")
    require(marker["job"] == first["job"], "foreign publication")
    files = {
        p.relative_to(out).as_posix(): p
        for p in out.rglob("*")
        if p.is_file() and p != out / "publication.json"
    }
    require(
        set(files) == set(marker["files"])
        and all(digest(path) == marker["files"][key] for key, path in files.items()),
        "publication integrity mismatch",
    )
    backend = "cuda-primary" if device == "cuda" else "cpu"
    labels = set()
    gates = []
    for i in range(frames):
        a, b = inputs / "reference" / str(i), out / str(i)
        left, right = (read(d / "frame.json") for d in (a, b))
        require(
            left["geometry_id"] == right["geometry_id"], f"geometry mismatch in {i}"
        )
        for row in (left, right):
            require(row["backend"] == backend, f"wrong backend in {i}")
            if device == "cuda":
                gates.append(row["gpu_admission"])
        for channel in ("object.npy", "depth.npy"):
            require(
                digest(a / channel) == digest(b / channel), f"{channel} mismatch in {i}"
            )
        labels.add(digest(b / "object.npy"))
    require(len(labels) > 1, "slider motion invisible")
    result = dict(
        status="ok",
        device=device,
        clients=clients,
        frames=frames,
        job=first["job"],
        attempts=first["attempt"],
        publications=1,
        duplicates=clients - 1,
        replay_brokers=repeat["broker_runs"],
        checked_files=len(files),
        compared_arrays=frames * 2,
        distinct_label_maps=len(labels),
        seconds=round(time.monotonic() - t, 5),
    )
    if gates:
        result.update(
            admission_scopes=sorted({x["scope"] for x in gates}),
            contended=sum(x["contended"] for x in gates),
            wait_ms=round(sum(x["wait_ms"] for x in gates), 4),
        )
    (root / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="new output directory")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--argv", type=json.loads)
    run(**vars(p.parse_args()))
