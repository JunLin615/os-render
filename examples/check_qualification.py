"""Reconcile one staged orbit's CUDA pilot, production, replay and whole-frame audit."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


def run(orbit, root, *, max_total_samples, max_delta, min_saving):
    """The check is a client of the JSON protocol. It uses no engine internals."""
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve().with_name("studio_profile.py")
    request = json.loads((orbit / "request.json").read_bytes())
    request.pop("out")
    request.pop("max_batch_samples")
    request["scene"] = str((orbit / request["scene"]).resolve(strict=True))
    n = len(request["views"])
    if n < 3:
        raise ValueError("at least three cameras required")
    indices = [0, round((n - 1) * 0.33), round(n * 0.6)]
    data = dict(
        root=str(root / "qualification"),
        request=request,
        views=indices,
        caps=[2400000, 6000000, 12000000],
        repeats=2,
        min_saving=min_saving,
        max_mae=1.25,
        max_delta=max_delta,
        max_total_samples=max_total_samples,
    )

    def invoke(name, **message):
        args = [sys.executable, "-I", "-B", str(script)]
        if message["op"] == "plan":
            args.insert(3, "-S")
        p = subprocess.run(
            args,
            input=json.dumps(message).encode(),
            cwd=root,
            capture_output=True,
            timeout=2100,
        )
        (root / f"{name}.json").write_bytes(p.stdout)
        if p.returncode:
            raise RuntimeError((p.stdout + p.stderr)[-1200:])
        reply = json.loads(p.stdout)
        assert reply["status"] == "ok"
        return reply["result"]

    estimate = invoke("plan", op="plan", **data)
    assert not Path(data["root"]).exists()
    assert estimate["qualification"]["action"] == "qualify"
    assert (
        estimate["production_samples"]
        == math.prod(request["size"]) * n * request["spp"]
    )
    assert estimate["primary_samples"] == math.prod(request["size"]) * 3 * 8 * (
        request["spp"] + 1
    )
    assert (
        estimate["qualify_samples_upper_bound"]
        == 2 * estimate["production_samples"] + estimate["primary_samples"]
    )
    print("plan", estimate["qualification"], flush=True)
    first = invoke("first", op="qualify", **data)
    assert first["frames"] == n and first["pilot"]["accepted"] == 8
    assert first["budget"]["nominal_samples"] <= max_total_samples
    assert first["pilot"]["changed"] == first["compared"]
    print(first["selected"], first["budget"], first["seconds"], flush=True)
    # A new process has to recover the same products without using another GPU lane.
    again = invoke("again", op="qualify", **data)
    for key in ("job", "profile", "selected", "out", "budget", "frames", "compared"):
        assert again[key] == first[key]
    assert again["pilot"]["accepted"] == 0 and again["pilot"]["duplicates"] == 8
    assert not again["pilot"]["broker_runs"]
    assert all(
        s["duplicate"] and not s["broker_runs"] for s in again["stages"].values()
    )
    assert all(
        not s["duplicate"] and s["attempt"] == 1 for s in first["stages"].values()
    )
    stats = {
        k: first[k]
        for k in (
            "frames",
            "selected",
            "job",
            "stages",
            "compared",
            "seconds",
            "budget",
            "audit_seconds",
        )
    }
    stats["pilot"] = {
        k: v for k, v in first["pilot"].items() if k not in ("queue", "profile")
    }
    stats["repeat_seconds"] = again["seconds"]
    stats["replayed_without_workers"] = True
    paths = {}
    for name, row in first["stages"].items():
        path = Path(first["pilot"]["queue"]) / "results" / row["job"]
        paths[name] = path
        rows = json.loads((path / "render.json").read_bytes())["frames"]
        assert len(rows) == n
        for frame, camera in zip(rows, request["views"], strict=True):
            assert (
                frame["size"] == request["size"] and frame["backend"] == "cuda-studio"
            )
            np.testing.assert_allclose(
                frame["camera"]["eye"], camera["eye"], atol=1.0e-10, rtol=0
            )
            assert frame["studio_plan"]["spp"] == request["spp"]
        row.update(
            passes=sorted({r["passes"] for r in rows}),
            compiled_reuse=sum(bool(r["compiled_reused"]) for r in rows),
            p50_p95_seconds=np.percentile(
                [r["seconds"] for r in rows], [50, 95]
            ).tolist(),
        )
    assert paths[first["selected"]] == Path(first["out"])
    if first["compared"]:
        before = time.monotonic()
        changed = 0
        rejected = []
        errors = []
        maximum = 0
        for i in range(n):

            def pixels(label):
                with Image.open(paths[label] / str(i) / "rgb.png") as img:
                    assert img.mode == "RGB" and list(img.size) == request["size"]
                    return np.asarray(img, dtype=np.int16)

            delta = np.abs(pixels("reference") - pixels("candidate"))
            changed += int(np.count_nonzero(np.any(delta != 0, axis=-1)))
            errors.append(float(delta.mean()))
            peak = int(delta.max())
            maximum = max(peak, maximum)
            if errors[-1] > data["max_mae"] or peak > max_delta:
                rejected.append(i)
        assert first["changed_pixels"] == changed and first["max_delta"] == maximum
        assert (
            first["rejected_frames"] == len(rejected)
            and first["first_rejections"] == rejected[:16]
        )
        assert (
            first["worst_mae"] == max(errors)
            and abs(first["average_mae"] - np.mean(errors)) < 1e-12
        )
        assert first["selected"] == ("reference" if rejected else "candidate")
        stats["independent_audit"] = dict(
            changed_pixels=changed,
            max_delta=maximum,
            max_mae=max(errors),
            average_mae=float(np.mean(errors)),
            rejected=rejected,
            seconds=time.monotonic() - before,
        )
    (root / "report.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("orbit", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--max-total-samples", type=int, required=True)
    p.add_argument("--max-delta", type=int, default=128)
    p.add_argument("--min-saving", type=float, default=0.05)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
