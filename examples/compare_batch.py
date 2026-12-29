"""Compare the actual products of two independent examples.parallel or examples.branches runs."""

import argparse
import hashlib
import io
import json
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path


def canonical(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def inventory(root, grouped):
    folder = root / ("queue" if (root / "queue").is_dir() else "spool")
    db = sqlite3.connect(
        (folder / "queue.db").resolve().as_uri() + "?mode=ro", uri=True
    )
    items = {}
    try:
        for job, status, raw, info in db.execute(
            "SELECT j.job,j.status,i.request,j.result FROM jobs j JOIN inputs i USING(signature)"
        ):
            if status != "done":
                raise ValueError(f"unfinished job {job}")
            request = json.loads(raw)
            request["scene"].pop("store")
            if len(job) != 64 or any(c not in "0123456789abcdef" for c in job):
                raise ValueError("invalid job")
            path = folder / "results" / job
            steps = request.pop("timeline", None)
            if steps and not grouped:
                raise ValueError("use --grouped to compare timeline products")
            if steps:
                metadata = json.loads((path / "render.json").read_bytes())["frames"]
            else:
                steps = [{}]
                metadata = [json.loads(info)]
            for i, (step, frame) in enumerate(zip(steps, metadata, strict=True)):
                q = dict(request, **step)
                seed = q["seed"]
                if seed in items:
                    raise ValueError("test requires unique seeds")
                if grouped:
                    # Timelines may contain explicit resets instead of omitted
                    # poses. Compare every output channel, not patch syntax.
                    for field in (
                        "context_bytes",
                        "object_table",
                        "snapshot_storage",
                        "resume_frames",
                        "patch",
                    ):
                        q.pop(field, None)
                items[seed] = (
                    canonical(q),
                    frame["backend"],
                    path / str(i) if step else path,
                )
    finally:
        db.close()
    return items


def payload(folder, backend):
    if backend == "cpu-float64":
        answers = json.loads((folder / "query.json").read_bytes())["results"]
        yield "rays", canonical(answers)
        return
    if folder.name.isdecimal() and (folder.parent / "objects.index").is_file():
        index = json.loads((folder / "frame.json").read_bytes())["object_index"]
        raw = (folder.parent / "objects.index").read_bytes()
        if (
            index["format"] != "os-render/batch-index/1"
            or hashlib.sha256(raw).hexdigest() != index["sha256"]
        ):
            raise ValueError("wrong shared table")
        data = (folder.parent / "objects.bin").read_bytes()
        if hashlib.sha256(data).hexdigest() != json.loads(raw)["sha256"]:
            raise ValueError("damaged shared labels")
        yield "labels", data
    elif (folder / "objects.bin").is_file():
        yield "labels", (folder / "objects.bin").read_bytes()
    if (folder / "rgb.png").is_file():
        yield "rgb.png", (folder / "rgb.png").read_bytes()
    else:
        with zipfile.ZipFile(folder / "data.npz") as arrays:
            names = sorted(arrays.namelist())
            if names != ["depth.npy", "object.npy"]:
                raise ValueError(f"unexpected channels {names}")
            for name in names:
                yield name, arrays.read(name)


def run(left, right, output, studio_atol=0, grouped=False):
    ref = inventory(left, grouped)
    trial = inventory(right, grouped)
    if not ref or ref.keys() != trial.keys():
        raise ValueError("different job sets")
    mismatches = Counter()
    differences = Counter()
    changed_pixels = 0
    changed_channels = 0
    max_delta = 0
    counts = Counter()
    backends = Counter()
    failures = []
    total = 0
    digest = hashlib.sha256()
    for seed in sorted(ref):
        request, backend, before = ref[seed]
        copy, actual, after = trial[seed]
        if request != copy or backend != actual:
            raise ValueError(f"input or backend changed at seed {seed}")
        digest.update(hashlib.sha256(request).digest())
        backends[backend] += 1
        for (key, a), (kind, b) in zip(
            payload(before, backend), payload(after, backend), strict=True
        ):
            if key != kind:
                raise ValueError("different channel order")
            if a != b:
                allowed = False
                differences[key] += 1
                if key == "rgb.png" and backend == "cuda-studio" and studio_atol:
                    import numpy as np
                    from PIL import Image

                    with (
                        Image.open(io.BytesIO(a)) as im,
                        Image.open(io.BytesIO(b)) as trial_im,
                    ):
                        if (
                            im.size != trial_im.size
                            or im.mode != "RGB"
                            or trial_im.mode != "RGB"
                        ):
                            raise ValueError("unexpected Studio image format")
                        delta = np.abs(
                            np.asarray(im, dtype=np.int16)
                            - np.asarray(trial_im, dtype=np.int16)
                        )
                    changed_pixels += int(np.count_nonzero(np.any(delta, axis=2)))
                    changed_channels += int(np.count_nonzero(delta))
                    frame_delta = int(np.max(delta))
                    max_delta = max(max_delta, frame_delta)
                    allowed = frame_delta <= studio_atol
                if not allowed:
                    mismatches[key] += 1
                if len(failures) < 20:
                    failures.append([seed, backend, key])
            counts[key] += 1
            total += len(a)
            digest.update(hashlib.sha256(a).digest())
    report = dict(
        jobs=len(ref),
        grouped=grouped,
        backends=backends,
        counts=counts,
        reference_bytes=total,
        mismatches=mismatches,
        byte_differences=differences,
        studio_delta=dict(
            atol=studio_atol,
            changed_pixels=changed_pixels,
            changed_channels=changed_channels,
            max_delta=max_delta,
        )
        if studio_atol
        else None,
        examples=failures,
        reference_sha256=digest.hexdigest(),
    )
    print(json.dumps(report))
    output.write_text(json.dumps(report, indent=2))
    if mismatches:
        raise ValueError(f"different products {mismatches}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--studio-atol",
        type=int,
        choices=[0, 1],
        default=0,
        help="optional CUDA Studio display tolerance, requires Pillow and NumPy",
    )
    parser.add_argument(
        "--grouped",
        action="store_true",
        help="allow different patch syntax and group layout, compare all products by seed",
    )
    for arg in ["left", "right", "output"]:
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
