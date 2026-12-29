"""Bound public render replies without truncating the renderer's internal records."""

import json
from collections import Counter
from pathlib import Path

from .store import atomic_file

_BATCH = ".os-render-batch"


def commit_batch(root, kind, count):
    receipt = json.dumps(
        dict(format="os-render/batch/1", kind=kind, count=count)
    ).encode("ascii")
    atomic_file(root / _BATCH, lambda f: f.write(receipt))


def check_frame(folder, *, snapshot=False):
    """Refuse stale numbered directories, even after a shorter successful retry."""
    folder = folder.resolve()
    if (folder / ".incomplete").exists() or (folder / ".incomplete-render").exists():
        raise ValueError("incomplete frame")
    if (folder / _BATCH).is_file() and json.loads((folder / _BATCH).read_bytes())[
        "kind"
    ] != "single":
        raise ValueError("expected a numbered frame of the batch")
    if not folder.name.isdecimal():
        return
    parent = folder.parent
    if any(
        (parent / (".incomplete-" + op)).exists()
        for op in ("render", "dataset", "observe")
    ):
        raise ValueError("incomplete frame batch")
    receipt = parent / _BATCH
    if receipt.is_file():
        data = json.loads(receipt.read_bytes())
        if (
            data["format"] != "os-render/batch/1"
            or int(folder.name) >= data["count"]
            or str(int(folder.name)) != folder.name
            or snapshot
            and data["kind"] != "timeline"
        ):
            raise ValueError("stale frame outside the current batch")


def check_budget(value):
    if type(value) is not int or not 128 <= value <= 10_000_000:
        raise ValueError("render context budget context_bytes must be 128..10000000")


def _size(result):
    return len(json.dumps(result, allow_nan=False))


def bounded(render, q):
    limit = q.get("context_bytes")
    if "context_bytes" in q:
        check_budget(limit)
    root = Path(q["out"])
    path = root / "render.json"
    marker = root / ".incomplete-render"
    kind = "timeline" if "timeline" in q else "views" if "views" in q else "single"
    if (
        limit is None
        and kind == "single"
        and (
            "_publication" in q
            or not any(file.exists() for file in (marker, path, root / _BATCH))
        )
    ):
        return render(q)
    reply = dict(truncated=True, manifest=str(path))
    if limit is not None and _size(reply) > limit:
        raise ValueError("context budget too small for manifest path")
    # The marker distinguishes a failed or interrupted direct run from an older
    # manifest in the same caller-owned directory.
    root.mkdir(parents=True, exist_ok=True)
    marker.touch()
    if path.is_file():
        atomic_file(path, lambda f: f.write(b'{"status":"incomplete"}'))
    result = render(q)
    data = json.dumps(result, allow_nan=False).encode("ascii")
    if kind != "single" or (root / _BATCH).exists():
        commit_batch(root, kind, len(result.get("frames", ())))
    atomic_file(path, lambda f: f.write(data))
    marker.unlink()
    if limit is None or len(data) <= limit:
        return result
    frames = result.get("frames", [result])
    summary = dict(
        count=len(frames),
        backends=dict(Counter(frame["backend"] for frame in frames)),
        fallback_count=sum(bool(frame.get("fallback")) for frame in frames),
        checkpoints=dict(
            Counter(
                frame["frame_checkpoint"]
                for frame in frames
                if "frame_checkpoint" in frame
            )
        ),
        size=frames[0]["size"]
        if frames and all(f["size"] == frames[0]["size"] for f in frames)
        else None,
        bytes=len(data),
    )
    if len(frames) == 1:
        for name in ("out", "camera", "revision", "objects", "seconds"):
            summary[name] = frames[0][name]
    for key, value in summary.items():
        candidate = {**reply, key: value}
        if value is not None and _size(candidate) <= limit:
            reply = candidate
    return reply
