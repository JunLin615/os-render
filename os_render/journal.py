"""Per-frame retry journal for an immutable durable request on one volume."""

import json
import os
import time
from pathlib import Path

from ._publication import HEX, _hashes, _no_links, digest, directory, encode
from .store import atomic_file


def _write(path, data):
    encoded = encode(data).encode("ascii")
    atomic_file(path, lambda stream: stream.write(encoded))


def _restore(path, key, dest, dataset, final):
    # No path from a receipt is used unvalidated. Old attempts are private to
    # this broker. A failed or interrupted move can only lose reuse, never
    # publish a mixture of old and new files.
    _no_links(path)
    record = json.loads(path.read_text(encoding="ascii"))
    data = record["receipt"]
    if (
        digest(encode(data)) != record["sha256"]
        or data["key"] != key
        or not HEX.fullmatch(data["token"])
        or data["token"] == dest.parent.name
        or "frame.json" not in data["files"]
    ):
        raise ValueError("invalid frame receipt")
    stage = dest.parent.parent / data["token"]
    _no_links(stage)
    src = stage / dest.name
    actual = _hashes(src)
    if dataset:
        # Derived masks may have been added after the renderer returned.
        # The dataset writer always regenerates these from the verified IDs.
        for name in ("classes.png", "instances.png", "instances.npy", "boxes.npy"):
            actual.pop(name, None)
    if actual != data["files"]:
        raise ValueError("invalid frame artifacts")
    meta = json.loads((src / "frame.json").read_text(encoding="ascii"))
    result = data["result"]
    if result["out"] != str(src) or meta["settings"]["out"] != str(final / dest.name):
        raise ValueError("unexpected frame path")
    result["out"] = str(dest)
    src.rename(dest)
    return result, actual


def render(session, meshes, request):
    q = dict(request)
    total = q.pop("_frame_total")
    out = Path(q["out"])
    token = out.parent.name
    job = Path(q["_checkpoint_dir"])
    if (
        not HEX.fullmatch(job.name)
        or not HEX.fullmatch(token)
        or not out.name.isdecimal()
        or not 0 <= int(out.name) < total
        or job.parent.name != "checkpoints"
        or out.parent.parent != job.parent.parent / "staging"
        or os.path.lexists(out)
    ):
        raise ValueError("invalid private frame destination")
    root = directory(job / "frames")
    path = root / (out.name + ".json")
    # The job binds the build and complete request. Include actual per-frame
    # camera / augmentation and the replayed geometry as a second check.
    fields = {
        k: v
        for k, v in q.items()
        if (not k.startswith("_") or k in ("_timeline_digest", "_label_ref"))
        and k not in ("scene", "views", "out", "timeout", "timeline")
    }
    key = digest(
        encode(
            [job.name, out.name, session._identity(meshes), session.revision, fields]
        )
    )
    status = "rendered"
    result = None
    if path.exists():
        try:
            result, files = _restore(
                path, key, out, q.get("op") == "dataset", Path(q["_publication"][1])
            )
            status = "restored"
        except (ValueError, KeyError, OSError, TypeError, AttributeError):
            if os.path.lexists(out):
                raise
            status = "rebuilt"
    if result is None:
        result = session.frame(meshes, q)
        files = _hashes(out)
    result["frame_checkpoint"] = status
    if "_frame_proofs" in q:
        q["_frame_proofs"].update(
            {out.name + "/" + name: sha for name, sha in files.items()}
        )
    receipt = dict(key=key, token=token, result=result, files=files)
    _write(path, dict(receipt=receipt, sha256=digest(encode(receipt))))
    try:
        _write(
            root / "progress.json",
            dict(
                unit="frame",
                completed=int(out.name) + 1,
                total=total,
                last=status,
                updated=time.time(),
            ),
        )
    except PermissionError:
        # Progress is an advisory hint. Windows may deny replacement while
        # another process reads it. The frame receipt above is authoritative.
        pass
    return result
