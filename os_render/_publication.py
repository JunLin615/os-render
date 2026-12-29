"""Local persistence and publication rules for the trusted durable queue."""

import hashlib
import json
import os
import re
import stat
import sys
import time
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .runtime import check_step, preflight

HEX = re.compile(r"[a-f0-9]{64}")
PUBLICATION = "publication.json"


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


@lru_cache(maxsize=1)
def build_id():
    """Keep different engine and dependency revisions out of one cache entry."""
    versions = {"python": sys.version, "platform": sys.platform}
    for name in ("numpy", "pillow", "trimesh", "manifold3d", "mitsuba", "drjit"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    for source in Path(__file__).parent.glob("*.py"):
        versions[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    return digest(encode(versions))


def _no_links(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
        raise ValueError(f"queue cannot use links or reparse points: {path}")
    if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
        raise ValueError("queue files cannot be hard links")
    if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
        raise ValueError("queue requires ordinary files")


def directory(path):
    path.mkdir(exist_ok=True)
    _no_links(path)
    return path


class LockBusy(RuntimeError):
    """Another process owns this specific OS lock."""


@contextmanager
def lock(path, wait=False):
    """Advisory, non-inheritable broker lock, released even on process death."""
    if os.path.lexists(path):
        _no_links(path)
    with path.open("a+b") as f:
        f.seek(0)
        deadline = time.monotonic() + 10
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if not wait or time.monotonic() >= deadline:
                    raise LockBusy("queue lock busy: " + path.name) from exc
                time.sleep(0.025)
        yield


def initialize(root):
    root = Path(root).absolute()
    if not root.name or str(root).startswith(("//", "\\\\")):
        raise ValueError("use a dedicated local queue directory")
    root.mkdir(parents=True, exist_ok=True)
    _no_links(root)
    root = root.resolve(strict=True)
    if not os.path.lexists(root / ".os-render-queue-v1"):
        if any(
            p.name not in (".init.lock", ".os-render-queue-v1") for p in root.iterdir()
        ):
            if not os.path.lexists(root / ".os-render-queue-v1"):
                raise ValueError("queue root must be empty on first use")
    with lock(root / ".init.lock", wait=True):
        marker = root / ".os-render-queue-v1"
        if not os.path.lexists(marker):
            if any(p.name != ".init.lock" for p in root.iterdir()):
                raise ValueError("queue root must be empty on first use")
            marker.touch(exist_ok=False)
        _no_links(marker)
        for name in ("queue.db", "queue.db-shm", "queue.db-wal", "queue.db-journal"):
            try:
                _no_links(root / name)
            except FileNotFoundError:
                pass  # WAL sidecars disappear when the last reader disconnects.
        for name in ("results", "staging", "checkpoints"):
            directory(root / name)
    return root


def _portable(value):
    if isinstance(value, dict):
        for k, child in value.items():
            if not isinstance(k, str):
                raise ValueError("JSON object keys must be strings")
            if k in (
                "mesh_npy",
                "texture",
                "cancel",
                "on_pass",
                "_checkpoint_dir",
                "checkpoint_dir",
                "_frame_total",
            ):
                raise ValueError(
                    f"{k} not allowed in immutable requests, use a scene store"
                )
            _portable(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _portable(child)


def _frame(q):
    from . import capabilities

    if q.get("mode", "solid") not in capabilities()["modes"]:
        raise ValueError("unknown render mode")
    if not preflight([], q)["fits_ram_estimate"] and q["op"] != "query":
        raise MemoryError("frame exceeds memory budget before geometry")
    if "seed" in q and (type(q["seed"]) is not int or not 0 <= q["seed"] < 2**32):
        raise ValueError("seed must be a uint32")


def validate(request):
    if (
        not isinstance(request, dict)
        or "out" in request
        or any(str(k).startswith("_") for k in request)
    ):
        raise ValueError(
            "submit a request object without out, the queue owns publication"
        )
    _portable(request)
    text = encode(request)
    if len(text) > 16_777_216:
        raise ValueError("inline request exceeds 16 MiB, use an immutable scene handle")
    q = json.loads(text)
    op = q.setdefault("op", "render")
    if op not in ("render", "observe", "dataset", "query", "scan"):
        raise ValueError("queue supports render, observe, scan, dataset and query")
    if op in ("render", "observe", "dataset"):
        # Large JSON object tables are especially expensive to verify for
        # each completed frame. The queue can publish indexed labels directly.
        q.setdefault("object_table", "auto")
    scene = q.get("scene")
    if not isinstance(scene, dict):
        raise ValueError("expected inline scene or immutable scene handle")
    if "store" in scene or "scene_id" in scene:
        if (
            set(scene) != {"store", "scene_id"}
            or not Path(scene["store"]).is_absolute()
            or not HEX.fullmatch(scene["scene_id"])
        ):
            raise ValueError("expected absolute store and lowercase SHA-256 scene_id")
        from .store import confirm, identity

        confirm(*identity(scene))
    elif scene.get("schema") == "os-mech/observation/1":
        if not scene.get("instances") or not scene.get("observation_id"):
            raise ValueError("invalid observation packet")
    else:
        if (
            scene.get("schema", "os-render/1") != "os-render/1"
            or scene.get("units", "mm") != "mm"
        ):
            raise ValueError("expected os-render/1 in mm")
        if not isinstance(scene.get("objects"), list) or not scene["objects"]:
            raise ValueError("scene requires objects")
        ids = [o.get("id") for o in scene["objects"]]
        if not all(isinstance(k, str) and k for k in ids) or len(set(ids)) != len(ids):
            raise ValueError("expected unique nonempty string ids")
        if not set(q.get("patch", {})) <= set(ids):
            raise ValueError("patch references unknown ids")
        if op == "observe" and q.get("id", q.get("target")) not in ids:
            raise ValueError("unknown observation target")
    if (
        type(q.setdefault("memory_mb", 1024)) is not int
        or not 1 <= q["memory_mb"] <= 2**31
    ):
        raise ValueError("invalid memory_mb")
    if (
        type(q.setdefault("timeout", 120)) not in (int, float)
        or not 0 < q["timeout"] <= 86400
    ):
        raise ValueError("timeout must be positive and at most one day")
    if q.get("device") == "gpu":
        q["device"] = "cuda"
    if op == "query":
        if q.get("device", "cpu") not in ("cpu", "auto"):
            raise ValueError(
                "query requires float64 CPU geometry, use device=cpu or auto"
            )
        q["device"] = "cpu"
    if op == "render" and "context_bytes" in q:
        from .replies import check_budget

        check_budget(q["context_bytes"])
    _frame(q)
    if type(q.get("resume_frames", True)) is not bool:
        raise ValueError("resume_frames must be boolean")
    for field in ("views", "timeline"):
        if field in q and (
            not isinstance(q[field], list)
            or not 1 <= len(q[field]) <= 512
            or not all(isinstance(item, dict) for item in q[field])
        ):
            raise ValueError(f"expected 1..512 {field} objects")
    if "timeline" in q:
        if op != "render" or "views" in q:
            raise ValueError("timeline requires a single render view")
        for step in q["timeline"]:
            if any(k.startswith("_") for k in step) or set(step) & {
                "scene",
                "views",
                "timeline",
                "out",
                "device",
                "op",
                "memory_mb",
                "timeout",
            }:
                raise ValueError(
                    "timeline steps must use one scene and resource envelope"
                )
            check_step(q, step)
            _frame({**q, **step})
    if op == "observe" and not (q.get("target") or q.get("id")):
        raise ValueError("observe requires a target")
    if op == "query" and (
        not isinstance(q.get("rays"), list) or not 1 <= len(q["rays"]) <= 4096
    ):
        raise ValueError("query requires 1..4096 rays")
    limits = {
        "dataset": [("count", 1, 512)],
        "observe": [("probes", 1, 128), ("max_images", 1, 16), ("probe_size", 16, 256)],
        "query": [("layers", 1, 128)],
    }
    for key, low, high in limits.get(op, []):
        if key in q and (type(q[key]) is not int or not low <= q[key] <= high):
            raise ValueError(f"{key} must be an integer in [{low},{high}]")
    if op == "dataset" and "object" not in q.get("outputs", ["object"]):
        raise ValueError("dataset requires object output")
    return q


def _files(folder):
    _no_links(folder)
    for entry in folder.iterdir():
        _no_links(entry)
        if entry.name.startswith(".incomplete"):
            raise ValueError("worker returned incomplete artifacts")
        if entry.is_dir():
            yield from _files(entry)
        else:
            yield entry


def _hashes(folder):
    result = {}
    for file in _files(folder):
        if file != folder / PUBLICATION:
            with file.open("rb") as f:
                result[file.relative_to(folder).as_posix()] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
    return result


def seal(stage, final, row, result):
    """Prepare immutable artifacts before the transaction reserving publication."""
    before = json.dumps(str(stage))[1:-1]
    after = json.dumps(str(final))[1:-1]
    for file in _files(stage):
        # Frame destinations already refer to the final path. The scene is
        # immutable source data and must not be rewritten during publication.
        if file.suffix == ".json" and file.name not in ("scene.json", "frame.json"):
            text = file.read_text(encoding="utf8")
            updated = text.replace(before, after)
            if updated != text:
                file.write_text(updated, encoding="utf8")
    with (stage / "request.json").open("x", encoding="ascii") as f:
        f.write(row["request"])
    files = _hashes(stage)
    # Re-read the worker's journaled bytes before publishing. A damaged frame
    # must not acquire a fresh, apparently valid checksum at the rename boundary.
    proofs = result.pop("_frame_proofs", {})
    if any(files.get(name) != expected for name, expected in proofs.items()):
        raise ValueError("frame integrity failure before publication")
    if not any(
        k.endswith("frame.json") or k in ("query.json", "scan.json") for k in files
    ):
        raise ValueError("worker did not write a complete output")
    result = json.loads(encode(result).replace(before, after))
    record = encode(
        dict(
            schema="os-render/publication/1",
            job=row["job"],
            build=row["build"],
            attempt=row["attempt"],
            signature=row["signature"],
            files=files,
        )
    )
    with (stage / PUBLICATION).open("x", encoding="ascii") as f:
        f.write(record)
        f.flush()
        os.fsync(f.fileno())
    return digest(record), result


def verify_files(folder, signature):
    _no_links(folder)
    marker = folder / PUBLICATION
    _no_links(marker)
    record = marker.read_text(encoding="ascii")
    if digest(record) != signature or json.loads(record)["files"] != _hashes(folder):
        raise ValueError("publication integrity failure")


def reclaim(root, records, dry_run):
    """Discard only private scratch belonging to verified successful jobs.

    The caller holds the broker lock. Validate every tree before changing
    any file. An interrupted sweep is idempotent and can be repeated.
    """
    paths = []
    total = 0

    def inspect(path):
        nonlocal total
        _no_links(path)
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            for child in path.iterdir():
                inspect(child)
            paths.append((path, True))
        else:
            total += info.st_size
            paths.append((path, False))

    for name in ("results", "checkpoints", "staging"):
        _no_links(root / name)
    for row, tokens in records:
        job = row["job"]
        if row["status"] != "done" or not HEX.fullmatch(job):
            raise ValueError("reclaim requires completed jobs with verified results")
        verify_files(root / "results" / job, row["manifest"])
        if not all(HEX.fullmatch(token) for token in tokens):
            raise ValueError("invalid attempt token")
        for folder in (
            root / "checkpoints" / job,
            *(root / "staging" / token for token in tokens),
        ):
            if os.path.lexists(folder):
                _no_links(folder)
                if not folder.is_dir():
                    raise ValueError("expected a private scratch directory")
                inspect(folder)
    if not dry_run:
        for path, is_dir in paths:
            _no_links(path)
            if is_dir:
                path.rmdir()
            else:
                path.unlink()
    return dict(
        dry_run=dry_run,
        jobs=len(records),
        bytes=total,
        files=sum(not d for _, d in paths),
        directories=sum(d for _, d in paths),
    )
