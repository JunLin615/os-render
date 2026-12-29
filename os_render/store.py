"""Immutable, file-backed neutral scenes for trusted local processes.

A handle names a canonical manifest, never a Python object or IPC pointer.
Blob publication always precedes manifest publication. All readers are read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from . import catalog
from .scene import geometry, load, mesh_key

_FORMAT = "os-render/store/1"
_HEX = re.compile("[0-9a-f]{64}")
_BLOB = re.compile("[0-9a-f]{64}[.](npy|texture)")


def _encode_table(value):
    if isinstance(value, catalog.Objects):
        return list(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def canonical(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_encode_table,
    ).encode("ascii")


def is_handle(source):
    return isinstance(source, dict) and "scene_id" in source and "store" in source


def identity(handle):
    if not is_handle(handle) or set(handle) != {"scene_id", "store"}:
        raise ValueError("expected store and scene_id only")
    sid = handle["scene_id"]
    root = Path(handle["store"])
    if not root.is_absolute() or not isinstance(sid, str) or not _HEX.fullmatch(sid):
        raise ValueError(
            "expected absolute store and 64 lowercase hexadecimal scene_id"
        )
    return root.resolve(), sid


def _sync_parent(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_file(path, write):
    """Replace a single file only once the new payload is durable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".partial-", delete=False
    ) as f:
        temp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
        _sync_parent(path.parent)
    finally:
        temp.unlink(missing_ok=True)


@lru_cache(maxsize=2048)
def _checksum(path, stamp):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stamp(path):
    st = path.stat()
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)


def _check(path, digest, strict=False):
    stamp = _stamp(path)
    # Do not accept a partially written or altered blob on first use.
    if (getattr(_checksum, "__wrapped__") if strict else _checksum)(
        path, stamp
    ) != digest:
        raise ValueError(f"shared scene checksum mismatch: {path.name}")
    return stamp[0]


def _commit(directory, suffix, writer):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=".partial-", delete=False
    ) as stream:
        path = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            size = stream.tell()
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except BaseException:
            stream.close()
            path.unlink(missing_ok=True)
            raise
    dest = directory / (digest + suffix)
    try:
        # Link is an atomic create-if-absent even with many publishers. Local
        # NTFS and POSIX filesystems support links inside a single directory.
        try:
            os.link(path, dest)
        except FileExistsError:
            _check(dest, digest)
            return dest.name, size, False
        _sync_parent(directory)
        return dest.name, size, True
    finally:
        path.unlink(missing_ok=True)


def _records(scene):
    yield from scene.get("assets", {}).values()
    if not isinstance(scene["objects"], catalog.Objects):
        yield from scene["objects"]


def _files(scene):
    for obj in _records(scene):
        if "mesh_npy" in obj:
            yield from obj["mesh_npy"].values()
        mat = obj.get("material", {})
        if "texture" in mat:
            yield mat["texture"]


def publish(source, store):
    """Ingest geometry and local textures. Return a compact transferable handle."""
    root = Path(store).resolve()
    if is_handle(source):
        source = read(source)
    data = load(source)
    scene = {**data, "objects": [dict(o) for o in data["objects"]]}
    if "assets" in data:
        scene["assets"] = {k: dict(v) for k, v in data["assets"].items()}
    copied = 0
    written = 0
    sizes = {}
    intern = {}

    def add(suffix, writer):
        nonlocal copied, written
        name, size, new = _commit(root / "blobs", suffix, writer)
        sizes[name] = size
        copied += new
        written += size * new
        return name

    for obj in _records(scene):
        if "vertices" in obj or "mesh_npy" in obj or "triangles" in obj:
            key = mesh_key(obj)
            if key not in intern:
                v, f = geometry(obj)
                intern[key] = {
                    label: add(
                        ".npy",
                        lambda stream, arr=arr: np.save(
                            stream, np.ascontiguousarray(arr), allow_pickle=False
                        ),
                    )
                    for label, arr in [("vertices", v), ("triangles", f)]
                }
            obj["mesh_npy"] = intern[key]
            obj.pop("vertices", None)
            obj.pop("triangles", None)
        mat = obj.get("material", {})
        if "texture" in mat:
            name = Path(mat["texture"])
            if name not in intern:

                def copy_texture(out):
                    import shutil

                    with name.open("rb") as src:
                        shutil.copyfileobj(src, out, length=1024**2)

                intern[name] = add(".texture", copy_texture)
            obj["material"] = {**mat, "texture": intern[name]}
    # Freeze shape specifications, transforms, provenance and all metadata.
    payload = canonical({"format": _FORMAT, "scene": scene, "sizes": sizes})
    name, n, new = _commit(root / "scenes", ".json", lambda f: f.write(payload))
    handle = {"store": str(root), "scene_id": name[:-5]}
    return dict(
        scene=handle,
        manifest_created=new,
        blobs=len(sizes),
        blobs_created=copied,
        blob_bytes=sum(sizes.values()),
        bytes_written=written + n * new,
        manifest_bytes=n,
    )


def _read(handle, strict, *, compact=False, header_only=False):
    root, sid = identity(handle)
    path = root / "scenes" / (sid + ".json")
    stamp = _stamp(path)
    envelope = None
    if not strict and (compact or header_only):
        envelope = catalog.open_scene(root, sid, path, header_only=header_only)
    if envelope is None:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != sid:
            raise ValueError("shared scene manifest checksum mismatch")
        envelope = json.loads(payload)
    if envelope.get("format") != _FORMAT:
        raise ValueError("unsupported shared scene")
    sizes = envelope["sizes"]
    scene = envelope["scene"]
    if set(_files(scene)) != set(sizes):
        raise ValueError("invalid shared scene dependency list")
    for name, size in sizes.items():
        if (
            not _BLOB.fullmatch(name)
            or _check(root / "blobs" / name, name[:64], strict) != size
        ):
            raise ValueError("invalid shared scene blob")
    if _stamp(path) != stamp:
        raise ValueError("shared scene changed while loading")
    deps = _dependency_list(root, sizes)
    with _manifest_lock:
        key = (root, sid, stamp)
        _manifests[key] = deps
        _manifests.move_to_end(key)
        while len(_manifests) > 128:
            _manifests.popitem(last=False)
    return root, scene, sizes


_manifest_lock = Lock()
_manifests = OrderedDict()


def _dependency_list(root, sizes):
    # Keep only the dependency list, never the potentially large object table.
    return tuple(
        (root / "blobs" / name, name[:64], size) for name, size in sizes.items()
    )


def confirm(root, sid):
    """Check immutable dependencies, re-hashing any changed stat fingerprint."""
    path = root / "scenes" / (sid + ".json")
    key = (root, sid, _stamp(path))
    with _manifest_lock:
        deps = _manifests.get(key)
        if deps is not None:
            _manifests.move_to_end(key)
    if deps is None:
        _, _, sizes = _read(
            {"store": str(root), "scene_id": sid}, False, header_only=True
        )
        deps = _dependency_list(root, sizes)
    for blob, key, size in deps:
        if _check(blob, key) != size:
            raise ValueError("shared scene blob size changed")


def verify(handle):
    """Re-read every referenced byte. Returns a summary or raises."""
    _, scene, sizes = _read(handle, True)
    objects = scene["objects"]
    groups = sum(bool(o.get("group")) for o in objects)
    hidden = sum(bool(o.get("hidden")) and not o.get("group") for o in objects)
    return {
        "scene_id": handle["scene_id"],
        "objects": len(objects),
        "nodes": len(objects),
        "group_nodes": groups,
        "hidden_objects": hidden,
        "renderable_objects": len(objects) - groups - hidden,
        "blobs": len(sizes),
        "blob_bytes": sum(sizes.values()),
        "verified": True,
    }


def read(handle, *, compact=False):
    root, scene, _ = _read(handle, False, compact=compact)
    for obj in _records(scene):
        if "mesh_npy" in obj:
            obj["mesh_npy"] = {
                k: str(root / "blobs" / v) for k, v in obj["mesh_npy"].items()
            }
        mat = obj.get("material", {})
        if "texture" in mat:
            mat["texture"] = str(root / "blobs" / mat["texture"])
    return scene


def info(root):
    """Inspect storage without traversing unrelated folders or removing data."""
    summary = {}
    for group in ("scenes", "blobs", "spatial", "prepared"):
        count = size = partial = 0
        for file in (Path(root) / group).glob("*"):
            if file.is_file():
                try:
                    size += file.stat().st_size
                except FileNotFoundError:
                    continue
                count += 1
                partial += file.name.startswith(".partial-")
        summary[group] = dict(files=count, bytes=size, partial=partial)
    return summary


def prune(root, *, dry_run=True, budget_mb=0, min_age_seconds=604800, keep=None):
    """Plan or reclaim stale prepared data. Source files are never candidates."""
    from .maintenance import prune as collect

    return collect(
        root,
        dry_run=dry_run,
        budget_mb=budget_mb,
        min_age_seconds=min_age_seconds,
        keep=keep,
    )
