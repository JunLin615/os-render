"""Bounded summaries of locked-camera changes, keyed by scene ID strings."""

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

from .object_index import Indexed, estimate, frame_objects
from .store import atomic_file


def _inside_result(folder):
    d = folder.resolve()
    return any((p / "publication.json").is_file() for p in (d, *d.parents) if p.name)


def _read(stack, folder, meta, requested):
    data = {}
    archive = None
    for name in requested:
        if meta.get("storage") == "npy":
            data[name] = np.load(
                folder / (name + ".npy"), mmap_mode="r", allow_pickle=False
            )
        elif name == "rgb" and meta.get("outputs") == ["rgb"]:
            with Image.open(folder / "rgb.png") as im:
                data[name] = np.asarray(im.convert("RGB"))
        else:
            if archive is None:
                archive = stack.enter_context(
                    np.load(folder / "data.npz", allow_pickle=False)
                )
            data[name] = archive[name]
        w, h = meta["size"]
        expected = (h, w, 3) if name == "rgb" else (h, w)
        if data[name].shape != expected:
            raise ValueError("array shape disagrees with frame")
    if "object" in data:
        ids = data["object"]
        if ids.dtype.kind != "i" or ids.min() < -1 or ids.max() >= len(meta["objects"]):
            raise ValueError("invalid object index")
    return data


def _affected(objects, index, mask, k):
    selected = index[mask]
    counts = np.bincount(selected[selected >= 0])
    ids = np.flatnonzero(counts)
    order = ids[np.lexsort((ids, -counts[ids]))[:k]]
    return [dict(id=objects[i]["id"], pixels=int(counts[i])) for i in order]


def compare(
    before, after, out=None, *, channels=None, depth_atol=1e-9, top=8, memory_mb=1024
):
    """Compare the available object, depth and display samples in two frames."""
    a, b = Path(before), Path(after)
    from .replies import check_frame

    check_frame(a)
    check_frame(b)
    if type(top) is not int or not 0 <= top <= 128:
        raise ValueError("top must be 0..128")
    if type(depth_atol) not in (float, int) or not 0 <= depth_atol < float("inf"):
        raise ValueError("invalid depth_atol")
    if type(memory_mb) not in (float, int) or not 0 < memory_mb < float("inf"):
        raise ValueError("invalid memory_mb")
    files = [folder / "frame.json" for folder in (a, b)]
    cost = sum(f.stat().st_size for f in files) * 12
    if cost > memory_mb * 1000000:
        raise MemoryError("metadata exceeds compare budget")
    left, right = [json.loads(f.read_text(encoding="utf8")) for f in files]
    if (
        left["size"] != right["size"]
        or left["camera"].keys() != right["camera"].keys()
        or any(
            not np.allclose(v, right["camera"][k], rtol=0, atol=1e-13)
            for k, v in left["camera"].items()
        )
    ):
        raise ValueError("lock camera and size")
    w, h = left["size"]
    if cost + w * h * 96 > memory_mb * 1e6:
        raise MemoryError("compare exceeds memory budget")
    shared = {"object", "depth", "rgb"}
    for meta in (left, right):
        shared.intersection_update(meta.get("outputs", shared))
    if channels is not None:
        if not isinstance(channels, (list, tuple)) or not set(channels) <= shared:
            raise ValueError("choose shared object, depth or rgb channels")
        shared = set(channels)
    if not shared:
        raise ValueError("no shared object, depth or rgb channels")
    if "object" in shared:
        for folder, meta in [(a, left), (b, right)]:
            if "object_index" in meta:
                cost += estimate(folder, meta["object_index"])
            if cost + w * h * 96 > memory_mb * 1e6:
                raise MemoryError("object index exceeds compare budget")
            meta["objects"] = frame_objects(folder, meta)
    changes = {}
    touched = {}
    with ExitStack() as stack:
        u = _read(stack, a, left, shared)
        v = _read(stack, b, right, shared)
        mask = np.zeros((h, w), bool)
        for name in sorted(shared):
            if name == "object":
                # RGBA and integer labels cannot encode stable object identity.
                # Remap only the per-object table, never a frame of ID strings.
                old, new = left["objects"], right["objects"]
                same_index = (
                    isinstance(old, Indexed)
                    and isinstance(new, Indexed)
                    and old.digest == new.digest
                )
                if len(old) == len(new) and (
                    same_index or all(i["id"] == j["id"] for i, j in zip(old, new))
                ):
                    delta = u[name] != v[name]
                else:
                    lookup = {m["id"]: i for i, m in enumerate(old)}
                    mapping = np.fromiter(
                        (lookup.get(m["id"], len(old)) for m in new), np.int64, len(new)
                    )
                    delta = u[name] != np.append(mapping, -1)[v[name]]
            elif name == "rgb":
                delta = (u[name] != v[name]).any(2)
            else:
                delta = ~np.isclose(
                    u[name], v[name], rtol=0, atol=depth_atol, equal_nan=True
                )
            changes[name] = int(np.count_nonzero(delta))
            mask |= delta
        if top and "object" in shared:
            touched["before"] = _affected(old, u["object"], mask, top)
            touched["after"] = _affected(new, v["object"], mask, top)
    rows = np.flatnonzero(mask.any(1))
    cols = np.flatnonzero(mask.any(0))
    box = (
        [int(cols[0]), int(rows[0]), int(cols[-1] + 1), int(rows[-1] + 1)]
        if len(rows)
        else None
    )
    dest = Path(out) if out is not None else b
    diff = None
    if _inside_result(dest):
        if out is not None:
            raise ValueError("choose a diff directory outside immutable queue results")
    else:
        diff = dest / "diff.png"
        atomic_file(diff, lambda f: Image.fromarray(mask).save(f, format="PNG"))
    return dict(
        pixels=int(mask.sum()),
        bbox=box,
        changes=changes,
        affected=touched,
        diff=str(diff) if diff else None,
    )
