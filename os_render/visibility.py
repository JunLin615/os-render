"""Visibility counts in frame-object order, suitable for memory mapping."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .object_index import frame_objects

_SCHEMA = "os-render/visibility/1"
_FILE = "visibility.npy"


def count_stream(stream, group, area, total, *, stamps=None):
    """Count unique object/pixel pairs without retaining all crossing layers.

    Input follows flat primitive order, so only the last object can continue
    from one block into the next. One pixel-sized stamp buffer suffices for
    any number of overlapping objects, even across many consecutive blocks.
    """
    seen = np.full(area, -1, np.int64) if stamps is None else stamps
    previous = -1
    for p, flat, b, z in stream:
        if not len(p):
            continue
        objects = np.searchsorted(group.ends, flat, side="right")
        keys = np.unique(objects * area + p)
        ids, pixels = np.divmod(keys, area)
        cuts = np.concatenate(
            ([0], np.flatnonzero(ids[1:] != ids[:-1]) + 1, [len(ids)])
        )
        counts = np.diff(cuts)
        if ids[0] == previous:
            counts[0] -= np.count_nonzero(seen[pixels[: cuts[1]]] == previous)
        total[ids[cuts[:-1]]] += counts
        previous = ids[-1]
        seen[pixels[cuts[-2] :]] = previous
        yield p, flat if stamps is None else objects, b, z


def _front(stream, depth, owner):
    """Keep one nearest sample per pixel in an independent object range."""
    touched = []
    for p, obj, _, z in stream:
        # Chunks are in original face order. On ties retain the earlier
        # chunk, then choose the smallest object index within this one.
        nearer = z < depth[p]
        if not nearer.any():
            continue
        p, obj, z = p[nearer], obj[nearer], z[nearer]
        new = np.unique(p[depth[p] == np.inf])
        if len(new):
            touched.append(new)
        np.minimum.at(depth, p, z)
        win = z == depth[p]
        p = p[win]
        owner[p] = np.iinfo(np.int32).max
        np.minimum.at(owner, p, obj[win])
    if not touched:
        return np.empty(0, np.int32), np.empty(0), np.empty(0, np.int32)
    p = np.concatenate(touched)
    distances, labels = depth[p], owner[p]
    depth[p] = np.inf
    return p.astype(np.int32), distances, labels


class _Projection:
    """Nearest object per pixel and per-range samples behind the front surface."""

    def __init__(self, key, group, area, n):
        self.key = key
        self.indices = group.indices
        self.total = np.zeros(n, np.int64)
        self.depth = np.full(area, np.inf)
        self.owner = np.full(area, -1, np.int32)
        self.blocks = {}
        self.dirty = set()
        self.rows = 0

    def merge(self, p, z, obj):
        # Blocks are merged in object order. Exact ties belong to the first.
        nearer = z < self.depth[p]
        where = p[nearer]
        self.owner[where] = obj[nearer]
        self.depth[where] = z[nearer]

    def recount(self, old_new, check):
        """Revisit only pixels where a changed range might win or disappear."""
        pixels = np.unique(np.concatenate(old_new))
        if not len(pixels):
            return
        previous = self.owner[pixels]
        self.owner[pixels] = -1
        self.depth[pixels] = np.inf
        low, high = pixels[0], pixels[-1]
        for p, z, obj, start, stop in self.blocks.values():
            # Unchanged pixels already hold the minimum depth of all
            # unchanged ranges. A strict comparison cannot modify them.
            if start <= high and stop >= low:
                check()
                self.merge(p, z, obj)
        current = self.owner[pixels]
        np.add.at(self.visible, previous[previous >= 0], -1)
        np.add.at(self.visible, current[current >= 0], 1)


def projected_counts(meshes, c, w, h, cache, check, memory_mb):
    """Bounded fragment cache for visibility-only assembly requests."""
    from .scene import packed
    from .screen import COUNTS

    group = packed(meshes)
    area = w * h
    n = len(meshes)
    key = (str(c), w, h)
    state = cache.get(COUNTS)
    cache.clear()
    # Retain at most four screens plus short sparse ranges. The stored
    # front rows use at most one eighth of the request budget.
    limit = min(area * 4 + 65536, int(memory_mb * 1_000_000) // 128)
    reuse = (
        state is not None
        and state.key == key
        and state.indices is group.indices
        and state.rows <= limit
    )
    if reuse and not state.dirty:
        cache[COUNTS] = state
        return state.visible, state.total, n
    if reuse:
        update = _project(state, group, c, w, h, limit, check, reuse=True)
        if update is not None:
            cache[COUNTS] = state
            return update
        # Projection grew beyond the cache budget. Release the old state
        # before falling back to one complete streaming sweep.
        del state
    state = _Projection(key, group, area, n)
    result = _project(state, group, c, w, h, limit, check, reuse=False)
    if state.blocks:
        cache[COUNTS] = state
    return result


def _project(state, group, c, w, h, limit, check, *, reuse):
    from .screen import _PARTS, _range_hits, _visible

    n = len(state.total)
    area = w * h
    if reuse:
        todo = sorted(state.dirty)
        reused = n
    else:
        todo = range((n + _PARTS - 1) // _PARTS)
        reused = 0
    changed = []
    projected = _visible(group, c, w, h)
    stamps = np.full(area, -1, np.int64)
    scratch = np.full(area, np.inf)
    labels = np.empty(area, np.int32)
    for i in todo:
        check()
        offset = i * _PARTS
        if reuse:
            state.total[offset : offset + _PARTS] = 0
            reused -= min(n - offset, _PARTS)
        stream = _range_hits(group, offset, n, c, w, h, check, projected)
        counted = count_stream(stream, group, area, state.total, stamps=stamps)
        p, z, obj = _front(counted, scratch, labels)
        if reuse:
            old = state.blocks[i][0]
            changed.extend((old, p))
            state.rows -= len(old)
        elif len(p):
            state.merge(p, z, obj)
        state.rows += len(p)
        if state.rows <= limit:
            state.blocks[i] = p, z, obj, p.min(initial=area), p.max(initial=-1)
        elif reuse:
            return None
        else:
            state.blocks.clear()
    if reuse:
        state.recount(changed, check)
        state.dirty.clear()
    else:
        state.visible = np.bincount(state.owner[state.owner >= 0], minlength=n)
    return state.visible, state.total, reused


def save(folder, counts):
    path = folder / _FILE
    np.save(path, counts, allow_pickle=False)
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        format=_SCHEMA,
        file=_FILE,
        sha256=sha,
        count=len(counts),
        columns=["pixels", "projected"],
    )


def frame_visibility(folder, meta=None):
    """Verified read-only (N, 2) uint32 counts in frame_objects order."""
    root = Path(folder)
    from .replies import check_frame

    check_frame(root)
    if meta is None:
        meta = json.loads((root / "frame.json").read_bytes())
    index = meta.get("visibility_index")
    if index is None:
        rows = meta.get("visibility")
        if not rows:
            raise ValueError("frame has no visibility channel")
        labels = frame_objects(root, meta)
        counts = np.asarray(
            [
                (row["pixels"], row["projected"])
                for obj in labels
                for row in [rows[obj["id"]]]
            ],
            dtype="<u4",
        )
        counts.flags.writeable = False
        return counts
    if (
        index["format"] != _SCHEMA
        or index["file"] != _FILE
        or index["columns"] != ["pixels", "projected"]
        or index["count"] != meta["object_index"]["count"]
    ):
        raise ValueError("invalid visibility index")
    path = root / _FILE
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != index["sha256"]:
            raise ValueError("visibility checksum mismatch")
    result = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        result.dtype != np.dtype("<u4")
        or result.shape != (index["count"], 2)
        or np.any(result[:, 0] > result[:, 1])
        or np.any(result[:, 1] > int(meta["size"][0]) * int(meta["size"][1]))
    ):
        raise ValueError("invalid visibility counts")
    return result
