"""Packed world-space BVH. Boxes prune only, original float64 vertices decide hits."""

import hashlib
import itertools
import os
import struct
import tempfile
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import sparse

# Increment the format version when changing layout, branching or leaf size.
_MAGIC = b"OSRBVH01"
_HEADER = struct.Struct("<8s32sQI12x")
_WIDTH = 8
_LEAF = 8
_BLOCK = 32768


def _levels(n):
    counts = []
    while True:
        width = _LEAF if not counts else _WIDTH
        n = (n + width - 1) // width
        counts.append(n)
        if n == 1:
            return counts


def _size(n):
    return 4 * n + sum(_levels(n)) * 48


def _spread(a):
    """Interleave 21 bits with two zero bits between adjacent coordinates."""
    a = (a | (a << 32)) & 0x1F00000000FFFF
    a = (a | (a << 16)) & 0x1F0000FF0000FF
    a = (a | (a << 8)) & 0x100F00F00F00F00F
    a = (a | (a << 4)) & 0x10C30C30C30C30C3
    return (a | (a << 2)) & 0x1249249249249249


def _morton(bounds, check):
    # Morton coordinates only select neighbours. No quantization is applied
    # to vertices, box coordinates or ray tests.
    lo = bounds[:, 0].min(0)
    # Use cubic cells. Independently stretching a thin assembly to a cube
    # separates close neighbours into unrelated subtrees at every Z slice.
    extent = (bounds[:, 1].max(0) - lo).max() or 1.0
    codes = np.empty(len(bounds), np.uint64)
    for start in range(0, len(bounds), _BLOCK):
        check()
        boxes = bounds[start : start + _BLOCK]
        centers = (boxes[:, 0] - lo) * 0.5 + (boxes[:, 1] - lo) * 0.5
        cells = np.clip(centers / extent, 0, 1) * ((1 << 21) - 1)
        x, y, z = (_spread(np.asarray(a, np.uint64)) for a in cells.T)
        codes[start : start + len(boxes)] = x | (y << 1) | (z << 2)
    return codes.argsort(kind="stable").astype("<u4")


def _parents(children, width):
    starts = np.arange(0, len(children), width)
    parents = np.empty((len(starts), 2, 3), dtype="<f8")
    np.minimum.reduceat(children[:, 0], starts, axis=0, out=parents[:, 0])
    np.maximum.reduceat(children[:, 1], starts, axis=0, out=parents[:, 1])
    return parents


def _small_instances(group, n, width, check):
    """Sort one box per small equal-sized part. Keep triangle numbering intact."""
    part_boxes = np.empty((len(group.counts), 2, 3), dtype="<f8")
    check()
    np.minimum.reduceat(group.vertices, group.vfirst, axis=0, out=part_boxes[:, 0])
    np.maximum.reduceat(group.vertices, group.vfirst, axis=0, out=part_boxes[:, 1])
    permutation = _morton(part_boxes, check)
    order = np.empty(n, dtype="<u4")
    indices = order.reshape(-1, width)
    columns = np.arange(width, dtype="<u4")
    for start in range(0, len(permutation), _BLOCK):
        check()
        rows = permutation[start : start + _BLOCK]
        indices[start : start + len(rows)] = rows[:, None] * width + columns
    boxes = np.empty(((n + _LEAF - 1) // _LEAF, 2, 3), dtype="<f8")
    for begin in range(0, len(boxes), _BLOCK):
        check()
        end = min(len(boxes), begin + _BLOCK)
        if width >= _LEAF:
            # An eight-triangle leaf spans at most two neighbouring parts.
            offsets = np.arange(begin, end) * _LEAF
            left = part_boxes[permutation[offsets // width]]
            right = part_boxes[
                permutation[np.minimum(offsets + _LEAF - 1, n - 1) // width]
            ]
            boxes[begin:end, 0] = np.minimum(left[:, 0], right[:, 0])
            boxes[begin:end, 1] = np.maximum(left[:, 1], right[:, 1])
        else:
            ids = order[begin * _LEAF : end * _LEAF] // width
            boxes[begin:end] = _parents(part_boxes[ids], _LEAF)
    return _tree(order, boxes, check)


def _build(meshes, n, check):
    group = getattr(meshes, "_packed", None)
    if group is not None and len(meshes) >= 256:
        width = int(group.counts[0])
        if 0 < width <= 32 and np.all(group.counts == width):
            return _small_instances(group, n, width, check)
    bounds = np.empty((n, 2, 3), float)
    begin = 0
    geometry = (
        meshes
        if group is None
        else [dict(triangles=group.indices, vertices=group.vertices)]
    )
    for i, m in enumerate(geometry):
        if i % 128 == 0:
            check()
        faces = m["triangles"]
        vertices = m["vertices"]
        for start in range(0, len(faces), _BLOCK):
            if len(faces) > _BLOCK:
                check()
            a, b, c = vertices[faces[start : start + _BLOCK]].transpose(1, 0, 2)
            end = begin + len(a)
            bounds[begin:end, 0] = np.minimum(np.minimum(a, b), c)
            bounds[begin:end, 1] = np.maximum(np.maximum(a, b), c)
            begin = end
    order = _morton(bounds, check)
    boxes = np.empty(((n + _LEAF - 1) // _LEAF, 2, 3), dtype="<f8")
    for start in range(0, n, _BLOCK):
        check()
        parents = _parents(bounds[order[start : start + _BLOCK]], _LEAF)
        boxes[start // _LEAF : start // _LEAF + len(parents)] = parents
    del bounds
    return _tree(order, boxes, check)


def _tree(order, boxes, check):
    levels = [boxes]
    while len(levels[-1]) > 1:
        check()
        levels.append(_parents(levels[-1], _WIDTH))
    return order, levels


def _digest(meshes, check):
    digest = hashlib.sha256(_MAGIC + b"cubic-v2")
    if getattr(meshes, "_packed", None) is not None and len(meshes) >= 256:
        # A packed collection is keyed by flat geometry plus the partition.
        # No dependency on process-local object addresses or scene paths.
        digest.update(b"flat-v1")
        group = meshes.packed()
        for value in (group.counts, group.vertices, group.indices):
            digest.update(str((value.dtype.str, value.shape)).encode("ascii"))
            for start in range(0, len(value), _BLOCK * 8):
                check()
                digest.update(np.ascontiguousarray(value[start : start + _BLOCK * 8]))
        return digest.digest()
    for i, m in enumerate(meshes):
        if i % 128 == 0:
            check()
        for name in ("vertices", "triangles"):
            value = m[name]
            digest.update(str((value.dtype.str, value.shape)).encode("ascii"))
            for start in range(0, len(value), _BLOCK * 8):
                if len(value) > _BLOCK * 8:
                    check()
                digest.update(np.ascontiguousarray(value[start : start + _BLOCK * 8]))
    return digest.digest()


@contextmanager
def _lock(path, check):
    """OS-owned advisory lock, automatically released on process exit."""
    with path.open("a+b") as file:
        if os.name == "nt":
            import msvcrt

            def acquire():
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        while True:
            check()
            try:
                acquire()
                break
            except (BlockingIOError, PermissionError):
                time.sleep(0.025)
        yield


def _load(path, key, n, check):
    # NTFS can transiently deny an open racing the atomic rename performed
    # by another builder. Never turn a sharing violation into a cache miss.
    for delay in (0.005, 0.01, 0.02, 0.04, 0.08, None):
        try:
            return _read_index(path, key, n, check)
        except PermissionError:
            if os.name != "nt" or delay is None:
                raise
            check()
            time.sleep(delay)


def _read_index(path, key, n, check):
    try:
        file = path.open("rb")
    except FileNotFoundError:
        return None
    with file:
        if os.fstat(file.fileno()).st_size != _HEADER.size + _size(n):
            return None
        magic, tag, count, expected = _HEADER.unpack(file.read(_HEADER.size))
        if (magic, tag, count) != (_MAGIC, key, n):
            return None
        data = np.memmap(file, mode="r", dtype="u1", offset=_HEADER.size)
    crc = 0
    for start in range(0, len(data), 8 << 20):
        check()
        crc = zlib.crc32(data[start : start + (8 << 20)], crc)
    if crc != expected:
        return None
    order = np.frombuffer(data, "<u4", n)
    offset = order.nbytes
    levels = []
    for count in _levels(n):
        boxes = np.frombuffer(data, "<f8", count * 6, offset).reshape(count, 2, 3)
        levels.append(boxes)
        offset += boxes.nbytes
    return order, levels


def _write(path, key, index, check):
    order, levels = index
    crc = 0
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, suffix=".tmp"
    ) as file:
        temp = Path(file.name)
        try:
            file.write(bytes(_HEADER.size))
            for array in [order, *levels]:
                check()
                crc = zlib.crc32(array, crc)
                file.write(array)
            file.seek(0)
            file.write(_HEADER.pack(_MAGIC, key, len(order), crc))
            file.flush()
            os.fsync(file.fileno())
            file.close()
            check()
            os.replace(temp, path)
        finally:
            file.close()
            temp.unlink(missing_ok=True)


def _shared(folder, key, meshes, n, check):
    path = folder / (_MAGIC.decode() + "-" + key.hex() + ".bvh")
    found = _load(path, key, n, check)
    if found is not None:
        return found, "mmap"
    folder.mkdir(parents=True, exist_ok=True)
    with _lock(path.with_suffix(".lock"), check):
        found = _load(path, key, n, check)
        if found is not None:
            return found, "mmap"
        _write(path, key, _build(meshes, n, check), check)
        result = _load(path, key, n, check)
        if result is None:
            raise OSError("spatial cache validation failed")
        return result, "created"


@dataclass
class Index:
    order: np.ndarray
    levels: list
    offsets: np.ndarray
    signature: tuple
    references: tuple
    reverse: np.ndarray | None = None
    edited: frozenset = frozenset()

    def lookup(self, flat):
        if len(self.offsets) == 2:
            return np.zeros(len(flat), dtype=np.intp), flat
        which = np.searchsorted(self.offsets, flat, side="right") - 1
        return which, flat - self.offsets[which]


def _refit(previous, meshes, changed, signature, check):
    """Tighten moved leaves and their ancestors without modifying a shared index."""
    group = meshes.packed()
    n = len(previous.order)
    edited = previous.edited.union(changed)
    # Periodically regroup triangles after substantial motion. Large individual
    # replacements also favour a complete build over sparse index gathering.
    if (
        len(edited) * 4 > len(meshes)
        or len(previous.offsets) != len(meshes) + 1
        or sum(int(group.counts[i]) for i in edited) > min(n // 4, 65536)
    ):
        return None
    reverse = previous.reverse
    if reverse is None:
        reverse = np.empty(n, "<u4")
        for start in range(0, n, 1 << 20):
            check()
            end = min(start + (1 << 20), n)
            reverse[previous.order[start:end]] = (
                np.arange(start, end, dtype=np.uint32) // _LEAF
            )
        reverse.flags.writeable = False
        previous.reverse = reverse
    moved = np.unique(
        np.concatenate([reverse[group.first[i] : group.ends[i]] for i in changed])
    )
    levels = []
    nodes = 0
    for level, original in enumerate(previous.levels):
        check()
        values = np.empty((len(moved), 2, 3), dtype=np.float64)
        width = _LEAF if not level else _WIDTH
        child = levels[-1] if level else previous.order
        for start in range(0, len(moved), _BLOCK // width):
            check()
            ids = moved[start : start + _BLOCK // width]
            batch = values[start : start + len(ids)]
            # The final node in a layer may be short. Repeated last children
            # have the same min and max as the true partial block.
            pointers = np.minimum(
                ids[:, None].astype(np.int64) * width + np.arange(width), len(child) - 1
            )
            if not level:
                triangles = group.take(group.indices[child[pointers]])
                batch[:, 0] = triangles.min(axis=(1, 2))
                batch[:, 1] = triangles.max(axis=(1, 2))
            else:
                boxes = child[pointers]
                batch[:, 0] = boxes[:, :, 0].min(axis=1)
                batch[:, 1] = boxes[:, :, 1].max(axis=1)
        levels.append(sparse.replace(original, moved, values))
        nodes += len(moved)
        moved = np.unique(moved // _WIDTH)
    index = Index(
        previous.order,
        levels,
        previous.offsets,
        signature,
        (meshes.geometry_key,),
        reverse,
        edited,
    )
    return index, nodes


def prepare(session, meshes, q, check):
    """Return a verified index plus request-local statistics."""
    check()
    n = (
        meshes.triangle_count
        if hasattr(meshes, "triangle_count")
        else sum(len(m["triangles"]) for m in meshes)
    )
    if not 0 < n <= 2**32 - 1:
        raise ValueError("spatial index requires 1..4294967295 triangles")
    # Public compile_scene callers can replace individual arrays. Only a
    # revision owned by Session has the immutable lifetime used by this shortcut.
    from . import Session

    own = isinstance(session, Session) and session._meshes is meshes
    arrays = (
        (meshes.geometry_key,)
        if own
        else tuple(m[name] for m in meshes for name in ("vertices", "triangles"))
    )
    memory = q.get("memory_mb", 1024) * 1000000
    nrays = len(q.get("rays", []))
    output = nrays * q.get("layers", 8) * 2500
    pairs = min(_BLOCK, n * max(1, nrays))
    source_bytes = (
        24 * (meshes.vertex_count + n) if own else sum(a.nbytes for a in arrays)
    )
    if n * 96 + source_bytes + pairs * 900 + output + 262144 > memory:
        raise MemoryError("spatial memory budget exceeded")
    root = getattr(session, "store_root", None)
    scene_id = getattr(session, "scene_id", None)
    shared = root is not None and scene_id is not None
    trusted = (own or all(not a.flags.writeable for a in arrays)) and getattr(
        session, "_meshes", None
    ) is not None
    signature = (
        ("owned", id(meshes.geometry_key))
        if own
        else ((root, scene_id, tuple(map(id, arrays))) if trusted else None)
    )
    previous = getattr(session, "_spatial", None)
    if own and previous is None and session._branch_base is not None:
        parent = session._branch_base
        previous, _ = prepare(parent, parent._meshes, q, check)
        session._spatial = previous
    info = {"triangles": n, "bytes": _size(n) + _HEADER.size}
    if trusted and previous is not None and previous.signature == signature:
        return previous, {**info, "cache": "memory"}
    if own and len(meshes) >= 256:
        meshes.packed()
    if (
        own
        and previous is not None
        and session._spatial_moves
        and previous.signature
        and previous.signature[0] == "owned"
    ):
        update = _refit(previous, meshes, session._spatial_moves, signature, check)
        if update is not None:
            index, nodes = update
            session._spatial = index
            moved = len(session._spatial_moves)
            session._spatial_moves.clear()
            return index, dict(
                **info,
                cache="refit",
                updated_objects=moved,
                updated_nodes=nodes,
                reverse_bytes=index.reverse.nbytes,
            )
    if shared:
        key = _digest(meshes, check)
        built, source = _shared(Path(root) / "spatial", key, meshes, n, check)
    else:
        built, source = _build(meshes, n, check), "built"
    if own and meshes._packed is not None:
        offsets = np.r_[np.int64(0), meshes._packed.ends]
    else:
        offsets = np.cumsum([0, *(len(m["triangles"]) for m in meshes)], dtype=np.int64)
    index = Index(*built, offsets, signature, arrays)
    if trusted:
        session._spatial = index
    if own:
        session._spatial_moves.clear()
    return index, {**info, "cache": source}


def _pairs(index, origins, directions, limits, check):
    """Bound each batch even when every leaf overlaps every ray."""
    children = np.arange(_WIDTH)
    leaf = np.arange(_LEAF)

    def intersects(rays, nodes, level):
        check()
        bounds = index.levels[level][nodes]
        lo, hi = bounds[:, 0], bounds[:, 1]
        # Allow for both the barycentric tolerance and world-coordinate rounding.
        pad = (hi - lo) * 3e-11 + 1e-10 + np.maximum(abs(lo), abs(hi)) * 2e-15
        d = directions[rays]
        o = origins[rays]
        fixed = d == 0
        a = lo - pad - o
        b = hi + pad - o
        with np.errstate(over="ignore", divide="ignore"):
            ta = np.divide(a, d, out=np.full_like(a, -np.inf), where=~fixed)
            tb = np.divide(b, d, out=np.full_like(b, np.inf), where=~fixed)
        near = np.minimum(ta, tb).max(axis=1)
        far = np.maximum(ta, tb).min(axis=1)
        valid = (
            np.maximum(near, 0) <= np.minimum(far, limits[rays]) + 1e-10
        ) & ~np.any(fixed & ((a > 0) | (b < 0)), axis=1)
        return valid

    def visit(visit_children, rays, nodes, level):
        valid = intersects(rays, nodes, level)
        nodes = nodes[valid]
        rays = rays[valid]
        width = _WIDTH if level else _LEAF
        size = len(index.levels[level - 1]) if level else len(index.order)
        step = _BLOCK // width
        for start in range(0, len(nodes), step):
            child = (
                nodes[start : start + step, None] * width
                + (children if level else leaf)
            ).ravel()
            inside = child < size
            r = np.repeat(rays[start : start + step], width)[inside]
            if level:
                yield from visit_children(visit_children, r, child[inside], level - 1)
            else:
                yield r, index.order[child[inside]]

    for start in range(0, len(origins), 4096):
        rays = np.arange(start, min(start + 4096, len(origins)))
        yield from visit(visit, rays, np.zeros_like(rays), len(index.levels) - 1)


def _gather(meshes, index, flat):
    group = getattr(meshes, "_packed", None)
    if group is not None:
        return group.take(group.indices[flat])
    if len(meshes) == 1:
        return meshes[0]["vertices"][meshes[0]["triangles"][flat]]
    obj, local = index.lookup(flat)
    order = obj.argsort(kind="stable")
    breaks = np.r_[0, np.flatnonzero(np.diff(obj[order])) + 1, len(obj)]
    tri = np.empty((len(flat), 3, 3))
    for start, end in itertools.pairwise(breaks):
        ids = order[start:end]
        m = meshes[obj[ids[0]]]
        tri[ids] = m["vertices"][m["triangles"][local[ids]]]
    return tri


def _intersect(meshes, index, origins, directions, limits, check, coplanar):
    for rays, flat in _pairs(index, origins, directions, limits, check):
        check()
        a, b, c = _gather(meshes, index, flat).transpose(1, 0, 2)
        u, v = b - a, c - a
        n = np.cross(u, v)
        norm = np.linalg.norm(n, axis=1)
        d = directions[rays]
        denom = np.einsum("ij,ij->i", n, d)
        delta = origins[rays] - a
        num = -np.einsum("ij,ij->i", delta, n)
        valid = np.abs(denom) > 1e-13 * norm
        coplanar[rays[(~valid) & (norm > 0) & (abs(num) <= 1e-10 * norm)]] = True
        t = np.divide(num, denom, out=np.full_like(num, -1.0), where=valid)
        ids = np.flatnonzero((t >= 0) & (t <= limits[rays]))
        if not len(ids):
            continue
        cross = np.cross(delta[ids] + t[ids, None] * d[ids], d[ids])
        s = -np.einsum("ij,ij->i", cross, v[ids]) / denom[ids]
        r = np.einsum("ij,ij->i", cross, u[ids]) / denom[ids]
        weights = np.column_stack((1 - s - r, s, r))
        inside = weights.min(axis=1) >= -1e-11
        ids = ids[inside]
        if len(ids):
            yield (
                rays[ids],
                flat[ids],
                t[ids],
                weights[inside],
                n[ids] / norm[ids, None],
            )


def _parse(rays):
    origins = np.asarray([r["origin"] for r in rays], dtype=float)
    dirs = np.asarray([r["direction"] for r in rays], dtype=float)
    if any(
        a.shape != (len(rays), 3) or not np.isfinite(a).all() for a in (origins, dirs)
    ):
        raise ValueError("expected finite XYZ ray")
    scales = np.abs(dirs).max(axis=1, keepdims=True)
    if not scales.all():
        raise ValueError("zero ray direction")
    dirs /= scales
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    limits = np.asarray([r.get("max_distance_mm", np.inf) for r in rays], float)
    if limits.shape != (len(rays),) or not np.all(limits >= 0):
        raise ValueError("invalid max_distance_mm")
    return origins, dirs, limits


def query(meshes, index, rays, layers, check, clip=None):
    """Keep the nearest layers plus one witness, and count every intersection."""
    origins, dirs, limits = _parse(rays)
    if clip is not None:
        clip = np.asarray(clip, float)
        if clip.shape != (4,) or not np.isfinite(clip).all() or not clip[:3].any():
            raise ValueError("expected finite clip plane [nx,ny,nz,offset]")
    items = [[] for _ in rays]
    counts = np.zeros(len(rays), np.int64)
    coplanar = np.zeros(len(rays), bool)
    for ray, flat, t, w, n in _intersect(
        meshes, index, origins, dirs, limits, check, coplanar
    ):
        if clip is not None:
            keep = (origins[ray] + t[:, None] * dirs[ray]) @ clip[:3] <= clip[3]
            if not keep.any():
                continue
            ray, flat, t, w, n = (a[keep] for a in (ray, flat, t, w, n))
        counts += np.bincount(ray, minlength=len(rays))
        order = np.lexsort((flat, t, ray))
        ids, first = np.unique(ray[order], return_index=True)
        for i, start, end in zip(ids, first, np.r_[first[1:], len(order)]):
            bucket = items[i]
            for j in order[start : min(end, start + layers + 1)]:
                bucket.append((float(t[j]), int(flat[j]), w[j].tolist(), n[j].tolist()))
            bucket.sort()
            del bucket[layers + 1 :]
    results = []
    for i, bucket in enumerate(items):
        if i % 128 == 0:
            check()
        hits = []
        for distance, face, weights, normal in bucket[:layers]:
            j = int(np.searchsorted(index.offsets, face, side="right")) - 1
            m = meshes[j]
            triangle = face - int(index.offsets[j])
            source = m["source"]
            mat = m["material"]
            hit = {
                "id": m["id"],
                "distance_mm": distance,
                "triangle": triangle,
                "weights": weights,
                "mesh_point_mm": (origins[i] + distance * dirs[i]).tolist(),
                "normal": normal,
                "alpha": mat.get("alpha", 0.3 if mat.get("kind") == "glass" else 1),
            }
            if "triangle_faces" in source:
                hit["face"] = int(source["triangle_faces"][triangle])
            for key in ("instance", "design_id", "instance_path"):
                if key in source:
                    hit[key] = source[key]
            hits.append(hit)
        reason = None
        if coplanar[i]:
            reason = "possible coplanar"
        elif hits:
            d = bucket[0][0]
            if len(bucket) > 1 and bucket[1][0] - d <= max(1e-9, d * 1e-12):
                reason = "tie"
            elif min(hits[0]["weights"]) <= 1e-10:
                reason = "boundary"
            elif hits[0]["alpha"] < 1:
                reason = "transparent"
        results.append(
            {
                "status": "ambiguous" if reason else ("ok" if hits else "miss"),
                "reason": reason,
                "count": int(counts[i]),
                "hits": hits,
            }
        )
        items[i] = None
    return results


def probe(meshes, index, camera, w, h, focus, check, clip=None):
    """Nearest-hit orthographic preview and unoccluded target footprint."""
    eye = np.array(camera["eye"])
    direction = camera["target"] - eye
    direction /= np.linalg.norm(direction)
    up = np.asarray(camera["up"])
    right = np.cross(direction, up)
    y, x = np.divmod(np.arange(w * h), w)
    origins = eye + (
        (x + 0.5 - w / 2)[:, None] * right + (h / 2 - y - 0.5)[:, None] * up
    ) * (camera["span"] / h)
    dirs = np.broadcast_to(direction, origins.shape)
    nearest = np.full(w * h, np.inf)
    first = np.full(w * h, -1, np.int64)
    projected = np.zeros(w * h, bool)
    begin, end = index.offsets[focus : focus + 2]
    for ray, flat, t, _, _ in _intersect(
        meshes,
        index,
        origins,
        dirs,
        np.full(w * h, np.inf),
        check,
        np.zeros(w * h, bool),
    ):
        if clip is not None:
            keep = (origins[ray] + t[:, None] * direction) @ clip[:3] <= clip[3]
            ray, flat, t = (a[keep] for a in (ray, flat, t))
        if not len(t):
            continue
        projected[ray[(flat >= begin) & (flat < end)]] = True
        order = np.lexsort((flat, t, ray))
        pixels, ids = np.unique(ray[order], return_index=True)
        best = order[ids]
        d = t[best]
        valid = (d < nearest[pixels]) | (
            (d == nearest[pixels]) & (flat[best] < first[pixels])
        )
        nearest[pixels[valid]] = d[valid]
        first[pixels[valid]] = flat[best[valid]]
    obj = np.full(w * h, -1)
    tri = np.full(w * h, -1)
    visible = first >= 0
    obj[visible], tri[visible] = index.lookup(first[visible])
    return obj.reshape(h, w), tri.reshape(h, w), np.flatnonzero(projected)


def coverage(meshes, index, camera, focus, samples, points, check, clip=None):
    """Visibility of exact area samples, independent of pixel/triangle density."""
    to_eye = np.subtract(camera["eye"], camera["target"])
    to_eye /= np.linalg.norm(to_eye)
    limits = (camera["eye"] - points) @ to_eye
    m = meshes[focus]
    a, b, c = m["vertices"][m["triangles"][samples]].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    visible = abs(n @ to_eye) > np.linalg.norm(n, axis=1) * 1e-13
    own = index.offsets[focus] + samples
    active = np.flatnonzero(visible)
    origins = points[active]
    for ray, flat, t, _, _ in _intersect(
        meshes,
        index,
        origins,
        np.broadcast_to(to_eye, origins.shape),
        limits[active],
        check,
        np.zeros(len(active), bool),
    ):
        i = active[ray]
        # Self-hits are expected at distance zero. Ties resolve in scene order.
        blocked = (flat != own[i]) & ((t > 1e-10) | (flat < own[i]))
        if clip is not None:
            blocked &= (origins[ray] + t[:, None] * to_eye) @ clip[:3] <= clip[3]
        visible[i[blocked]] = False
    return visible
