"""Chunked float64 projection and nearest-fragment reduction for dense scenes."""

import numpy as np

from .scene import packed, project, unit

BATCH = ("_os_render_batch",)
COUNTS = ("_os_render_counts",)
_MAX_BLOCK = 131072


def blocks(mesh, c, w, h, check):
    """Yield hits in original flat triangle order; never allocate all candidate pixels."""
    points = project(c, w, h, mesh["vertices"])
    faces = mesh["triangles"]
    for start in range(0, len(faces), 65536):
        check()
        a = points[faces[start : start + 65536]]
        lo = np.ceil(a[:, :, :2].min(1) - 1e-9).clip([0, 0], [w, h]).astype(np.int64)
        hi = (
            np.floor(a[:, :, :2].max(1) + 1e-9)
            .clip([-1, -1], [w - 1, h - 1])
            .astype(np.int64)
        )
        dims = np.maximum(hi - lo + 1, 0)
        u, v = (a[:, 1:, :2] - a[:, :1, :2]).transpose(1, 0, 2)
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        count = dims.prod(1) * (abs(det) > 1e-14)
        ends = count.cumsum()
        for offset in range(0, ends[-1], _MAX_BLOCK):
            check()
            r = np.arange(offset, min(offset + _MAX_BLOCK, ends[-1]))
            i = np.searchsorted(ends, r, side="right")
            j = r - ends[i] + count[i]
            x = lo[i, 0] + j % dims[i, 0]
            y = lo[i, 1] + j // dims[i, 0]
            dx = x - a[i, 0, 0]
            dy = y - a[i, 0, 1]
            b = (dx * v[i, 1] - dy * v[i, 0]) / det[i]
            d = (dy * u[i, 0] - dx * u[i, 1]) / det[i]
            weights = np.column_stack((1 - b - d, b, d))
            good = weights.min(1) >= -1e-11
            if not good.any():
                continue
            i = i[good]
            weights = weights[good].clip(0, 1)
            if c["perspective"]:
                weights /= a[i, :, 2]
            weights /= weights.sum(1, keepdims=True)
            depth = (weights * a[i, :, 2]).sum(1)
            yield (y * w + x)[good], i + start, weights, depth


def fragments(mesh, c, w, h, check, capacity):
    return _collect(blocks(mesh, c, w, h, check), capacity)


def _collect(stream, capacity):
    hits = []
    for block in stream:
        capacity -= len(block[0])
        if capacity < 0:
            raise MemoryError("fragment budget exceeded")
        hits.append(block)
    if not hits:
        return np.empty(0, int), np.empty(0, int), np.empty((0, 3)), np.empty(0)
    if len(hits) == 1:
        return hits[0]
    return tuple(map(np.concatenate, zip(*hits)))


def _primary(stream, w, h):
    """Bound memory under high depth complexity. Ties favour the lower flat ID."""
    zbuf = np.full(w * h, np.inf)
    face = np.full(w * h, np.iinfo(np.int64).max, np.int64)
    bary = np.empty((w * h, 3))
    for p, t, b, z in stream:
        # Strict < holds because blocks are sorted by original triangle number.
        closer = z < zbuf[p]
        if not closer.any():
            continue
        p, t, b, z = (arr[closer] for arr in (p, t, b, z))
        np.minimum.at(zbuf, p, z)
        winner = z == zbuf[p]
        p, t, b = (arr[winner] for arr in (p, t, b))
        face[p] = np.iinfo(np.int64).max
        np.minimum.at(face, p, t)
        good = face[p] == t
        bary[p[good]] = b[good]
    p = np.flatnonzero(np.isfinite(zbuf))
    return p, face[p], bary[p], zbuf[p]


_PARTS = 1024


def invalidate(cache, moved):
    """Mark affected ranges even if several revisions skip CPU projection."""
    if COUNTS in cache and moved:
        cache[COUNTS].dirty.update(i // _PARTS for i in moved)
        return
    batch = cache.get(BATCH)
    if not batch or not moved or not batch[3]:
        cache.clear()
        return
    for i in moved:
        batch[3].pop(i // _PARTS, None)


def _visible(group, c, w, h):
    """Conservative extent test. Near-plane uncertainty still goes to project()."""
    bounds = group.clusters()
    lo, hi = bounds[:, 0], bounds[:, 1]
    eye = np.asarray(c["eye"])
    direction = c["target"] - eye
    z = unit(direction)
    x = unit(np.cross(z, c["up"]))
    axes = np.stack((x, np.cross(x, z), z), axis=1)
    radius = (hi - lo) * 0.5
    center = (lo - eye + radius) @ axes
    extent = radius @ np.abs(axes)
    # Use the furthest corner of the interval, covering the entire box
    # even when its projected center is well outside a perspective crop.
    eps = 64 * np.finfo(float).eps * max(np.abs(bounds).max(), np.abs(eye).max(), 1)
    half = c["span"] * 0.5
    if c["perspective"]:
        half = half * (center[:, 2] + extent[:, 2] + eps) / np.linalg.norm(direction)
    return (center[:, 2] - extent[:, 2] <= eps) | (
        (np.abs(center[:, 0]) <= extent[:, 0] + half * w / h + eps)
        & (np.abs(center[:, 1]) <= extent[:, 1] + half + eps)
    )


def _range_hits(group, offset, n, c, w, h, check, visible):
    step = group.cluster_size
    end = min(offset + _PARTS, n)
    keep = np.flatnonzero(visible[offset // step : (end + step - 1) // step])
    if not len(keep):
        return
    end = min(end, offset + (int(keep[-1]) + 1) * step)
    offset += int(keep[0]) * step
    start = group.vfirst[offset]
    stop = group.vfirst[end] if end < n else group.vertex_count
    first = group.first[offset]
    mesh = dict(
        vertices=group.interval(start, stop),
        triangles=group.indices[first : group.ends[end - 1]] - start,
    )
    for p, t, b, z in blocks(mesh, c, w, h, check):
        yield p, t + first, b, z


def _ranges(group, n, c, w, h, check, parts, maximum):
    # Cache original (including hidden) fragments, so a moved occluder can
    # uncover unchanged geometry without projecting the whole assembly again.
    # Above the retention limit front-only reduction continues in streaming mode.
    budget = min(maximum, 4 * w * h + 65536, 2500000)
    visible = None
    for offset in range(0, n, _PARTS):
        check()
        key = offset // _PARTS
        if key in parts:
            for hit in parts[key]:
                budget -= len(hit[0])
                yield hit
            if budget < 0:
                parts.clear()
            continue
        if visible is None:
            visible = _visible(group, c, w, h)
        hits = []
        for item in _range_hits(group, offset, n, c, w, h, check, visible):
            p = item[0]
            budget -= len(p)
            if budget >= 0:
                hits.append(item)
            elif parts or hits:
                hits.clear()
                parts.clear()
            yield item
        if budget >= 0:
            parts[key] = hits


def _grouped(meshes, c, w, h, cache, check, maximum, front_only, projected):
    group = packed(meshes)
    key = (str(c), w, h, front_only, projected is not None)
    saved = cache.get(BATCH)
    parts = {}
    reused = 0
    if saved and saved[0] == key:
        if saved[1] is group:
            result = saved[2]
            if projected is not None:
                projected[:] = saved[4]
            if len(result[0]) > maximum:
                raise MemoryError("fragment budget exceeded")
            return (*result, len(meshes))
        if saved[1].indices is group.indices:
            parts = saved[3]
            reused = sum(min(_PARTS, len(meshes) - i * _PARTS) for i in parts)
    cache.clear()
    if len(meshes) >= 2 * _PARTS:
        stream = _ranges(group, len(meshes), c, w, h, check, parts, maximum)
    else:
        stream = blocks(
            dict(vertices=group.vertices, triangles=group.indices), c, w, h, check
        )
    if front_only:
        if projected is not None:
            from .visibility import count_stream

            stream = count_stream(stream, group, w * h, projected)
        p, flat, b, z = _primary(stream, w, h)
        if len(p) > maximum:
            raise MemoryError("fragment budget exceeded")
    else:
        p, flat, b, z = _collect(stream, maximum)
        order = np.lexsort((flat, z, p))
        p, flat, b, z = (a[order] for a in (p, flat, b, z))
    obj, t = group.local(flat)
    result = p, t, b, z, obj
    cache[BATCH] = (key, group, result, parts, projected)
    return (*result, reused)


def coverage(meshes, c, w, h, settings, cache, check, *, projected=None):
    maximum = int((settings.get("memory_mb", 1024) * 1000000 - w * h * 200) // 400)
    wanted = set(settings.get("outputs", []))
    front_only = (
        bool(wanted)
        and not wanted & {"hits", "visibility"}
        and "clip" not in settings
        and settings.get("mode") not in ("wire", "xray")
        and getattr(meshes, "opaque", False)
    )
    if len(meshes) >= 96 or (
        len(meshes) == 1 and (len(meshes[0]["triangles"]) >= 65536 or front_only)
    ):
        return _grouped(
            meshes,
            c,
            w,
            h,
            cache,
            check,
            maximum,
            front_only or projected is not None,
            projected,
        )
    hits = []
    reused = 0
    used = set()
    camera = str(c)
    for j, m in enumerate(meshes):
        check()
        key = (m["key"], camera, w, h)
        used.add(key)
        if key in cache:
            reused += 1
        else:
            cache[key] = fragments(m, c, w, h, check, maximum)
        p, t, b, z = cache[key]
        maximum -= len(p)
        if maximum < 0:
            raise MemoryError("fragment budget exceeded")
        hits.append((p, t, b, z, np.full(len(p), j)))
    for k in set(cache) - used:
        del cache[k]
    p, t, b, z, obj = map(np.concatenate, zip(*hits))
    check()
    order = np.lexsort((t, obj, z, p))
    if front_only:
        starts = np.unique(p[order], return_index=True)[1]
        order = order[starts]
    return (*(a[order] for a in (p, t, b, z, obj)), reused)


def attributes(meshes, obj, t, b, check):
    """Only gather triangles which survived projection, in bounded chunks."""
    world = np.empty((len(obj), 3))
    normals = np.empty_like(world)
    faces = np.full(len(obj), -1)
    if not len(obj):
        return world, normals, faces
    group = packed(meshes)
    table = None
    if getattr(meshes, "has_faces", True) and any(
        "triangle_faces" in m["source"] for m in meshes
    ):
        table = np.concatenate(
            [
                np.asarray(m["source"]["triangle_faces"], dtype=np.int64)
                if "triangle_faces" in m["source"]
                else np.full(len(m["triangles"]), -1)
                for m in meshes
            ]
        )
    for offset in range(0, len(obj), _MAX_BLOCK):
        check()
        s = slice(offset, offset + _MAX_BLOCK)
        flat = t[s] + group.first[obj[s]]
        tri = group.take(group.indices[flat])
        world[s] = np.einsum("ijk,ij->ik", tri, b[s])
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals[s] = n / np.maximum(1e-100, np.linalg.norm(n, axis=1, keepdims=True))
        if table is not None:
            faces[s] = table[flat]
    return world, normals, faces
