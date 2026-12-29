"""OptiX via Mitsuba/Dr.Jit. Single primary-surface preview only."""

import numpy as np

from . import partitions
from .scene import packed, unit
from .studio import _LOCK


def _same_transform(cache, group, origin, scale):
    return (
        cache.get("indices") is group.indices
        and np.array_equal(cache["origin"], origin)
        and cache["scale"] == scale
    )


def incremental_mb(meshes, cache, plan, wanted):
    """Estimate *new* allocations separately from the full caller budget."""
    full = plan["gpu_base_estimate_mb"]
    if (
        cache.get("owner") is not meshes
        or "scene" not in cache
        or not hasattr(meshes, "geometry_key")
        or meshes._packed is None
    ):
        return full
    w, h = plan["size"]
    nf, nv = plan["triangles"], plan["vertices"]
    allocation = 320_000_000 + w * h * 192
    if cache.get("key") is not meshes.geometry_key:
        moved = cache.get("moved")
        if not moved:
            return full
        group = meshes._packed
        lo, hi = getattr(meshes, "bounds", None) or group.bounds()
        if not _same_transform(cache, group, lo + (hi - lo) / 2, np.max(hi - lo)):
            return full
        # Retain scratch for updating the existing device acceleration structure.
        allocation += (
            nf * 120 + nv * 32 + sum(len(meshes[j]["vertices"]) for j in moved) * 64
        )
    if "xyz" not in cache and wanted & {"depth", "world", "normal", "rgb", "linear"}:
        allocation += nv * 24 + nf * 12
    if "objects" not in cache and wanted & {"object", "triangle", "rgb", "linear"}:
        allocation += nf * 4
    if "faces" not in cache and "face" in wanted:
        allocation += nf * 4
    if "first" not in cache and "triangle" in wanted:
        allocation += len(meshes) * 4
    if "table" not in cache and wanted & {"rgb", "linear"}:
        allocation += len(meshes) * 32
    return min(full, (allocation + 999999) // 1000000)


def trace(meshes, c, w, h, q, cache, check, *, native=False):
    from ._native import drjit_backend

    dr = drjit_backend()
    import mitsuba as mi

    with _LOCK:
        previous = mi.variant()
        try:
            mi.set_variant("cuda_ad_rgb")
            tensors, reused = _trace(mi, dr, meshes, c, w, h, q, cache, check)
            if native:
                dr.sync_thread()
                return tensors, {}, reused, {}
            return (
                {k: np.array(a, copy=True) for k, a in tensors.items()},
                {},
                reused,
                {},
            )
        finally:
            if previous:
                mi.set_variant(previous)


def _behind_eye(meshes, group, eye, forward):
    """Reject only actual vertices on or behind the eye plane.

    A close-up of a wide, shallow assembly frequently puts the camera inside
    its bounding sphere. A supporting corner often proves the whole scene is
    in front without gathering a dense array of all translated vertices.
    """
    lo, hi = getattr(meshes, "bounds", None) or group.bounds()
    support = np.where(forward >= 0, lo, hi)
    margin = 32 * np.finfo(float).eps * max(1.0, np.max(np.abs(np.r_[lo, hi, eye])))
    if np.dot(support - eye, forward) > margin:
        return False
    if len(group.counts) < 256:
        return np.min((group.vertices - eye) @ forward) <= 0
    bounds = group.clusters()
    corners = np.where(forward >= 0, bounds[:, 0], bounds[:, 1])
    for block in np.flatnonzero((corners - eye) @ forward <= margin):
        offset = int(block) * group.cluster_size
        end = offset + group.cluster_size
        stop = group.vfirst[end] if end < len(group.vfirst) else group.vertex_count
        vertices = group.interval(group.vfirst[offset], stop)
        if np.min((vertices - eye) @ forward) <= 0:
            return True
    return False


def _trace(mi, dr, meshes, c, w, h, q, cache, check):
    key = (
        meshes.geometry_key
        if hasattr(meshes, "geometry_key")
        else tuple(m["key"] for m in meshes)
    )
    group = packed(meshes)
    if len(group.indices) > 2**31 - 1 or group.vertex_count > 2**32 - 1:
        raise ValueError("GPU index range exceeded")
    if cache.get("owner") is not meshes:
        cache.clear()
    moved = cache.pop("moved", ())
    reused = cache.get("key") == key
    unchanged = len(meshes) if reused else 0
    update = dict(strategy="reuse", vertices=0, triangles=0, objects=0)
    changed_groups = 0
    if not reused:
        lo, hi = getattr(meshes, "bounds", None) or group.bounds()
        origin = lo + (hi - lo) / 2
        scale = np.max(hi - lo)
        if not scale > 0:
            raise ValueError("degenerate scene")
        f = group.indices
        check()
        if moved and _same_transform(cache, group, origin, scale):
            ids = np.concatenate(
                [
                    np.arange(
                        group.vfirst[j],
                        group.vfirst[j] + len(meshes[j]["vertices"]),
                        dtype=np.uint32,
                    )
                    for j in moved
                ]
            )
            positions = np.concatenate([meshes[j]["vertices"] for j in moved])
            values = ((positions - origin) / scale).astype(np.float32)
            if cache["parts"] is not None:
                changed_groups = cache["parts"].update(mi, dr, ids, values)
            else:
                params = mi.traverse(cache["scene"])
                target = params["geometry.positions"].array
                components = (ids[:, None] * 3 + np.arange(3, dtype=np.uint32)).ravel()
                dr.scatter(target, mi.Float(values.ravel()), mi.UInt(components))
                params.set_dirty("geometry.positions")
                params.update()
                changed_groups = 1
            if "xyz" in cache:
                rows = cache["xyz"][0]
                where = mi.UInt(ids)
                for row, axis in zip(rows, positions.T, strict=True):
                    dr.scatter(row, dr.cuda.Float64(np.ascontiguousarray(axis)), where)
                dr.eval(*rows)
            unchanged = len(meshes) - len(moved)
            cache.update(key=key)
            update = dict(
                strategy="vertex_patch",
                vertices=len(ids),
                objects=len(moved),
                triangles=0,
            )
        else:
            cache.clear()
            scene, parts = partitions.build(mi, dr, group, origin, scale, check)
            cache.update(
                key=key, scene=scene, origin=origin, scale=scale, indices=f, parts=parts
            )
            changed_groups = len(parts.starts) if parts else 1
            update = dict(
                strategy="build",
                vertices=group.vertex_count,
                triangles=len(f),
                objects=len(meshes),
            )
    parts = cache["parts"]
    cache["acceleration_groups"] = dict(
        count=len(parts.starts) if parts else 1, changed=changed_groups
    )
    cache.update(owner=meshes, update=update)
    center = cache["origin"]
    scale = cache["scale"]
    forward = unit(np.subtract(c["target"], c["eye"]))
    up = np.array(c["up"])
    right = np.cross(forward, up)
    eye = (np.asarray(c["eye"]) - center) / scale
    if np.linalg.norm(eye) > 1e6:
        raise RuntimeError("CUDA camera distance exceeds local precision envelope")
    if np.dot(-eye, forward) <= 1 and _behind_eye(
        meshes, group, np.asarray(c["eye"]), forward
    ):
        raise ValueError("geometry behind eye, move camera back")
    # Camera parameters vary on every observation. Keep them in device
    # memory so a moving sensor does not compile a new OptiX kernel per ray grid.
    origin32 = mi.Point3f(*eye.tolist())
    x_axis = mi.Vector3f(*right.tolist())
    y_axis = mi.Vector3f(*up.tolist())
    view = mi.Vector3f(
        *(
            ((np.asarray(c["target"]) - center) / scale - eye)
            if c["perspective"]
            else forward
        ).tolist()
    )
    pitch = mi.Float(c["span"] / h / scale)
    dr.make_opaque(origin32, x_axis, y_axis, view, pitch)
    i = dr.arange(mi.UInt, w * h)
    x = (mi.Float(i % w) + 0.5 - w * 0.5) * pitch
    y = (h * 0.5 - 0.5 - mi.Float(i // w)) * pitch
    delta = x_axis * x + y_axis * y
    if c["perspective"]:
        ray = mi.Ray3f(origin32, dr.normalize(view + delta))
    else:
        ray = mi.Ray3f(origin32 + delta, view)
    hit = cache["scene"].ray_intersect_preliminary(ray)
    valid = hit.is_valid()
    index = parts.index(mi, dr, hit, valid) if parts else hit.prim_index
    requested = set(q["outputs"])
    if (
        "face" in requested
        and "faces" not in cache
        and getattr(meshes, "has_faces", True)
    ):
        for mesh in meshes:
            faces = mesh["source"].get("triangle_faces")
            if faces is not None:
                values = np.asarray(faces)
                if (
                    values.ndim != 1
                    or len(values) != len(mesh["triangles"])
                    or values.dtype.kind not in "iu"
                    or values.max() > 2**31 - 1
                    or values.min() < -1
                ):
                    raise ValueError("CUDA face IDs require one int32 per triangle")
    arrays = {}
    hw = (h, w)
    nan = float("nan")

    def table(name, create):
        if name not in cache:
            cache[name] = create()
        return cache[name]

    # All indices below refer to the original unmerged meshes in input order.
    obj = None
    if requested & {"rgb", "linear", "object", "triangle"}:
        if len(meshes) == 1:
            obj = dr.zeros(mi.UInt, w * h)
        else:
            mapping = table(
                "objects",
                lambda: mi.UInt(
                    np.repeat(np.arange(len(meshes), dtype=np.uint32), group.counts)
                ),
            )
            obj = dr.gather(mi.UInt, mapping, index, valid)

    def integer(name, values):
        arrays[name] = mi.TensorXi(dr.select(valid, mi.Int(values), -1), hw)

    if "object" in requested:
        integer("object", obj)
    if "triangle" in requested:
        start = table("first", lambda: mi.UInt(group.first.astype(np.uint32)))
        integer("triangle", index - dr.gather(mi.UInt, start, obj, valid))
    if "face" in requested and not getattr(meshes, "has_faces", True):
        integer("face", dr.full(mi.Int, -1, w * h))
    elif "face" in requested:
        faces = table(
            "faces",
            lambda: mi.Int(
                np.concatenate(
                    [
                        np.asarray(m["source"]["triangle_faces"], dtype=np.int32)
                        if "triangle_faces" in m["source"]
                        else np.full(len(m["triangles"]), -1, np.int32)
                        for m in meshes
                    ]
                )
            ),
        )
        integer("face", dr.gather(mi.Int, faces, index, valid))

    u, v = hit.prim_uv

    def vector(name, fields):
        val = mi.Vector3f(*[dr.select(valid, mi.Float(x), nan) for x in fields])
        arrays[name] = mi.TensorXf(dr.ravel(val), (h, w, 3))

    if "weights" in requested:
        vector("weights", [1 - u - v, u, v])
    if requested & {"depth", "world", "normal", "linear", "rgb"}:
        # Float32 intersections are carried back to the original double-precision
        # world frame entirely on device. No pixel-wise PCIe round trip.
        F = dr.cuda.Float64
        V = dr.cuda.Array3f64
        axis64 = V(*forward.tolist())
        dr.make_opaque(axis64)

        def upload():
            return (
                [F(np.ascontiguousarray(a)) for a in group.vertices.T],
                [
                    mi.UInt(np.ascontiguousarray(a, dtype=np.uint32))
                    for a in group.indices.T
                ],
            )

        vertices, faces = table("xyz", upload)

        def vertex(face):
            ids = dr.gather(mi.UInt, face, index, valid)
            return V(*[dr.gather(F, a, ids, valid) for a in vertices])

        a, b, c3 = (vertex(f) for f in faces)
        ab = b - a
        ac = c3 - a
        if requested & {"depth", "world"}:
            world = a + F(u) * ab + F(v) * ac
            if "world" in requested:
                pos = dr.select(valid, world, V(nan))
                arrays["world"] = dr.cuda.TensorXf64(dr.ravel(pos), (h, w, 3))
            if "depth" in requested:
                position64 = V(*map(float, c["eye"]))
                dr.make_opaque(position64)
                depth = dr.dot(world - position64, axis64)
                arrays["depth"] = dr.cuda.TensorXf64(dr.select(valid, depth, nan), hw)
        if requested & {"rgb", "linear", "normal"}:
            normal = dr.normalize(dr.cross(ab, ac))
            if "normal" in requested:
                vector("normal", normal)
            if requested & {"rgb", "linear"}:

                def materials():
                    if hasattr(meshes, "catalog"):
                        return [
                            dr.full(mi.Float, value, len(meshes))
                            for value in [0.28, 0.48, 0.68, 0.0]
                        ]
                    rows = np.array(
                        [
                            [
                                *m["material"].get("color", [0.28, 0.48, 0.68]),
                                m["material"].get("emission", 0),
                            ]
                            for m in meshes
                        ],
                        np.float32,
                    )
                    return [mi.Float(np.ascontiguousarray(row)) for row in rows.T]

                red, green, blue, strength = [
                    dr.gather(mi.Float, row, obj, valid)
                    for row in table("table", materials)
                ]
                light = unit(q.get("light", [-0.35, -0.6, 1]))
                lamp = V(*light.tolist())
                dr.make_opaque(lamp)
                shade = (
                    mi.Float(
                        0.3
                        + 0.65 * dr.maximum(0.0, dr.dot(normal, lamp))
                        + 0.16 * dr.abs(dr.dot(normal, axis64))
                    )
                    + strength
                )
                bg = q.get("background", [0.91, 0.94, 0.97])
                color = mi.Vector3f(
                    *[
                        dr.select(valid, component * shade, float(base))
                        for component, base in zip((red, green, blue), bg, strict=True)
                    ]
                )
                if "linear" in requested:
                    arrays["linear"] = mi.TensorXf(dr.ravel(color), (h, w, 3))
                if "rgb" in requested:
                    exposure = mi.Float(2.0 ** q.get("exposure", 0))
                    dr.make_opaque(exposure)
                    x = dr.clip(dr.ravel(color) * exposure, 0.0, 1.0)
                    srgb = dr.select(
                        x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055
                    )
                    arrays["rgb"] = dr.cuda.TensorXu8(
                        dr.cuda.UInt8(dr.round(srgb * 255)), (h, w, 3)
                    )
    dr.eval(*arrays.values())
    check()
    return arrays, unchanged
