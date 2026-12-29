"""Independent OptiX geometry groups with global primitive numbering.

Each leaf is an identity instance. Vertices remain in one normalized world
frame. No object crosses a boundary, including nonuniform mesh sizes.
"""

from dataclasses import dataclass

import numpy as np

from .studio import _mesh


@dataclass
class Parts:
    starts: np.ndarray
    vertices: np.ndarray
    first: np.ndarray
    offsets: object
    low: int
    params: object

    def index(self, mi, dr, hit, valid):
        shape = dr.reinterpret_array(mi.UInt, hit.shape)
        base = dr.gather(mi.UInt, self.offsets, shape - self.low, valid)
        return hit.prim_index + base

    def update(self, mi, dr, ids, values):
        # Deferred moves are accumulated as a sorted set by the session.
        owner = np.searchsorted(self.vertices, ids, side="right") - 1
        parts, starts = np.unique(owner, return_index=True)
        axes = np.arange(3, dtype=np.uint32)
        for part, a, b in zip(parts, starts, [*starts[1:], len(ids)], strict=True):
            path = f"g{part}.geometry.positions"
            local = ids[a:b] - int(self.vertices[part])
            components = (local[:, None] * 3 + axes).ravel()
            dr.scatter(
                self.params[path].array,
                mi.Float(values[a:b].ravel()),
                mi.UInt(components),
            )
            self.params.set_dirty(path)
        self.params.update()
        return len(parts)


def boundaries(group):
    if len(group.counts) < 256 or len(group.indices) < 524288:
        return None
    # Target 256 Ki primitives per group, with a cap on top-level instances.
    step = max(262144, (len(group.indices) + 47) // 48)
    boundaries = group.first.searchsorted(np.arange(0, len(group.indices), step))
    starts = np.unique(boundaries[boundaries < len(group.first)])
    return starts if len(starts) > 1 else None


def build(mi, dr, group, origin, scale, check):
    starts = boundaries(group)
    if starts is None:
        shape = _mesh(
            mi, dict(vertices=group.vertices, triangles=group.indices), origin, scale
        )
        return mi.load_dict(dict(type="scene", geometry=shape), parallel=False), None
    vertices = group.vfirst[starts]
    first = group.first[starts]
    shapes = []
    desc = dict(type="scene")
    for i, (v, f) in enumerate(zip(vertices, first, strict=True)):
        check()
        endv = vertices[i + 1] if i + 1 < len(vertices) else group.vertex_count
        endf = first[i + 1] if i + 1 < len(first) else len(group.indices)
        shape = _mesh(
            mi,
            dict(vertices=group.interval(v, endv), triangles=group.indices[f:endf] - v),
            origin,
            scale,
        )
        desc[f"g{i}"] = dict(type="shapegroup", geometry=shape)
        desc[f"i{i}"] = dict(type="instance", group=dict(type="ref", id=f"g{i}"))
        shapes.append(shape)
    scene = mi.load_dict(desc, parallel=False)
    # Registry values are opaque and local to this live scene. Do not assume
    # any particular ID, order or density. Keep them off disk and off the wire.
    ids = np.array(
        dr.reinterpret_array(mi.UInt, mi.ShapePtr(shapes)), copy=True
    ).astype(np.int64)
    low = int(ids.min())
    span = int(ids.max()) - low + 1
    if low <= 0 or span > 1048576 or len(np.unique(ids)) != len(starts):
        raise RuntimeError("CUDA shape lookup unavailable")
    table = np.zeros(span, dtype=np.uint32)
    table[ids - low] = first
    return scene, Parts(
        starts, vertices, first, mi.UInt(table), low, mi.traverse(scene)
    )
