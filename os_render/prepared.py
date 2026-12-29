"""Optional shared world-space buffers for scenes made of many instances.

Only the immutable input handle is authoritative. Derived data is disposable
and the engine build participates in the cache key. No pickle or native pointers.
"""

import hashlib
import os
import struct
import sys
import time
from collections.abc import Mapping
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import catalog, identity, store
from .scene import Meshes, Packed, geometry, source_key
from .spatial import _lock

_MAGIC = b"OSRPACK2"
_HEADER = struct.Struct("<8s32s32s3Q")
_LAYOUT = np.dtype(
    [
        ("vertices", "<u8"),
        ("faces", "<u8"),
        ("dtype", "S4"),
        ("pad", "V4"),
        ("matrix", "V128"),
    ]
)


@lru_cache(maxsize=1)
def codec_id():
    """Fingerprint only the code and runtime used to derive a pack from a manifest.

    A CPU-only install can prime an equivalent Studio worker. Publication and
    job reuse still require the complete engine/dependency fingerprint.
    """
    dependencies = {
        "python": sys.version,
        "platform": sys.platform,
        "byteorder": sys.byteorder,
        "numpy": np.__version__,
        "trimesh": version("trimesh"),
        "manifold3d": version("manifold3d"),
    }
    for name in (
        "prepared",
        "catalog",
        "object_index",
        "identity",
        "scene",
        "sparse",
        "store",
    ):
        source = Path(__file__).with_name(name + ".py")
        dependencies[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
    return hashlib.sha256(store.canonical(dependencies)).hexdigest()


def _location(root, sid):
    key = hashlib.sha256(
        _MAGIC + bytes.fromhex(sid) + bytes.fromhex(codec_id())
    ).digest()
    return Path(root) / "prepared" / (key.hex() + ".pack"), key


def _write(f, key, meshes, check):
    group = meshes.packed()
    n = len(meshes)
    layout = getattr(group, "layout", None)
    if layout is None:
        digests = np.empty(n, dtype="V32")
        layout = np.zeros(n, dtype=_LAYOUT)
        for i, m in enumerate(meshes):
            if i % 4096 == 0:
                check()
            layout[i] = (
                len(m["vertices"]),
                len(m["triangles"]),
                m["triangles"].dtype.str,
                b"",
                m["key"][1],
            )
            digests[i] = m["_digest"]
    else:
        digests = group.digests
    v = np.ascontiguousarray(group.vertices, "<f8")
    t = np.ascontiguousarray(group.indices, "<i8")
    dims = n, len(v), len(t)
    h = hashlib.sha256(key + struct.pack("<3Q", *dims))
    f.write(bytes(_HEADER.size))
    for array in (layout, digests, v, t):
        buf = memoryview(array).cast("B")
        for offset in range(0, len(buf), 4 << 20):
            check()
            chunk = buf[offset : offset + (4 << 20)]
            h.update(chunk)
            f.write(chunk)
    f.seek(0)
    f.write(_HEADER.pack(_MAGIC, key, h.digest(), *dims))


def _buffers(path, key):
    with path.open("rb") as f:
        data = f.read(_HEADER.size)
        if len(data) != _HEADER.size:
            raise ValueError("incomplete prepared header")
        magic, stored, signature, n, nv, nt = _HEADER.unpack(data)
        length = _HEADER.size + (_LAYOUT.itemsize + 32) * n + 24 * (nv + nt)
        if (
            magic != _MAGIC
            or stored != key
            or min(n, nv, nt) < 1
            or os.fstat(f.fileno()).st_size != length
        ):
            raise ValueError("invalid prepared header")
        mapping = np.memmap(
            f,
            mode="r",
            dtype=np.uint8,
            offset=_HEADER.size,
            shape=(length - _HEADER.size,),
        )
    h = hashlib.sha256(key + struct.pack("<3Q", n, nv, nt))
    h.update(mapping)
    if h.digest() != signature:
        raise ValueError("prepared checksum mismatch")
    raw = np.asarray(mapping)
    start = n * _LAYOUT.itemsize
    layout = raw[:start].view(_LAYOUT)
    digests = raw[start : start + n * 32].view("V32")
    start += n * 32
    split = start + nv * 24
    group = Packed.__new__(Packed)
    group.digests = digests
    group.vertices = raw[start:split].view("<f8").reshape(nv, 3)
    group.indices = raw[split:].view("<i8").reshape(nt, 3)
    group.counts = layout["faces"].astype(np.int64)
    group.vfirst = layout["vertices"].cumsum(dtype=np.int64) - layout[
        "vertices"
    ].astype(np.int64)
    group.ends = group.counts.cumsum()
    group.first = group.ends - group.counts
    if group.ends[-1] != nt or int(layout["vertices"].sum()) != nv:
        raise ValueError("prepared count mismatch")
    return group, layout


class _Instance(Mapping):
    """Read-only descriptor. Matrix, vertices and digest stay in the shared mapping."""

    __slots__ = ("source", "index", "group", "base")
    _keys = ("id", "vertices", "triangles", "material", "key", "source", "_digest")

    def __init__(self, source, index, group, base):
        self.source, self.index, self.group, self.base = source, index, group, base

    def __len__(self):
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)

    def __contains__(self, name):
        return name in self._keys

    def __getitem__(self, name):
        if name == "id":
            return self.source["id"]
        if name == "source":
            return self.source
        if name == "material":
            return self.source.get("material", {})
        if name == "triangles":
            return self.base[1]
        g, i = self.group, self.index
        if name == "vertices":
            end = g.vfirst[i + 1] if i + 1 < len(g.vfirst) else len(g.vertices)
            return g.vertices[g.vfirst[i] : end]
        if name == "key":
            return (self.base[0], g.transforms[i].tobytes())
        if name == "_digest":
            return g.digests[i].tobytes()
        raise KeyError(name)


class _Records:
    """Construct only the descriptors actually touched by a caller."""

    def __init__(self, rows, group, base):
        self.rows, self.group, self.base = rows, group, base
        self.edits = {}

    def copy(self):
        clone = _Records(self.rows, self.group, self.base)
        clone.edits = self.edits.copy()
        return clone

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        if i in self.edits:
            return self.edits[i]
        return _Instance(self.rows[i], i, self.group, self.base)

    def __setitem__(self, i, mesh):
        self.edits[i] = mesh


def instances(scene, cache, memory_mb, check):
    """Vectorize one shared asset with independent translations in bounded chunks.

    Matrix, visibility and hierarchy semantics stay with the general compiler.
    The mapped and first-writer representations have identical local references.
    """
    objects = scene["objects"]
    n = len(objects)
    if n < 256 or "observation_id" in scene:
        return None
    name = objects[0].get("asset")
    if name is None or any(
        o.get("asset") != name
        or o.get("group")
        or o.get("hidden")
        or "parent" in o
        or "matrix" in o
        for o in objects
    ):
        return None
    check()
    src = scene["assets"][name]
    vertices, faces = geometry(src)
    nv, nf = len(vertices), len(faces)
    if n * (320 * nf + 96 * nv + 1024) > memory_mb * 1_000_000:
        raise MemoryError("prepared geometry budget exceeded")
    vertices.flags.writeable = faces.flags.writeable = False
    uid = source_key(src)
    cache[uid] = (src, vertices, faces)
    layout = np.zeros(n, dtype=_LAYOUT)
    layout["vertices"] = nv
    layout["faces"] = nf
    layout["dtype"] = faces.dtype.str
    group = Packed.__new__(Packed)
    group.layout = layout
    group.transforms = layout["matrix"].reshape(-1, 1).view("<f8").reshape(-1, 4, 4)
    group.digests = np.empty(n, dtype="V32")
    group.counts = np.full(n, nf, dtype=np.int64)
    group.first = np.arange(n, dtype=np.int64) * nf
    group.ends = group.first + nf
    group.vfirst = np.arange(n, dtype=np.int64) * nv
    group.vertices = np.empty((n * nv, 3), dtype="<f8")
    group.indices = np.empty((n * nf, 3), dtype="<i8")
    local = faces.astype("<i8", copy=False)
    meshes = Meshes()
    meshes._packed = group
    base = uid, faces
    step = min(8192, max(1, 262144 // max(nv, nf)))
    for start in range(0, n, step):
        check()
        batch = objects[start : start + step]
        end = start + len(batch)
        offsets = np.asarray([o.get("translate", (0, 0, 0)) for o in batch], float)
        if offsets.shape != (len(batch), 3) or not np.isfinite(offsets).all():
            raise ValueError("translate requires finite XYZ")
        matrices = group.transforms[start:end]
        matrices[:] = np.eye(4)
        matrices[:, :3, 3] += offsets
        world = group.vertices[start * nv : end * nv].reshape(-1, nv, 3)
        np.add(vertices, matrices[:, None, :3, 3], out=world)
        # Preserve signed zeros on identity rows exactly like compile_scene.
        world[~offsets.any(axis=1)] = vertices
        group.indices[start * nf : end * nf].reshape(-1, nf, 3)[:] = (
            local + group.vfirst[start:end, None, None]
        )
        for i, (obj, v) in enumerate(zip(batch, world), start):
            if not isinstance(obj.get("id"), str) or not obj["id"]:
                raise ValueError("expected unique nonempty string ids")
            group.digests[i] = identity.update(hashlib.sha256(), obj, v, faces).digest()
            meshes.append(_Instance(obj, i, group, base))
    layout.flags.writeable = group.transforms.flags.writeable = (
        group.digests.flags.writeable
    ) = False
    group.vertices.flags.writeable = group.indices.flags.writeable = False
    meshes.leaf_blocks = [group.digests[i : i + 1024] for i in range(0, n, 1024)]
    meshes.bounds = group.bounds()
    meshes.finish(None)
    if len(meshes.by_id) != n:
        raise ValueError("expected unique nonempty string ids")
    return meshes


def read(root, sid, scene, cache):
    """Reconstruct lightweight records over mapped buffers. A miss is harmless."""
    path, key = _location(root, sid)
    if not path.exists():
        return None, "absent"
    try:
        group, layout = _buffers(path, key)
    except (OSError, ValueError):
        return None, "invalid"
    meshes = Meshes()
    meshes._packed = group
    rows = scene["objects"]
    indexed = isinstance(rows, catalog.Objects)
    visible = (
        [rows[0]]
        if indexed
        else (o for o in rows if not o.get("hidden") and not o.get("group"))
    )
    group.transforms = layout["matrix"].reshape(-1, 1).view("<f8").reshape(-1, 4, 4)
    bases = {}
    assets = {name: source_key(src) for name, src in scene.get("assets", {}).items()}
    for i, o in enumerate(visible):
        if i >= len(layout):
            raise ValueError("invalid prepared object count")
        uid = assets[o["asset"]] if "asset" in o else source_key(o)
        base = bases.get(uid)
        if base is None:
            src = scene["assets"][o["asset"]] if "asset" in o else o
            if uid not in cache:
                dtype = np.dtype(layout["dtype"][i].decode("ascii"))
                if dtype.kind not in "ui":
                    raise ValueError("invalid prepared index dtype")
                a = group.vfirst[i]
                local = (group.indices[group.first[i] : group.ends[i]] - a).astype(
                    dtype, copy=False
                )
                local.flags.writeable = False
                cache[uid] = (src, None, local)
            bases[uid] = base = uid, cache[uid][2]
        if indexed:
            meshes.items = _Records(rows, group, base)
            meshes.catalog = rows
            meshes.summary_index = rows.lookup
            meshes.positions = {name: j for j, name in enumerate(rows.names)}
            meshes.layout = meshes.positions, {}
            meshes.triangle_count = len(group.indices)
            meshes.vertex_count = group.vertex_count
            meshes.geometry_key = object()
            meshes.opaque = True
            meshes.has_faces = meshes.texture = False
            meshes.palette = (
                np.broadcast_to([0.28, 0.48, 0.68], (len(rows), 3)),
                np.broadcast_to(0.0, len(rows)),
            )
        else:
            meshes.append(_Instance(o, i, group, base))
    if len(meshes) != len(layout):
        raise ValueError("invalid prepared object count")
    if len(meshes) >= 256:
        # The first geometry hash can read whole blocks from shared pages. Each
        # subsequent revision invalidates only blocks overlapping its changes.
        meshes.leaf_blocks = [
            group.digests[i : i + 1024] for i in range(0, len(meshes), 1024)
        ]
    meshes.bounds = group.bounds()
    return (meshes if indexed else meshes.finish(None)), "mmap"


def prepare(session, q):
    if not session.scene_id:
        raise ValueError("prepare requires an immutable shared scene")
    start = time.perf_counter()

    def check():
        if time.perf_counter() - start > q.get("timeout", 120):
            raise TimeoutError("preparation timed out")
        if "cancel" in q and Path(q["cancel"]).exists():
            raise InterruptedError("cancelled")

    path, key = _location(session.store_root, session.scene_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock(path.with_suffix(".lock"), check):
        check()
        meshes = session._compile(prepare=(q.get("memory_mb", 1024), check))
        cost = (
            meshes.triangle_count * 320 + len(meshes) * 1024 + meshes.vertex_count * 96
        )
        if cost > q.get("memory_mb", 1024) * 1_000_000:
            raise MemoryError("prepared geometry budget exceeded")
        identity = session._identity(meshes)
        created = False
        if session._prepared != "mmap":
            try:
                _buffers(path, key)
            except (OSError, ValueError):
                created = True
            # First leave the exception scope so Windows releases the invalid map.
            if created:
                store.atomic_file(path, lambda f: _write(f, key, meshes, check))
                _buffers(path, key)
        table = path.with_suffix(".rows")
        rows = session.scene["objects"]
        indexed = isinstance(rows, catalog.Objects)
        if not indexed and len(rows) >= 4096:
            manifest = session.store_root / "scenes" / (session.scene_id + ".json")
            if (
                catalog.open_scene(
                    session.store_root, session.scene_id, manifest, header_only=True
                )
                is None
            ):
                indexed = catalog.write(table, key, manifest, rows, check)
            else:
                indexed = True
    spatial = None
    if q.get("spatial"):
        from .spatial import prepare as build

        _, spatial = build(session, meshes, q, check)
    return dict(
        scene_id=session.scene_id,
        codec_id=codec_id(),
        cache_key=key.hex(),
        source=session._prepared,
        geometry_id=identity,
        objects=len(meshes),
        triangles=meshes.triangle_count,
        bytes=path.stat().st_size,
        record_bytes=table.stat().st_size if indexed else 0,
        created=created,
        spatial=spatial,
        seconds=round(time.perf_counter() - start, 6),
    )
