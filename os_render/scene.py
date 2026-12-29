"""Canonical millimetre geometry and camera conventions."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import trimesh as tm

from .sparse import gather


def unit(v):
    n = np.linalg.norm(v)
    if not n > 0:
        raise ValueError("zero direction or parallel up")
    return np.asarray(v) / n


def load(source, *, defer_motion=False):
    if isinstance(source, dict):
        data = source
    else:
        path = Path(source).resolve()
        if path.suffix.lower() in (".obj", ".stl", ".ply", ".glb", ".gltf"):
            scene = tm.load_scene(path, process=False)
            return {
                "objects": [
                    dict(
                        id=str(k),
                        vertices=m.vertices.tolist(),
                        triangles=m.faces.tolist(),
                    )
                    for k, m in enumerate(scene.dump())
                ]
            }
        if path.name.lower() == "scene.json" and path.parent.name.isdecimal():
            from .replies import check_frame

            check_frame(path.parent, snapshot=True)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        from . import timeline

        if data.get("schema") == timeline.REFERENCE:
            return timeline.read(path, data, defer_motion=defer_motion)
    if data.get("schema") == "os-mech/observation/1":
        from .mech import adapt

        return adapt(data)
    if (
        data.get("schema", "os-render/1") != "os-render/1"
        or data.get("units", "mm") != "mm"
    ):
        raise ValueError("expected os-render/1 in mm")
    return data


_ARRAYS = ("vertices", "triangles")


def mesh_key(o):
    """Describe each source separately so a patch can keep one array mapped."""
    paths = o.get("mesh_npy", {})
    if (
        not isinstance(paths, dict)
        or set(paths) - set(_ARRAYS)
        or any((k in paths) == (k in o) for k in _ARRAYS)
    ):
        raise ValueError(
            "specify vertices and triangles exactly once, inline or as mesh_npy"
        )
    return tuple(
        ("file", str(paths[k])) if k in paths else ("array", id(o[k])) for k in _ARRAYS
    )


def patch_object(o, patch, assets):
    """Replace the edited geometry source without an older source masking it."""
    result = dict(o)
    kinds = {
        "asset",
        "height",
        "sphere",
        "box",
        "curve",
        "points",
        "segments",
        "vectors",
    }
    array_edit = set(patch) & {"vertices", "triangles", "mesh_npy"}
    selectors = set(patch) & kinds
    source = assets[o["asset"]] if "asset" in o else o
    if (
        selectors
        and array_edit
        or len(selectors) > 1
        and not selectors <= {"segments", "vectors"}
    ):
        raise ValueError("conflicting patch geometry")
    # A new index buffer has no implicit correspondence to old CAD faces.
    if (
        selectors
        or "triangles" in patch
        or (
            isinstance(patch.get("mesh_npy"), dict) and "triangles" in patch["mesh_npy"]
        )
    ):
        result.pop("triangle_faces", None)
        result.pop("faces", None)
    if array_edit or selectors:
        # Keep ancillary parameters only for edits to the current primitive.
        for k in (*_GEOMETRY_KEYS, "asset"):
            result.pop(k, None)
        if array_edit:
            paths = dict(source.get("mesh_npy", {}))
            supplied = patch.get("mesh_npy", {})
            if not isinstance(supplied, dict) or set(supplied) & set(patch):
                raise ValueError("conflicting mesh_npy inputs")
            for k in _ARRAYS:
                if k in patch:
                    paths.pop(k, None)
                elif k not in supplied and k in source:
                    result[k] = source[k]
            paths.update(supplied)
            patch = {k: v for k, v in patch.items() if k != "mesh_npy"}
            if paths:
                result["mesh_npy"] = paths
            mesh_key({**result, **patch})
        else:
            if "radius" in source and "asset" not in selectors:
                result["radius"] = source["radius"]
            if selectors <= {"segments", "vectors"}:
                result.update(
                    {k: source[k] for k in ("segments", "vectors") if k in source}
                )
    elif "radius" in patch and "asset" in o:
        result.pop("asset")
        result.update({k: source[k] for k in _GEOMETRY_KEYS if k in source})
    result.update(patch)
    return result


def geometry(o):
    if "vertices" in o or "mesh_npy" in o or "triangles" in o:
        mesh_key(o)
        paths = o.get("mesh_npy", {})
        v, f = (
            np.load(paths[k], mmap_mode="r", allow_pickle=False)
            if k in paths
            else np.asarray(o[k], float if k == "vertices" else None)
            for k in _ARRAYS
        )
        if v.dtype != np.float64:
            raise ValueError("mesh_npy vertices require float64")
        if (
            f.dtype.kind not in "iu"
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.min() < 0
            or f.max() >= len(v)
        ):
            raise ValueError("triangle indices out of range")
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError("invalid vertices")
        return v, f
    r = o.get("radius", 0.1)
    if "box" in o:
        m = tm.creation.box(o["box"])
    elif "sphere" in o:
        m = tm.creation.icosphere(radius=o["sphere"])
    elif "height" in o:
        m = tm.creation.cylinder(radius=r, height=o["height"], sections=64)
    elif "points" in o:
        m = tm.util.concatenate(
            [
                tm.creation.icosphere(subdivisions=1, radius=r).apply_translation(p)
                for p in o["points"]
            ]
        )
    else:
        seg = o.get("segments", [])
        if "curve" in o:
            seg = list(zip(o["curve"], o["curve"][1:]))
        pieces = [tm.creation.cylinder(radius=r, segment=s, sections=8) for s in seg]
        for p, d in o.get("vectors", []):
            end = np.add(p, d)
            pieces.append(tm.creation.cylinder(radius=r, segment=[p, end]))
            mat = tm.geometry.align_vectors([0, 0, 1], unit(d))
            mat[:3, 3] = end
            pieces.append(tm.creation.cone(3 * r, 6 * r, transform=mat))
        if not pieces:
            raise ValueError("unknown or empty geometry")
        m = tm.util.concatenate(pieces)
    return np.asarray(m.vertices), np.asarray(m.faces)


class Packed:
    """Contiguous buffers shared by CPU projection and GPU upload."""

    def __init__(self, meshes):
        counts = np.fromiter(
            (len(m["triangles"]) for m in meshes), np.int64, len(meshes)
        )
        self.ends = counts.cumsum()
        self.first = self.ends - counts
        self.counts = counts
        if len(meshes) == 1:
            self.vfirst = np.zeros(1, dtype=np.int64)
            self.vertices = meshes[0]["vertices"]
            self.indices = meshes[0]["triangles"]
        else:
            self.vertices = np.concatenate([m["vertices"] for m in meshes])
            offsets = np.cumsum([0] + [len(m["vertices"]) for m in meshes[:-1]])
            indices = np.concatenate([m["triangles"] for m in meshes]).astype(
                np.int64, copy=False
            )
            self.vfirst = offsets
            indices += np.repeat(offsets, counts)[:, None]
            self.indices = indices
        self.vertices.flags.writeable = False
        self.indices.flags.writeable = False

    cluster_size = 32

    def clusters(self):
        if not hasattr(self, "boxes"):
            offsets = self.vfirst[:: self.cluster_size]
            self.boxes = np.stack(
                [
                    np.minimum.reduceat(self.vertices, offsets, axis=0),
                    np.maximum.reduceat(self.vertices, offsets, axis=0),
                ],
                axis=1,
            )
            self.boxes.flags.writeable = False
        return self.boxes

    # A pose-only revision shares the immutable base. Sparse updates have
    # whole-object boundaries. Only consumers asking for a full contiguous
    # buffer trigger materialization; local rays and GPU patches gather rows.
    _edits = None
    _rows = None

    @property
    def vertex_count(self):
        return len(self._data)

    @property
    def vertices(self):
        if self._edits:
            result = self._data.copy()
            for start, verts in self._edits.items():
                result[start : start + len(verts)] = verts
            result.flags.writeable = False
            self.vertices = result
        return self._data

    @vertices.setter
    def vertices(self, array):
        self._data = array
        self._edits = self._rows = None

    def _updates(self):
        if self._rows is None:
            keys = sorted(self._edits)
            rows = [self._edits[k] for k in keys]
            ids = np.concatenate(
                [
                    np.arange(start, start + len(v), dtype=np.int64)
                    for start, v in zip(keys, rows)
                ]
            )
            self._rows = ids, np.concatenate(rows)
        return self._rows

    def take(self, indices):
        if not self._edits:
            return self._data[indices]
        return gather(self._data, indices, *self._updates())

    def interval(self, start, stop):
        out = self._data[start:stop]
        if self._edits:
            ids, data = self._updates()
            lo, hi = ids.searchsorted([start, stop])
            if lo != hi:
                out = out.copy()
                out[ids[lo:hi] - start] = data[lo:hi]
                out.flags.writeable = False
        return out

    def moved(self, meshes, changed):
        other = Packed.__new__(Packed)
        other.counts, other.ends, other.first = self.counts, self.ends, self.first
        other.vfirst = self.vfirst
        other.indices = self.indices
        other.vertices = self._data
        other._edits = dict(self._edits or {})
        for i in changed:
            other._edits[int(self.vfirst[i])] = meshes[i]["vertices"]
        changed_blocks = {i // self.cluster_size for i in changed}
        # Keep auxiliary gather tables bounded, even when a long timeline
        # moves a different set of parts on every frame.
        if (
            len(meshes) < 256
            or len(other._edits) > 2048
            or sum(map(len, other._edits.values())) > 65536
            or len(changed_blocks) * 4
            > (len(meshes) + self.cluster_size - 1) // self.cluster_size
        ):
            _ = other.vertices
            return other
        other.boxes = self.clusters().copy()
        for block in changed_blocks:
            i = block * self.cluster_size
            end = i + self.cluster_size
            stop = self.vfirst[end] if end < len(self.vfirst) else self.vertex_count
            v = other.interval(self.vfirst[i], stop)
            other.boxes[block] = v.min(axis=0), v.max(axis=0)
        other.boxes.flags.writeable = False
        return other

    def bounds(self):
        if hasattr(self, "boxes"):
            return self.boxes[:, 0].min(axis=0), self.boxes[:, 1].max(axis=0)
        return np.array([v.min() for v in self.vertices.T]), np.array(
            [v.max() for v in self.vertices.T]
        )

    def local(self, t):
        obj = np.searchsorted(self.ends, t, side="right")
        return obj, t - self.first[obj]


class _ById(Mapping):
    """A revision-local view over stable object slots, without a reference cycle."""

    def __init__(self, meshes):
        self.meshes = meshes

    def __getitem__(self, key):
        return self.meshes[self.meshes.positions[key]]

    def __iter__(self):
        return iter(self.meshes.positions)

    def __len__(self):
        return len(self.meshes.positions)


# One transform edit must not force a full material scan of a large scene.
STUDIO_ROWS = 4096


class Meshes(Sequence):
    """Immutable over one revision. Derived geometry is lazy and never sent on IPC."""

    _packed = None
    bounds = None
    moved = ()
    edited = ()

    def __init__(self, items=()):
        self.items = list(items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, key):
        return self.items[key]

    def __iter__(self):
        return iter(self.items)

    def __add__(self, other):
        return list(self) + other

    def __radd__(self, other):
        return other + list(self)

    def append(self, item):
        self.items.append(item)

    @property
    def by_id(self):
        return _ById(self)

    def finish(self, previous):
        self.positions = {m["id"]: i for i, m in enumerate(self)}
        # Only identity within one Session lineage is relevant for this token.
        # Content identity for export and other processes is hashed separately.
        self.geometry_key = object()
        if self._packed is not None:
            self.triangle_count = len(self._packed.indices)
            self.vertex_count = self._packed.vertex_count
        else:
            self.triangle_count = sum(len(m["triangles"]) for m in self)
            self.vertex_count = sum(len(m["vertices"]) for m in self)
        self.opaque = all(
            m["material"].get("kind") != "glass" and m["material"].get("alpha", 1) == 1
            for m in self
        )
        self.texture = any("texture" in m["material"] for m in self)
        self.has_faces = any("triangle_faces" in m["source"] for m in self)
        if self.has_faces:
            for m in self:
                if "triangle_faces" not in m["source"]:
                    continue
                if previous is not None and previous.by_id.get(m["id"]) is m:
                    continue
                ids = np.asarray(m["source"]["triangle_faces"])
                if (
                    ids.shape != (len(m["triangles"]),)
                    or ids.dtype.kind not in "iu"
                    or int(ids.min()) < -1
                    or int(ids.max()) >= 2**63
                ):
                    raise ValueError(
                        f"triangle_faces of {m['id']} requires one integer per triangle (-1 for unknown)"
                    )
        if previous is not None and len(previous) == len(self):
            self.edited = tuple(
                i for i, (a, b) in enumerate(zip(previous, self)) if a is not b
            )
            changes = tuple(
                i for i in self.edited if previous[i]["key"] != self[i]["key"]
            )
            if not changes:
                self.geometry_key = previous.geometry_key
                self._packed = previous._packed
                self.bounds = previous.bounds
                if not self.has_faces and not previous.has_faces:
                    self.primary = getattr(previous, "primary", None)
            elif (
                previous._packed is not None
                and len(self) >= 8
                and len(changes) * 4 <= len(self)
                and all(previous[i]["key"][0] == self[i]["key"][0] for i in changes)
            ):
                self.moved = changes
                self._packed = previous._packed.moved(self, changes)
                self.bounds = self._packed.bounds()
            if all(self[i]["material"] == previous[i]["material"] for i in self.edited):
                self.palette = getattr(previous, "palette", None)
            if all(
                all(
                    self[i]["source"].get(k) == previous[i]["source"].get(k)
                    for k in ("id", "instance", "instance_path", "design_id")
                )
                for i in self.edited
            ):
                self.summary = getattr(previous, "summary", None)
        return self

    def motion(self, scene, patch):
        """Find a small affected subtree without rebuilding the entire ID map."""
        if (
            self._packed is None
            or len(self) < 256
            or not patch
            or len(patch) * 4 > len(self)
            or any(set(change) - {"matrix", "translate"} for change in patch.values())
        ):
            return None
        if not hasattr(self, "layout"):
            slots = self.positions if len(scene["objects"]) == len(self) else {}
            children = {}
            for i, obj in enumerate(scene["objects"]):
                if slots is not self.positions:
                    slots[obj["id"]] = i
                if "parent" in obj:
                    children.setdefault(obj["parent"], []).append(obj["id"])
            self.layout = slots, children
        slots, children = self.layout
        pending = list(patch)
        affected = set()
        while pending:
            name = pending.pop()
            if name not in slots:
                raise ValueError(f"unknown ids: {name}")
            if name in affected:
                continue
            affected.add(name)
            if len(affected) * 4 > len(self):
                return None
            pending.extend(children.get(name, ()))
        edits = tuple(
            sorted(self.positions[k] for k in affected if k in self.positions)
        )
        if not edits:
            return None
        return edits

    def revise(self, indices, changes):
        """Reuse the ID map and unchanged geometry. Topology is fixed."""
        result = Meshes()
        result.items = self.items.copy()
        moved = []
        for i, mesh in zip(indices, changes, strict=True):
            prior = self[i]["key"]
            if self[i]["id"] != mesh["id"] or prior[0] != mesh["key"][0]:
                raise ValueError("unexpected topology change in transform update")
            if prior != mesh["key"]:
                moved.append(i)
            result.items[i] = mesh
        result.edited = indices
        result.moved = tuple(moved)
        result.geometry_key = object() if moved else self.geometry_key
        for name in (
            "vertex_count",
            "triangle_count",
            "opaque",
            "texture",
            "has_faces",
            "layout",
            "positions",
            "palette",
            "summary",
            "encoded_summary",
            "summary_index",
            "catalog",
        ):
            if hasattr(self, name):
                setattr(result, name, getattr(self, name))
        if moved:
            result._packed = self._packed.moved(result, moved)
            result.bounds = result._packed.bounds()
        else:
            result._packed = self._packed
            result.bounds = self.bounds
        if hasattr(self, "studio_blocks"):
            result.studio_blocks = self.studio_blocks.copy()
            for i in indices:
                result.studio_blocks[i // STUDIO_ROWS] = None
        if hasattr(self, "leaf_blocks"):
            result.leaf_blocks = self.leaf_blocks.copy()
            if hasattr(self, "digest_states"):
                # Each state covers a prefix ending immediately before a
                # 16K-object interval. Keep only prefixes unaffected by edits.
                result.digest_states = self.digest_states[: 1 + min(indices) // 16384]
            for i in indices:
                result.leaf_blocks[i // 1024] = None
        return result

    def packed(self):
        if self._packed is None:
            self._packed = Packed(self)
        return self._packed


def packed(meshes):
    return meshes.packed() if isinstance(meshes, Meshes) else Packed(meshes)


def _bounds(meshes):
    if isinstance(meshes, Meshes) and meshes.bounds is not None:
        return meshes.bounds
    if isinstance(meshes, Meshes) and len(meshes) >= 256:
        meshes.bounds = meshes.packed().bounds()
        return meshes.bounds
    lo = np.min([m["vertices"].min(0) for m in meshes], 0)
    hi = np.max([m["vertices"].max(0) for m in meshes], 0)
    if isinstance(meshes, Meshes):
        meshes.bounds = (lo, hi)
    return lo, hi


_GEOMETRY_KEYS = (
    "vertices",
    "triangles",
    "mesh_npy",
    "box",
    "sphere",
    "radius",
    "height",
    "curve",
    "segments",
    "vectors",
    "points",
    "segments_npy",
)


def source_key(src):
    # Instances and identical procedural solids may share local-space buffers.
    if "vertices" not in src and "mesh_npy" not in src:
        if "box" in src:
            return ("box", tuple(src["box"]))
        if "sphere" in src:
            return ("sphere", src["sphere"])
        if "height" in src:
            return ("cylinder", src["height"], src.get("radius", 0.1))
    return id(src)


def compile_scene(scene, cache, previous=None, motion=None):
    if motion is None:
        objects = {o["id"]: o for o in scene["objects"]}
        if len(objects) != len(scene["objects"]) or not all(
            isinstance(k, str) and k for k in objects
        ):
            raise ValueError("expected unique nonempty string ids")
        selected = objects
    else:
        slots = previous.layout[0]
        selected = [previous[i]["id"] for i in motion]
        objects = {}
        for name in selected:
            while name not in objects:
                obj = objects[name] = scene["objects"][slots[name]]
                if "parent" not in obj:
                    break
                name = obj["parent"]
    transforms = {}
    identity = np.eye(4)
    unit_key = identity.tobytes()

    def frame(k, stack=()):
        if k in stack:
            raise ValueError("parent cycle")
        if k in transforms:
            return transforms[k]
        o = objects[k]
        if "matrix" in o:
            a = np.array(o["matrix"], float)
            if (
                a.shape != (4, 4)
                or not np.isfinite(a).all()
                or not np.allclose(a[3], [0, 0, 0, 1])
                or np.linalg.det(a[:3, :3]) <= 0
            ):
                raise ValueError("expected right handed affine 4x4")
        elif "translate" not in o and "parent" not in o:
            return identity
        else:
            a = identity.copy()
        if "translate" in o:
            delta = np.asarray(o["translate"], float)
            if delta.shape != (3,):
                raise ValueError("translate requires XYZ")
            a[:3, 3] += delta
        if "parent" in o:
            a = frame(o["parent"], stack + (k,)) @ a
        if not np.isfinite(a).all():
            raise ValueError("nonfinite transform")
        transforms[k] = a
        return a

    meshes = Meshes()
    old = {} if previous is None else previous.by_id
    for k in selected:
        o = objects[k]
        prior = old.get(k)
        if prior and prior["source"] is o and "parent" not in o:
            meshes.append(prior)
            continue
        a = frame(k)
        matrix = a.tobytes()
        if o.get("hidden") or o.get("group"):
            continue
        if "observation_id" in scene and matrix != unit_key:
            raise ValueError("locked observation")
        src = scene["assets"][o["asset"]] if "asset" in o else o
        key = source_key(src)
        if (
            prior
            and "asset" not in o
            and "asset" not in prior["source"]
            and all(prior["source"].get(name) is o.get(name) for name in _GEOMETRY_KEYS)
        ):
            key = prior["key"][0]
        if key not in cache or (
            cache[key][1] is None and not (prior and prior["key"] == (key, matrix))
        ):
            v, f = geometry(src)
            v.flags.writeable = False
            f.flags.writeable = False
            cache[key] = (src, v, f)
        _, v, f = cache[key]
        mesh_key = (key, matrix)
        if prior and prior["key"] == mesh_key:
            if prior["source"] is o:
                meshes.append(prior)
                continue
            world = prior["vertices"]
        elif matrix == unit_key:
            world = v
        elif "matrix" not in o and "parent" not in o:
            world = v + a[:3, 3]
        else:
            world = v @ a[:3, :3].T + a[:3, 3]
        world.flags.writeable = False
        meshes.append(
            dict(
                id=k,
                vertices=world,
                triangles=f,
                material=o.get("material", {}),
                key=mesh_key,
                source=o,
            )
        )
    if not meshes:
        raise ValueError("no visible geometry")
    if motion is not None:
        return previous.revise(motion, meshes)
    return meshes.finish(previous)


VIEWS = dict(
    iso=[1, -1.5, 1],
    front=[0, -1, 0],
    top=[0, 0, 1],
    side=[1, 0, 0],
    back=[0, 1, 0],
    left=[-1, 0, 0],
    bottom=[0, 0, -1],
)


def camera_axes(z, up):
    """Use identical roll normalization for cameras and fixed studio lights."""
    x = unit(np.cross(z, up))
    y = np.cross(x, z)
    if np.allclose(y, up, rtol=0, atol=1e-15):
        y = np.asarray(up)
    return x, y


def fit(meshes, w, h, params):
    if "focus" in params:
        if isinstance(meshes, Meshes):
            item = meshes.by_id.get(params["focus"])
            focus = [] if item is None else [item]
        else:
            focus = [m for m in meshes if params["focus"] == m["id"]]
        if not focus:
            raise ValueError("unknown focus")
    else:
        focus = meshes
    lo, hi = _bounds(focus)
    target = np.asarray(params.get("target", (hi + lo) / 2), float)
    d = max(np.linalg.norm(hi - lo), 1e-9)
    distance = d * 2
    if "focus" in params:
        whole = _bounds(meshes)
        distance += np.linalg.norm(
            np.maximum(abs(whole[0] - target), abs(whole[1] - target))
        )
    eye = np.asarray(
        params.get("eye", target + unit(VIEWS[params.get("view", "iso")]) * distance)
    )
    z = unit(target - eye)
    up = params.get("up", [0, 1, 0] if abs(z[2]) > 0.99 else [0, 0, 1])
    x, y = camera_axes(z, up)
    corners = tm.bounds.corners([lo, hi])
    q = (corners - target) @ np.array([x, y]).T
    span = float(
        params.get(
            "span",
            2.32
            * np.abs(q * [h / w, 1]).max()
            * (1.3 if params.get("perspective") else 1),
        )
    )
    if not np.isfinite(span) or not span > 0:
        raise ValueError("invalid camera span")
    return dict(
        eye=eye.tolist(),
        target=target.tolist(),
        up=y.tolist(),
        span=span,
        perspective=bool(params.get("perspective")),
    )


def project(camera, w, h, points):
    c = camera
    z = unit(np.subtract(c["target"], c["eye"]))
    x = unit(np.cross(z, c["up"]))
    v = (np.asarray(points) - c["eye"]) @ np.array([x, -np.cross(x, z), z]).T
    if np.any(v[..., 2] <= 0):
        raise ValueError("geometry behind eye, move camera back")
    v[..., :2] *= h / c["span"]
    if c["perspective"]:
        v[..., :2] *= np.linalg.norm(np.subtract(c["eye"], c["target"])) / v[..., 2:]
    v[..., :2] += [w / 2 - 0.5, h / 2 - 0.5]
    return v
