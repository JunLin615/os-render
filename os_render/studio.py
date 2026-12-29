"""Offline light transport. The renderer never supplies machine-vision IDs."""

import hashlib
import json
import weakref
from math import atan, degrees
from threading import Lock

import numpy as np

_LOCK = Lock()
# Fill, softbox radiance, edge light and rim radiance in relative scene units.
_PRESETS = {
    "product": (0.28, 8.0, 5.0, 10.0),
    "precision": (0.12, 6.0, 8.0, 14.0),
    "science": (0.56, 5.0, 3.0, 4.0),
}


def _rgb(value):
    return {"type": "rgb", "value": np.asarray(value).tolist()}


def _surface(mat):
    color = _rgb(mat.get("color", [0.55] * 3))
    kind = mat.get("kind", "diffuse")
    rough = float(mat.get("roughness", 0.01 if kind == "glass" else 0.23))
    if not 0 <= rough <= 1:
        raise ValueError("roughness must be in [0,1]")
    alpha = max(0.001, rough**2)
    if kind == "metal":
        return dict(
            type="roughconductor",
            material="none",
            distribution="ggx",
            alpha=alpha,
            specular_reflectance=color,
        )
    if kind == "plastic":
        return dict(
            type="roughplastic",
            alpha=alpha,
            diffuse_reflectance=color,
            int_ior=float(mat.get("ior", 1.49)),
        )
    if kind == "glass":
        params = dict(int_ior=float(mat.get("ior", 1.52)), specular_transmittance=color)
        if rough <= 0.02:
            return dict(type="dielectric", **params)
        return dict(type="roughdielectric", alpha=alpha, **params)
    if kind != "diffuse":
        raise ValueError("unsupported studio material: " + str(kind))
    return dict(type="twosided", nested=dict(type="diffuse", reflectance=color))


def _mesh(mi, item, center, span, smooth_angle=0):
    mat = item.get("material", {})
    props = mi.Properties("mesh")
    custom = bool(smooth_angle) and mat.get("smooth", True)
    props["face_normals"] = not (custom or mat.get("smooth", False))
    props["bsdf"] = mi.load_dict(_surface(mat), parallel=False)
    if mat.get("emission", 0) > 0:
        strength = np.asarray(mat.get("color", [1.0] * 3)) * mat["emission"]
        props["emitter"] = mi.load_dict(
            dict(type="area", radiance=_rgb(strength)), parallel=False
        )
    shape = mi.Mesh(props)
    verts = (np.asarray(item["vertices"], dtype=float) - center) / span
    indices = np.asarray(item["triangles"])
    if (
        indices.ndim != 2
        or indices.shape[1] != 3
        or indices.dtype.kind not in "ui"
        or indices.min() < 0
        or indices.max() >= len(verts)
    ):
        raise ValueError("invalid triangle indices")
    if verts.shape != (len(verts), 3) or not np.isfinite(verts).all():
        raise ValueError("invalid vertices")
    normals = mi.TensorXf()
    if custom:
        from .finish import creases

        verts, indices, shading = creases(verts, indices, smooth_angle)
        normals = mi.TensorXf(shading.astype(np.float32))
    shape.from_fields(
        mi.TensorXu(indices.astype(np.uint32)),
        mi.TensorXf(verts.astype(np.float32)),
        normals,
        mi.TensorXf(),
    )
    return shape


def light_frame(value):
    """Validate an explicit world-space frame for the studio lights."""
    if not isinstance(value, dict) or set(value) != {"eye", "target", "up", "span"}:
        raise ValueError("studio_rig needs exactly eye, target, up and span")

    def vec(name):
        v = value[name]
        if (
            not isinstance(v, (tuple, list))
            or len(v) != 3
            or any(type(x) not in (int, float) for x in v)
        ):
            raise ValueError(f"studio_rig.{name} must be a numeric 3-vector")
        try:
            a = np.asarray(v, dtype=float)
        except OverflowError as e:
            raise ValueError(f"studio_rig.{name} out of range") from e
        if not np.isfinite(a).all():
            raise ValueError(f"studio_rig.{name} must be finite")
        return a

    raw = value["span"]
    if type(raw) not in (int, float) or not 0 < raw < float("inf"):
        raise ValueError("studio_rig.span must be finite and positive")
    target = vec("target")
    up = vec("up")
    with np.errstate(all="ignore"):
        back = (vec("eye") - target) / raw
        norm = np.linalg.norm(back)
        roll = np.linalg.norm(np.cross(up, back))
    if not np.isfinite([norm, roll]).all() or min(norm, roll) < 1e-12:
        raise ValueError("studio_rig eye, target and up must form a finite frame")
    from .scene import camera_axes, unit

    _, corrected = camera_axes(unit(target - vec("eye")), up)
    return target, float(raw), back, corrected


def _partition(meshes, start, stop, check):
    """Retain row ranges and content fingerprints, never strong mesh references."""
    from .identity import leaf_digest
    from .scene import Meshes

    if hasattr(meshes, "catalog"):
        # The simple-asset catalog accepts only ID, asset, optional class
        # and translation. All material changes leave the compact layout.
        # Consume the same geometry/2 leaves as the general path directly.
        check()
        items = meshes.items
        leaves = items.group.digests[start:stop]
        if items.edits:
            leaves = leaves.copy()
            for row in range(start, stop):
                if row in items.edits:
                    leaves[row - start] = leaf_digest(items.edits[row])
        return (("{}", False, hashlib.sha256(leaves).digest(), range(start, stop)),)

    groups = {}
    revision = isinstance(meshes, Meshes)
    for i in range(start, stop):
        if i % 1024 == 0:
            check()
        mesh = meshes[i]
        material = mesh.get("material", {})
        name = json.dumps(material, sort_keys=True, allow_nan=False)
        if name not in groups:
            groups[name] = ([], hashlib.sha256(), material.get("emission", 0) > 0)
        rows, signature, _ = groups[name]
        if revision:
            signature.update(leaf_digest(mesh))
        rows.append(i)
    return tuple(
        (
            name,
            emits,
            signature.digest() if revision else object(),
            range(start, stop) if len(groups) == 1 else tuple(rows),
        )
        for name, (rows, signature, emits) in groups.items()
    )


def _material_groups(meshes, check):
    from .scene import STUDIO_ROWS, Meshes

    n = len(meshes)
    blocks = getattr(meshes, "studio_blocks", None)
    if blocks is None:
        blocks = [None] * ((n + STUDIO_ROWS - 1) // STUDIO_ROWS)
        if isinstance(meshes, Meshes):
            meshes.studio_blocks = blocks
    groups = {}
    rebuilt = 0
    for i, block in enumerate(blocks):
        if block is None:
            start = i * STUDIO_ROWS
            block = blocks[i] = _partition(
                meshes, start, min(n, start + STUDIO_ROWS), check
            )
            rebuilt += 1
        for name, emits, signature, rows in block:
            # Keep the number and order of emitters. Splitting one luminous
            # surface would change how an integrator samples the lights.
            key = (name, -1 if emits else i)
            groups.setdefault(key, []).append((signature, rows))
    return {
        (key, tuple(sig for sig, _ in chunks)): tuple(rows for _, rows in chunks)
        for key, chunks in groups.items()
    }, rebuilt


def _combine(meshes, rows):
    from .scene import packed

    if len(rows) == 1 and isinstance(rows[0], range):
        start, stop = rows[0].start, rows[0].stop
        buffers = packed(meshes)
        # Copy only the changed interval when a packed view has sparse edits.
        first = int(buffers.vfirst[start])
        end = int(buffers.vfirst[stop]) if stop < len(meshes) else buffers.vertex_count
        vertices = buffers.interval(first, end)
        triangles = buffers.indices[
            int(buffers.first[start]) : int(buffers.ends[stop - 1])
        ]
        if first:
            triangles = triangles - first
    else:
        data = packed([meshes[i] for part in rows for i in part])
        vertices, triangles = data.vertices, data.indices
    return dict(
        vertices=vertices,
        triangles=triangles,
        material=meshes[rows[0][0]].get("material", {}),
    )


def _shapes(mi, meshes, center, span, smooth, old, check):
    """Reuse identical group content and release stale native data before uploading."""
    wanted, scanned = _material_groups(meshes, check)
    for k in list(old):
        if k not in wanted:
            del old[k]
    shapes = {}
    reused = 0
    for key, rows in wanted.items():
        check()
        if key in old:
            shapes[key] = old[key]
            reused += 1
        else:
            shapes[key] = _mesh(mi, _combine(meshes, rows), center, span, smooth)
    return shapes, reused, scanned


def _rig(camera, settings):
    if "studio_rig" in settings:
        center, span, eye, up = light_frame(settings["studio_rig"])
    else:
        center = np.asarray(camera["target"], dtype=float)
        span = float(camera["span"])
        eye = (np.asarray(camera["eye"], dtype=float) - center) / span
        up = np.asarray(camera["up"], dtype=float)
    back = eye / np.linalg.norm(eye)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    return center, span, back, right


def _scene_keys(variant, rig, settings):
    center, span, back, right = rig
    space = (variant, tuple(center), span, settings.get("smooth_angle", 0))
    key = (
        (tuple(back), tuple(right)),
        settings.get("max_depth", 16),
        settings.get("preset", "product"),
    )
    return space, key


def incremental_mb(meshes, cache, plan, camera, settings):
    """Credit resident geometry only for a provably identical live CUDA scene."""
    full = plan["gpu_base_estimate_mb"]
    owner = cache.get("owner")
    if "scene" not in cache or owner is None or owner() is not meshes:
        return full
    space, key = _scene_keys("cuda_ad_rgb", _rig(camera, settings), settings)
    if space != cache["space"] or key != cache["key"]:
        return full
    # Keep the runtime reserve. The scheduler still charges tile scratch,
    # and the caller's explicit limit still applies to the entire scene.
    return min(full, 320)


def _compile(mi, scene, meshes, rig, settings, check):
    from .scene import Meshes

    cache = settings.get("_cache", {})
    center, span, _, _ = rig
    smooth = settings.get("smooth_angle", 0)
    space, key = _scene_keys(mi.variant(), rig, settings)
    scanned = 0
    compatible = space == cache.get("space")
    owner = cache.get("owner")
    same = compatible and owner is not None and owner() is meshes
    full = same and cache.get("key") == key and "scene" in cache
    if full:
        shapes = cache["groups"]
        used = len(shapes)
    else:
        # Native scenes own emitters, acceleration state and references to
        # shapes. Never expose a partial rebuild as the next cache entry.
        old = cache["groups"] if compatible else {}
        cache.clear()
        if same:
            shapes = old
            used = len(shapes)
        else:
            shapes, used, scanned = _shapes(
                mi, meshes, center, span, smooth, old, check
            )
        for i, shape in enumerate(shapes.values()):
            scene[f"shape{i}"] = shape
        check()
        compiled = mi.load_dict(scene, parallel=False)
        cache.update(
            owner=weakref.ref(meshes) if isinstance(meshes, Meshes) else None,
            key=key,
            space=space,
            scene=compiled,
            groups=shapes,
        )
    settings["_reused"] = full
    settings["_schedule"].update(
        geometry_blocks_scanned=scanned,
        shape_groups=len(shapes),
        shape_groups_reused=used,
        shape_groups_built=len(shapes) - used,
        scene_cache=(
            "compiled"
            if full
            else "geometry"
            if used == len(shapes)
            else "partial"
            if used
            else "cold"
        ),
    )
    return cache["scene"]


def _frame(mi, meshes, camera, width, height, settings):
    transform = mi.ScalarTransform4f
    target = np.asarray(camera["target"], dtype=float)
    extent = float(camera["span"])
    if not np.isfinite(extent) or not extent > 0:
        raise ValueError("span must be positive")
    position = np.asarray(camera["eye"], dtype=float)
    offset = (position - target) / extent
    up = np.asarray(camera["up"], dtype=float)
    if (
        not np.isfinite([offset, up]).all()
        or np.linalg.norm(np.cross(offset, up)) < 1e-12
    ):
        raise ValueError("camera eye, target and up must form a finite frame")
    # The default rig follows the camera. A fixed rig keeps normalization,
    # light size and placement unchanged during pans, zooms and orbits.
    fixed = "studio_rig" in settings
    rig = _rig(camera, settings)
    center, span, back, right = rig
    ratio = extent / span
    eye = (position - center) / span
    focus = (target - center) / span
    if not np.isfinite([eye, focus]).all() or not 1e-12 <= ratio <= 1e12:
        raise ValueError("incompatible camera and studio_rig scales")
    view = transform.look_at(origin=eye, target=focus, up=up)
    sensor = dict(
        near_clip=1e-6 * ratio,
        far_clip=1e6 * ratio,
        film=dict(type="hdrfilm", width=width, height=height, rfilter=dict(type="box")),
    )
    if camera.get("perspective", False):
        sensor.update(
            type="perspective",
            to_world=view,
            fov_axis="y",
            fov=degrees(2 * atan(0.5 / np.linalg.norm(offset))),
        )
    else:
        sensor.update(
            type="orthographic",
            to_world=view @ transform.scale(ratio * width / (2 * height)),
        )
    preset = settings.get("preset", "product")
    if preset not in _PRESETS:
        raise ValueError("preset must be product, precision or science")
    fill, key, side, rim = _PRESETS[preset]
    scene = dict(
        type="scene",
        env=dict(type="constant", radiance=fill),
        integrator=dict(type="path", max_depth=int(settings.get("max_depth", 16))),
    )
    vertical = np.cross(back, right)
    for i, (x, y, z, w, h, power, tint) in enumerate(
        [
            (-1.3, 1.7, 1.0, 1.2, 0.8, key, [1.0, 0.94, 0.86]),
            (1.6, 0.1, 0.5, 0.21, 1.0, side, [0.75, 0.88, 1.0]),
            (0.3, 1.2, -1.4, 1.0, 0.24, rim, [0.8, 0.91, 1.0]),
        ]
    ):
        pos = x * right + y * vertical + z * back
        aim = transform.look_at(origin=pos, target=[0, 0, 0], up=vertical)
        scene[f"light{i}"] = dict(
            type="rectangle",
            to_world=aim @ transform.scale([w, h, 1]),
            emitter=dict(type="area", radiance=_rgb(power * np.asarray(tint))),
        )

    from .checkpoint import Progress, schedule

    seed = settings.get("seed", 0)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be uint32")
    limit = settings.get("_gpu_limit", 4096) if settings["_actual"] == "cuda" else None
    settings["_schedule"] = schedule(
        settings, width, height, settings.get("_gpu_base", 320), limit
    )
    progress = Progress(settings, camera, width, height, mi.variant())
    check = settings.get("_check", lambda: None)
    settings["_reused"] = False
    progress.plan["lighting"] = "fixed" if fixed else "camera"
    with progress.exclusive():
        progress.restore(check)
        if min(progress.done) == progress.passes:
            progress.plan.update(
                scene_cache="checkpoint",
                geometry_blocks_scanned=0,
                shape_groups_built=0,
                shape_groups_reused=0,
            )
            return progress.mean
        compiled = _compile(
            mi,
            scene,
            meshes,
            rig,
            settings,
            check,
        )
        for k in range(min(progress.done) + 1, progress.passes + 1):
            count = progress.samples(k) - progress.samples(k - 1)
            for i, (x, y, tw, th) in enumerate(progress.tiles):
                if progress.done[i] >= k:
                    continue
                check()
                film = dict(
                    sensor["film"],
                    crop_width=tw,
                    crop_height=th,
                    crop_offset_x=x,
                    crop_offset_y=y,
                )
                tile_sensor = mi.load_dict(dict(sensor, film=film), parallel=False)
                stream = (progress.seed + i * progress.passes + k - 1) % 2**32
                result = mi.render(compiled, sensor=tile_sensor, seed=stream, spp=count)
                progress.advance(i, k, np.asarray(result))
                del result, tile_sensor
                check()
            if settings.get("on_pass") is not None and max(progress.done) == k:
                settings["on_pass"](progress.samples(k), progress.mean.copy())
    return progress.mean


def render(meshes, camera, width, height, settings):
    """Return linear RGB. Serialize Mitsuba's process-wide variant selection."""
    from ._native import drjit_backend

    dr = drjit_backend()
    import mitsuba as mi

    if min(width, height) <= 0 or int(settings.get("max_depth", 16)) < 1:
        raise ValueError("resolution and max_depth must be positive")
    if settings.get("on_pass") is not None and not callable(settings["on_pass"]):
        raise ValueError("on_pass is a Python callback")
    with _LOCK:
        device = settings.get("device", "cpu")
        if device not in ("cpu", "auto", "cuda"):
            raise ValueError("device must be cpu, auto or cuda")
        use_cuda = device != "cpu" and dr.has_backend(dr.JitBackend.CUDA)
        if device == "cuda" and not use_cuda:
            raise RuntimeError("CUDA unavailable, request cpu or auto")
        previous = mi.variant()
        workers = dr.thread_count()
        threads = int(settings.get("threads", workers))
        if not 1 <= threads <= workers:
            raise ValueError(f"threads must be between 1 and {workers}")
        try:
            if threads != workers:
                dr.set_thread_count(threads)
            mi.set_variant("cuda_ad_rgb" if use_cuda else "scalar_rgb")
            settings["_actual"] = "cuda" if use_cuda else "cpu"
            result = _frame(mi, meshes, camera, width, height, settings)
            if use_cuda:
                dr.sync_thread()
            return result
        finally:
            if threads != workers:
                dr.set_thread_count(workers)
            if previous:
                mi.set_variant(previous)
