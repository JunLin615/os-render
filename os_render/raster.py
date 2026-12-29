"""Chunked double-precision centre-sample rasterization."""

import numpy as np

from .scene import unit
from .screen import attributes, coverage


def _solid(meshes, c, w, h, settings, check, wanted, p, t, b, z, obj):
    """Fast opaque centre samples. Index-only consumers never allocate color."""
    arrays = {}

    def fill(name, data, missing):
        if name in wanted:
            dest = np.full((h * w, *data.shape[1:]), missing, dtype=data.dtype)
            dest[p] = data
            arrays[name] = dest.reshape(h, w, *data.shape[1:])

    fill("object", obj, -1)
    fill("triangle", t, -1)
    fill("weights", b, np.nan)
    fill("depth", z, np.nan)
    if "cap" in wanted:
        arrays["cap"] = np.zeros((h, w), bool)
    if not wanted & {"normal", "world", "face", "linear", "rgb"}:
        return arrays
    # Cache only one camera's hit attributes, keyed by the immutable pixel index buffer.
    saved = getattr(meshes, "primary", None)
    if saved is None or saved[0] is not p:
        world, normals, faces = attributes(meshes, obj, t, b, check)
        meshes.primary = (p, world, normals, faces)
    else:
        _, world, normals, faces = saved
    fill("world", world, np.nan)
    fill("normal", normals, np.nan)
    fill("face", faces, -1)
    if not wanted & {"linear", "rgb"}:
        return arrays
    if getattr(meshes, "palette", None) is None:
        mats = [m["material"] for m in meshes]
        meshes.palette = (
            np.asarray([m.get("color", [0.28, 0.48, 0.68]) for m in mats], float),
            np.asarray([m.get("emission", 0) for m in mats], float),
        )
    colors, emission = meshes.palette
    light = unit(settings.get("light", [-0.35, -0.6, 1]))
    shade = (
        0.3
        + 0.65 * np.maximum(0, normals @ light)
        + 0.16 * abs(normals @ unit(np.subtract(c["eye"], c["target"])))
    )
    rgb = colors[obj] * (shade + emission[obj])[:, None]
    bg = np.asarray(settings.get("background", [0.91, 0.94, 0.97]), float)
    if "linear" in wanted:
        pixels = np.empty((h * w, 3))
        pixels[:] = bg
        pixels[p] = rgb
        arrays["linear"] = pixels.reshape(h, w, 3)
    else:
        exposure = 2.0 ** settings.get("exposure", 0)

        def srgb(x):
            x = np.maximum(0, x * exposure)
            if not np.isfinite(x).all():
                raise ValueError("nonfinite color")
            return np.rint(
                255
                * np.where(
                    x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055
                ).clip(0, 1)
            ).astype("uint8")

        pixels = np.empty((h * w, 3), "uint8")
        pixels[:] = srgb(bg)
        pixels[p] = srgb(rgb)
        arrays["rgb"] = pixels.reshape(h, w, 3)
    return arrays


def raster(meshes, c, w, h, settings, cache, check, *, binary_counts=False):
    wanted = set(settings.get("outputs", []))
    if (
        wanted == {"visibility"}
        and "clip" not in settings
        and 2048 <= len(meshes) < 2**31
        and w * h < 2**31
    ):
        from .visibility import projected_counts

        visible, total, reused = projected_counts(
            meshes, c, w, h, cache, check, settings.get("memory_mb", 1024)
        )
        return {}, _stats(meshes, visible, total, binary_counts), reused, {}
    if (
        len(meshes) >= 96
        and "visibility" in wanted
        and "hits" not in wanted
        and "clip" not in settings
        and (
            wanted == {"visibility"}
            or (
                settings.get("mode", "solid") == "solid"
                and getattr(meshes, "opaque", False)
                and not meshes.texture
            )
        )
    ):
        projected = np.zeros(len(meshes), dtype=np.int64)
        p, t, b, z, obj, reused = coverage(
            meshes, c, w, h, settings, cache, check, projected=projected
        )
        arrays = {}
        if wanted != {"visibility"}:
            if settings.get("layers", 8) < 1:
                raise ValueError("positive layer count required")
            arrays = _solid(meshes, c, w, h, settings, check, wanted, p, t, b, z, obj)
        stats = _counts(meshes, obj, projected, binary_counts)
        return arrays, stats, reused, {}
    p, t, b, z, obj, reused = coverage(meshes, c, w, h, settings, cache, check)
    if (
        wanted
        and not wanted & {"hits", "visibility"}
        and "clip" not in settings
        and settings.get("mode", "solid") == "solid"
        and getattr(meshes, "opaque", False)
        and not meshes.texture
    ):
        if settings.get("layers", 8) < 1:
            raise ValueError("positive layer count required")
        return (
            _solid(meshes, c, w, h, settings, check, wanted, p, t, b, z, obj),
            {},
            reused,
            {},
        )
    meshes_with_cache = getattr(meshes, "primary", None)
    if meshes_with_cache is not None:
        meshes.primary = None
    if wanted == {"visibility"} and "clip" not in settings:
        first = np.unique(p, return_index=True)[1]
        return {}, _visibility(obj, first, p, w, h, meshes, binary_counts), reused, {}
    world, normals, faces = attributes(meshes, obj, t, b, check)
    cap = np.zeros(len(p), bool)
    if "clip" in settings:
        plane = np.array(settings["clip"], float)
        delta = world @ plane[:3] - plane[3]
        keep = delta <= 0
        if settings.get("cap") and len(p):
            # Batch projection arrays are shared with later views of this revision.
            z, t, b = z.copy(), t.copy(), b.copy()
            # For a closed solid, odd crossing parity before the plane means inside.
            key = obj.astype(np.int64) * w * h + p
            distinct = np.ones(len(p), bool)
            ix = np.lexsort((z, key))
            distinct[ix[1:]] = (np.diff(key[ix]) != 0) | (np.diff(z[ix]) > 1e-9)
            _, inv = np.unique(key, return_inverse=True)
            odd = np.bincount(inv, weights=(~keep & distinct)) % 2
            ids = np.flatnonzero(keep & (odd[inv] > 0))
            ids = ids[np.unique(key[ids], return_index=True)[1]]
            axis = unit(np.subtract(c["target"], c["eye"]))
            ray = (
                (world[ids] - c["eye"]) / z[ids, None]
                if c["perspective"]
                else np.broadcast_to(axis, (len(ids), 3))
            )
            valid = ray @ plane[:3] < -1e-12
            ids, ray = ids[valid], ray[valid]
            dz = delta[ids] / (ray @ plane[:3])
            world[ids] -= ray * dz[:, None]
            z[ids] -= dz
            normals[ids] = unit(plane[:3])
            cap[ids] = True
            t[ids] = faces[ids] = -1
            b[ids] = np.nan
        q = np.lexsort((z, p))
        q = q[keep[q]]
        p, t, b, z, obj, world, normals, faces, cap = (
            a[q] for a in (p, t, b, z, obj, world, normals, faces, cap)
        )
    starts, first, count = np.unique(p, return_index=True, return_counts=True)
    rank = np.arange(len(p)) - np.repeat(first, count)
    mats = [m["material"] for m in meshes]
    alpha = np.asarray(
        [m.get("alpha", 0.3 if m.get("kind") == "glass" else 1) for m in mats], float
    )[obj]
    colors = np.array([m.get("color", [0.28, 0.48, 0.68]) for m in mats], float)[obj]
    for j, m in enumerate(meshes):
        if "texture" not in m["material"]:
            continue
        from PIL import Image

        sel = (obj == j) & ~cap
        uv = np.asarray(m["source"]["uv"])[m["triangles"][t[sel]]]
        uv = np.einsum("ijk,ij->ik", uv, b[sel]) % 1
        tex = np.asarray(Image.open(m["material"]["texture"]).convert("RGB")) / 255.0
        x, y = (uv * [tex.shape[1], tex.shape[0]]).astype(int).T
        sample = tex[-1 - y, x]
        colors[sel] *= np.where(
            sample <= 0.04045, sample / 12.92, ((sample + 0.055) / 1.055) ** 2.4
        )
    emission = np.array([m.get("emission", 0) for m in mats])[obj]
    light = unit(settings.get("light", [-0.35, -0.6, 1]))
    shade = (
        0.3
        + 0.65 * np.maximum(0, normals @ light)
        + 0.16 * abs(normals @ unit(np.subtract(c["eye"], c["target"])))
    )
    rgb = colors * (shade + emission)[:, None]
    rgb[cap] = [0.96, 0.39, 0.075]
    if not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("alpha outside [0,1]")
    if settings.get("layers", 8) < 1:
        raise ValueError("positive layer count required")
    mode = settings.get("mode", "solid")
    if mode == "heat":
        for j, m in enumerate(meshes):
            sel = (obj == j) & ~cap
            vals = np.asarray(m["source"]["values"])[m["triangles"][t[sel]]]
            f = (vals * b[sel]).sum(1).clip(0, 1)
            rgb[sel] = np.column_stack([f, 4 * f * (1 - f), 1 - f])
    if mode in ("wire", "hidden"):
        rgb[b.min(1) < 0.025] = [0.01, 0.032, 0.06]
        if mode == "wire":
            alpha[b.min(1) >= 0.025] = 0
    if mode == "xray":
        alpha[:] = 0.23
    pixels = np.full((h * w, 3), settings.get("background", [0.91, 0.94, 0.97]), float)
    for layer in reversed(range(min(settings.get("layers", 8), count.max(initial=0)))):
        q = np.flatnonzero(rank == layer)
        pixels[p[q]] = pixels[p[q]] * (1 - alpha[q, None]) + rgb[q] * alpha[q, None]
    arrays = {}
    for name, a, fill in [
        ("object", obj, -1),
        ("triangle", t, -1),
        ("face", faces, -1),
        ("weights", b, np.nan),
        ("normal", normals, np.nan),
        ("world", world, np.nan),
        ("depth", z, np.nan),
        ("cap", cap, False),
    ]:
        if wanted and name not in wanted and mode not in ("outline", "hidden"):
            continue
        out = np.full((h * w, *a.shape[1:]), fill, a.dtype)
        out[starts] = a[first]
        arrays[name] = out.reshape(h, w, *a.shape[1:])
    if mode in ("outline", "hidden"):
        edge = np.zeros((h, w), bool)
        for dim in (0, 1):
            for a in (arrays["object"], arrays["face"]):
                edge |= a != np.roll(a, 1, axis=dim)
            edge |= (
                np.linalg.norm(
                    arrays["normal"] - np.roll(arrays["normal"], 1, axis=dim), axis=2
                )
                > 0.4
            )
        pixels[edge.ravel()] = [0.012, 0.025, 0.045]
    arrays["linear"] = pixels.reshape(h, w, 3)
    stats = (
        _visibility(obj, first, p, w, h, meshes, binary_counts)
        if not wanted or "visibility" in wanted
        else {}
    )
    return (
        arrays,
        stats,
        reused,
        dict(
            pixel=p,
            triangle=t,
            weights=b,
            depth=z,
            object=obj,
            world=world,
            face=faces,
            alpha=alpha,
            cap=cap,
        ),
    )


def _visibility(obj, first, p, w, h, meshes, binary_counts):
    total = np.bincount(np.unique(obj * w * h + p) // (w * h), minlength=len(meshes))
    return _counts(meshes, obj[first], total, binary_counts)


def _counts(meshes, obj, total, binary_counts):
    visible = np.bincount(obj, minlength=len(meshes))
    return _stats(meshes, visible, total, binary_counts)


def _stats(meshes, visible, total, binary_counts):
    if binary_counts:
        counts = np.empty((len(meshes), 2), "<u4")
        counts[:, 0] = visible
        counts[:, 1] = total
        return counts
    stats = {
        m["id"]: dict(
            pixels=int(visible[j]),
            projected=int(total[j]),
            fraction=float(visible[j] / max(1, total[j])),
        )
        for j, m in enumerate(meshes)
    }
    return stats
