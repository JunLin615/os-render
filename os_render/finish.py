"""Studio-only shading continuity and denoising. Never post-process source IDs."""

import numpy as np


def creases(vertices, triangles, angle):
    """Angle-weighted corner normals across manifold edges under a dihedral threshold."""
    faces = np.asarray(triangles, np.int64)
    corners = vertices[faces]
    a, b, c = corners.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    area = np.linalg.norm(normals, axis=1)
    valid = area > 0
    if not valid.all():
        raise ValueError("smooth_angle needs nondegenerate triangles")
    normals /= area[:, None]
    # Compare incident edges without merging spatially coincident vertices.
    src = faces.ravel()
    nxt = faces[:, [1, 2, 0]].ravel()
    pair = np.minimum(src, nxt) * len(vertices) + np.maximum(src, nxt)
    order = pair.argsort(kind="stable")
    keys = pair[order]
    equal = keys[1:] == keys[:-1]
    selected = np.flatnonzero(
        equal & ~np.r_[False, equal[:-1]] & ~np.r_[equal[1:], False]
    )
    x, y = order[selected], order[selected + 1]
    cosine = np.einsum("ij,ij->i", normals[x // 3], normals[y // 3])
    smooth = (src[x] == nxt[y]) & (cosine >= np.cos(np.deg2rad(angle)))
    starts = np.concatenate([x[smooth], y[smooth]])
    ends = np.concatenate([y[smooth], x[smooth]])
    ends = ends + 1 - 3 * (ends % 3 == 2)
    parents = np.arange(len(src))
    while True:
        u, v = parents[starts], parents[ends]
        different = u != v
        if not np.any(different):
            break
        np.minimum.at(parents, np.maximum(u, v), np.minimum(u, v))
        while np.any(parents[parents] != parents):
            parents = parents[parents]
    roots, remap = np.unique(parents, return_inverse=True)
    out = np.zeros((len(roots), 3))
    indices = remap.reshape(faces.shape)
    for j in range(3):
        point = corners[:, j]
        p = corners[:, (j + 1) % 3] - point
        q = corners[:, (j + 2) % 3] - point
        weight = np.arctan2(area, np.einsum("ij,ij->i", p, q))
        np.add.at(out, indices[:, j], normals * weight[:, None])
    magnitude = np.linalg.norm(out, axis=1)
    if not (magnitude > 1e-12).all():
        raise ValueError("ill-conditioned smoothing group")
    return vertices[src[roots]], indices, out / magnitude[:, None]


def denoise(linear, settings, check):
    """Apply the installed OptiX denoiser to a display copy with overlapped tiles."""
    from ._native import drjit_backend

    dr = drjit_backend()
    import mitsuba as mi

    from .studio import _LOCK

    if settings["_actual"] != "cuda":
        raise RuntimeError("denoising requires CUDA Studio")
    available = settings["_gpu_limit"] - settings["_gpu_base"] - 128
    if available < 32:
        raise MemoryError("GPU budget too small for OptiX denoiser")
    h, w = linear.shape[:2]
    full = w * h * 200 <= available * 1_000_000
    pad = 64
    side = min(1152, int(np.sqrt(available * 1e6 / 200)))
    tw, th = (w, h) if full else (min(side, w), min(side, h))
    sw = tw if tw == w else tw - 2 * pad
    sh = th if th == h else th - 2 * pad
    out = np.empty_like(linear)
    count = 0
    with _LOCK:
        previous = mi.variant()
        try:
            mi.set_variant("cuda_ad_rgb")
            denoiser = mi.OptixDenoiser(input_size=[tw, th])
            for y in range(0, h, sh):
                for x in range(0, w, sw):
                    check()
                    a, b = min(max(0, x - pad), w - tw), min(max(0, y - pad), h - th)
                    inp = np.ascontiguousarray(linear[b : b + th, a : a + tw])
                    tensor = mi.TensorXf(inp)
                    filtered = denoiser(tensor)
                    dr.sync_thread()
                    tile = np.asarray(filtered)
                    if not np.isfinite(tile).all():
                        raise RuntimeError("invalid OptiX denoised tile")
                    width, height = min(w - x, sw), min(h - y, sh)
                    out[y : y + height, x : x + width] = tile[
                        y - b : y - b + height, x - a : x - a + width
                    ]
                    count += 1
        finally:
            if previous:
                mi.set_variant(previous)
    settings["_schedule"].update(
        denoiser="optix", denoised_tiles=count, denoise_tile=[tw, th]
    )
    return out
