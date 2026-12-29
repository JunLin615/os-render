"""Compact evidence from primary rays. Screen statistics never certify geometry."""

import numpy as np

from . import gpu_gate
from .observe import pixel_ray
from .raster import raster
from .runtime import preflight
from .scene import fit
from .spatial import prepare, query


def _top(counts, limit):
    candidates = np.flatnonzero(counts)
    order = np.lexsort((candidates, -counts[candidates].astype(np.int64)))
    return candidates[order[:limit]]


def _lookup(n, ids):
    # Zero is the background. Shift requested objects by one to keep masked
    # gathers and missing targets distinct from target number zero.
    slots = np.zeros(n + 1, np.uint32)
    slots[ids] = np.arange(1, len(ids) + 1, dtype=np.uint32)
    return slots


def _cpu(data, n, ids, limit, w, h):
    obj = data["object"].ravel()
    if ids is None:
        counts = np.bincount(obj[obj >= 0], minlength=n)
        ids = _top(counts, limit)
    slots = _lookup(n, ids)[obj]
    p = np.flatnonzero(slots)
    k = slots[p] - 1
    size = len(ids)
    x, y = p % w, p // w
    out = np.zeros((6, size), np.int64)
    out[0] = np.bincount(k.astype(int), minlength=size)
    out[1:3] = w * h
    out[5] = w * h
    np.minimum.at(out[1], k, x)
    np.minimum.at(out[2], k, y)
    np.maximum.at(out[3], k, x + 1)
    np.maximum.at(out[4], k, y + 1)
    # Prefer interior samples. Quantize only this heuristic, never the returned weights.
    score = (np.clip(data["weights"].reshape(-1, 3)[p].min(1), 0, 1) * 65535).astype(
        np.uint32
    )
    best = np.zeros(size, np.uint32)
    np.maximum.at(best, k, score)
    mask = score == best[k]
    np.minimum.at(out[5], k[mask], p[mask])
    return ids, out, 0


def _cuda(data, n, ids, limit, w, h, cache):
    from ._native import drjit_backend

    dr = drjit_backend()

    U = dr.cuda.UInt
    raw = data["object"].array
    active = raw >= 0
    obj = U(raw)
    readback = 0
    if ids is None:
        counts = dr.zeros(U, n)
        dr.scatter_reduce(dr.ReduceOp.Add, counts, 1, obj, active)
        ids = _top(np.asarray(counts), limit)
        readback = n * 4
    size = len(ids)
    if not size:
        return ids, np.zeros((6, 0), np.int64), readback
    token = n, ids.tobytes()
    if cache.get("targets") != token:
        cache["slots"] = U(_lookup(n, ids))
        cache["targets"] = token
    slots = dr.gather(U, cache["slots"], obj, active)
    k = slots - 1
    valid = slots > 0
    flat = dr.arange(U, w * h)
    x, y = flat % w, flat // w
    counts, x0, y0, x1, y1, pixel = [
        dr.full(U, v, size) for v in (0, w * h, w * h, 0, 0, w * h)
    ]
    op = dr.ReduceOp
    dr.scatter_reduce(op.Add, counts, 1, k, valid)
    dr.scatter_reduce(op.Min, x0, x, k, valid)
    dr.scatter_reduce(op.Min, y0, y, k, valid)
    dr.scatter_reduce(op.Max, x1, x + 1, k, valid)
    dr.scatter_reduce(op.Max, y1, y + 1, k, valid)
    weights = dr.gather(
        dr.cuda.Array3f, dr.cuda.Float(data["weights"].array), flat, valid
    )
    score = U(dr.clip(dr.min(weights), 0, 1) * 65535)
    best = dr.zeros(U, size)
    dr.scatter_reduce(op.Max, best, score, k, valid)
    chosen = valid & (score == dr.gather(U, best, k, valid))
    dr.scatter_reduce(op.Min, pixel, flat, k, chosen)
    fields = counts, x0, y0, x1, y1, pixel
    dr.eval(*fields)
    result = np.stack([np.asarray(x) for x in fields])
    return ids, result, readback + result.nbytes


@gpu_gate.scoped
def _view(session, meshes, q, check, options, ids, limit, w, h, device):
    from . import _DEVICE

    reason = None
    if device != "cpu":
        try:
            frame = session.frame(
                meshes,
                dict(
                    q,
                    device="cuda",
                    camera=options,
                    _destination=_DEVICE,
                    _stats_only=True,
                ),
            )
            indices, stats, readback = _cuda(
                frame["arrays"], len(meshes), ids, limit, w, h, session.gpu
            )
            return frame["camera"], indices, stats, readback, "cuda", None
        except (ImportError, RuntimeError, MemoryError) as exc:
            if device == "cuda":
                raise
            reason = str(exc)
            session.gpu.clear()
            check()
    camera = fit(meshes, w, h, options)
    arrays, _, _, _ = raster(meshes, camera, w, h, q, session.fragments, check)
    indices, stats, readback = _cpu(arrays, len(meshes), ids, limit, w, h)
    return camera, indices, stats, readback, "cpu", reason


def _number(q, key, default, top):
    value = q.get(key, default)
    if type(value) is not int or not 1 <= value <= top:
        raise ValueError(f"expected {key} between 1 and {top}")
    return value


def scan(session, meshes, q, check):
    if not meshes.opaque or meshes.texture or q.get("mode", "solid") != "solid":
        raise ValueError("scan requires solid, opaque, untextured geometry")
    if "timeline" in q or "clip" in q or "region" in q:
        raise ValueError("scan requires an uncut scene at one revision")
    if not isinstance(q.get("verify", True), bool):
        raise ValueError("verify must be boolean")
    cfg = dict(q, outputs=["object", "weights"])
    plan = preflight(meshes, cfg)
    if not plan["fits_ram_estimate"]:
        raise MemoryError("scan memory budget exceeded")
    w, h = plan["size"]
    limit = _number(q, "limit", 3, 128)
    minimum = _number(q, "min_pixels", 1, w * h)
    views = q.get("views", [q.get("camera", session.scene.get("camera", {}))])
    if (
        not isinstance(views, list)
        or not 1 <= len(views) <= 64
        or not all(isinstance(c, dict) for c in views)
    ):
        raise ValueError("expected 1..64 camera objects")
    if w * h * len(views) > _number(q, "max_probe_pixels", 32_000_000, 256_000_000):
        raise ValueError("scan pixel budget exceeded")
    max_views = min(len(views), _number(q, "max_views", len(views), 64))
    ids = None
    if "targets" in q:
        targets = q["targets"]
        if (
            not isinstance(targets, list)
            or not 1 <= len(targets) <= 128
            or any(not isinstance(k, str) or k not in meshes.by_id for k in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError("targets must be 1..128 distinct visible scene IDs")
        if not hasattr(meshes, "positions"):
            meshes.positions = {m["id"]: i for i, m in enumerate(meshes)}
        ids = np.array([meshes.positions[k] for k in targets], np.int64)
    device = q.get("device", "cpu")
    placements = []
    readback = 0
    candidates = {}
    fallback = None
    for vid, opts in enumerate(views):
        check()
        camera, indices, stats, size, actual, why = _view(
            session, meshes, cfg, check, opts, ids, limit, w, h, device
        )
        if why is not None:
            fallback = why
            device = "cpu"
        readback += size
        placements.append(dict(index=vid, camera=camera, backend=actual))
        for index, row in zip(indices, stats.T, strict=True):
            count, x0, y0, x1, y1, p = map(int, row)
            candidates.setdefault(int(index), {})[vid] = dict(
                pixels=count, bbox=[x0, y0, x1, y1], pixel=[p % w, p // w]
            )

    def area(i, v):
        return candidates[i].get(v, {}).get("pixels", 0)

    # No requested IDs means the largest projected objects over all probes.
    keys = list(candidates)
    if ids is None:
        keys = sorted(keys, key=lambda i: (-max(area(i, v) for v in candidates[i]), i))[
            :limit
        ]
    selected = []
    best = {i: 0 for i in keys}
    while len(selected) < max_views:

        def metric(v):
            return (
                sum(best[i] < minimum <= area(i, v) for i in keys),
                sum(max(0, area(i, v) - best[i]) for i in keys),
                -v,
            )

        chosen = max((v for v in range(len(views)) if v not in selected), key=metric)
        if selected and not metric(chosen)[1]:
            break
        selected.append(chosen)
        for i in keys:
            best[i] = max(best[i], area(i, chosen))
    rows = []
    rays = []
    evidence = []
    for i in keys:
        name = meshes[i]["id"]
        v = max(selected, key=lambda v: area(i, v))
        if best[i] < minimum:
            reason = (
                "view_budget"
                if max(area(i, j) for j in candidates[i]) >= minimum
                else "below_threshold"
            )
            rows.append(
                dict(
                    id=name,
                    pixels=best[i],
                    status="not_seen",
                    reason=reason,
                    next=dict(op="observe", id=name),
                )
            )
            continue
        row = dict(id=name, status="visible", view=v, **candidates[i][v])
        rows.append(row)
        if q.get("verify", True):
            rays.append(pixel_ray(placements[v]["camera"], [w, h], row["pixel"]))
            evidence.append(row)
    info = None
    if rays:
        check()
        index, info = prepare(session, meshes, dict(q, rays=rays, layers=2), check)
        results = query(meshes, index, rays, 2, check)
        for row, r in zip(evidence, results, strict=True):
            if r["status"] == "ok" and r["hits"][0]["id"] == row["id"]:
                row["pick"] = dict(status="ok", **r["hits"][0])
            elif r["status"] == "ambiguous":
                row["pick"] = dict(
                    status="ambiguous", reason=r["reason"], candidates=r["hits"]
                )
            else:
                row["pick"] = dict(
                    status="unknown", reason="geometric verification disagrees"
                )
    return dict(
        size=[w, h],
        probe_count=len(views),
        views=[placements[j] for j in selected],
        results=rows,
        visible=sum(r["status"] == "visible" for r in rows),
        readback_bytes=readback,
        spatial=info,
        fallback=fallback,
    )
