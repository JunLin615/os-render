"""Bounded pixel batches over stored hits or exact CPU mesh rays."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import store
from .object_index import frame_objects
from .runtime import CHANNELS


def _archived(meta, objects, hits, start, stop, count):
    if start == stop:
        return dict(status="miss")
    candidates = []
    for i in range(start, stop):
        candidates.append(
            dict(
                **objects[hits["object"][i]],
                triangle=int(hits["triangle"][i]),
                face=int(hits["face"][i]),
                weights=None if hits["cap"][i] else hits["weights"][i].tolist(),
                depth=float(hits["depth"][i]),
                mesh_point_mm=hits["world"][i].tolist(),
            )
        )
    hit = candidates[0]
    common = meta["source"]
    if hit["weights"] is None:
        reason = "cap"
    elif meta["mode"] in ("studio", "wire", "xray"):
        reason = "display samples or refraction"
    elif hits["alpha"][start] < 1:
        reason = "transparent"
    elif min(hit["weights"]) <= 1e-10:
        reason = "boundary"
    elif len(candidates) > 1 and candidates[1]["depth"] - hit["depth"] <= max(
        1e-9, 1e-12 * hit["depth"]
    ):
        reason = "tie"
    else:
        return dict(status="ok", **{**common, **hit})
    result = dict(status="ambiguous", reason=reason, candidates=candidates, **common)
    if count > len(candidates):
        result.update(candidate_count=int(count), truncated=True)
    return result


def _saved(folder, meta, objects, pixels, limit, memory):
    with np.load(folder / "hits.npz", allow_pickle=False) as data:
        labels = data["pixel"]
        keys = np.asarray([y * meta["size"][0] + x for x, y in pixels], dtype=np.int64)
        first = labels.searchsorted(keys)
        counts = labels.searchsorted(keys + 1) - first
        kept = np.minimum(counts, limit) if limit is not None else counts
        if int(kept.sum()) * 2500 > memory:
            raise MemoryError("pick candidate budget exceeded")
        if not kept.any():
            return [dict(status="miss") for _ in pixels]
        # Each NPZ member is decompressed once, even for repeated pixels.
        rows = np.concatenate([np.arange(a, a + n) for a, n in zip(first, kept)])
        hits = {
            k: data[k][rows]
            for k in (
                "object",
                "triangle",
                "face",
                "cap",
                "weights",
                "depth",
                "world",
                "alpha",
            )
        }
    ends = kept.cumsum()
    return [
        _archived(meta, objects, hits, int(i - n), int(i), total)
        for i, n, total in zip(ends, kept, counts)
    ]


def _report(q, folder, meta, pixels, results, source, spatial):
    budget = q.get("context_bytes", 4096)
    if type(budget) is not int or not 128 <= budget <= 10000000:
        raise ValueError("context_bytes must be 128..10000000")
    summary = dict(
        count=len(results),
        counts=dict(Counter(r["status"] for r in results)),
        backend=source,
        geometry_id=meta["geometry_id"],
        spatial=spatial,
    )
    report = dict(summary, pixels=pixels, results=results)
    if "report_dir" in q:
        from .changes import _inside_result

        dest = Path(q["report_dir"]).resolve()
        if dest.is_relative_to(folder.resolve()) or _inside_result(dest):
            raise ValueError(
                "choose report_dir outside the input frame and queue results"
            )
        path = dest / "picks.json"
        summary["manifest"] = report["manifest"] = str(path)
        store.atomic_file(path, lambda f: f.write(store.canonical(report)))
    if len(json.dumps(report, allow_nan=False)) <= budget:
        return report
    if "manifest" not in summary:
        raise ValueError(
            "context budget exceeded, supply report_dir or increase context_bytes"
        )
    summary.update(truncated=True)
    if len(json.dumps(summary)) <= budget:
        return summary
    result = dict(manifest=summary["manifest"], truncated=True)
    if len(json.dumps(result)) > budget:
        raise ValueError("context budget too small for manifest path")
    return result


def select(session, q):
    folder = Path(q["out"])
    from .replies import check_frame

    check_frame(folder)
    meta = json.loads((folder / "frame.json").read_bytes())
    full = "hits" in meta.get("outputs", CHANNELS)
    batch = "pixels" in q
    if batch == ("pixel" in q):
        raise ValueError("expected either pixel or pixels")
    pixels = q["pixels"] if batch else [q["pixel"]]
    if not isinstance(pixels, list) or not 1 <= len(pixels) <= 4096:
        raise ValueError("expected 1..4096 pixels")
    w, h = meta["size"]
    for x, y in pixels:
        if not (type(x) is int and type(y) is int and 0 <= x < w and 0 <= y < h):
            raise ValueError("outside frame")
    limit = q.get("max_candidates", 8)
    if type(limit) is not int or not 2 <= limit <= 128:
        raise ValueError("max_candidates requires 2..128")
    objects = frame_objects(folder, meta)
    if not full or "scene" in q:
        if session is None:
            raise ValueError("request hits for pick or use query")
        if "scene" in q:
            session._load(q["scene"])
        if session.scene is None:
            raise ValueError("supply scene or reuse original session for compact pick")
        meshes = session._compile()
        if meta.get("isolated"):
            if any(o["id"] not in meshes.by_id for o in objects):
                raise ValueError("stale geometry")
            meshes = [meshes.by_id[o["id"]] for o in objects]
        if (
            session._identity(meshes, legacy=meta.get("geometry_scheme", 1) == 1)
            != meta["geometry_id"]
        ):
            raise ValueError("stale geometry")
    if full:
        results = _saved(
            folder,
            meta,
            objects,
            pixels,
            limit if batch else None,
            q.get("memory_mb", 1024) * 1000000,
        )
        source, spatial = "hits", None
    else:
        from .observe import pixel_queries

        results, spatial = pixel_queries(
            meshes, meta, pixels, session, q, limit if batch else 128
        )
        source = "cpu-float64"
    if batch:
        return _report(q, folder, meta, pixels, results, source, spatial)
    return results[0]
