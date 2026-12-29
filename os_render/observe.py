"""Local view planning, ray queries and calibrated dataset generation."""

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .raster import raster
from .scene import VIEWS, fit, project, unit
from .spatial import coverage, prepare, query
from .spatial import probe as spatial_probe


def _limit(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")
    return value


def _directions(n):
    for i in range(n):
        z = 1 - (2 * i + 1) / n
        a = np.pi * (3 - np.sqrt(5)) * i
        r = np.sqrt(1 - z * z)
        yield np.array([r * np.cos(a), r * np.sin(a), z])


def _camera(meshes, w, h, direction, target=None):
    params = {} if target is None else {"focus": target}
    base = fit(meshes, w, h, params)
    distance = np.linalg.norm(np.subtract(base["eye"], base["target"]))
    params["eye"] = (base["target"] + distance * unit(direction)).tolist()
    return fit(meshes, w, h, params)


def _surface_samples(mesh, check):
    faces = mesh["triangles"]
    weights = np.empty(len(faces))
    for start in range(0, len(faces), 32768):
        check()
        a, b, c = mesh["vertices"][faces[start : start + 32768]].transpose(1, 0, 2)
        weights[start : start + len(a)] = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = weights.sum()
    if not total > 0:
        raise ValueError("target has no surface area")
    rng = np.random.default_rng(0)
    indices = rng.choice(len(faces), 4096, p=weights / total)
    points = np.einsum(
        "ni,nij->nj",
        rng.dirichlet([1.0, 1.0, 1.0], 4096),
        mesh["vertices"][faces[indices]],
    )
    return indices, points, float(total / 2)


def _observe(session, meshes, q, check):
    target = q.get("id", q.get("target"))
    idx = next((i for i, m in enumerate(meshes) if m["id"] == target), None)
    if idx is None:
        raise ValueError("supply a visible target object id")
    count = _limit(q.get("probes", 18), 1, 128, "probes")
    budget = _limit(q.get("max_images", 2), 1, 16, "max_images")
    w, h = q.get("size", [640, 480])
    if min(w, h) <= 0:
        raise ValueError("invalid view dimensions")
    if w * h * budget > q.get("max_image_pixels", w * h * budget):
        budget = int(q["max_image_pixels"] // (w * h))
        if budget < 1:
            raise ValueError("image pixel budget too small")
    side = _limit(q.get("probe_size", 80), 16, 256, "probe_size")
    pw, ph = [max(1, round(s * side / max(w, h))) for s in (w, h)]
    if pw * ph > q.get("max_pixels", 1000000):
        raise ValueError("probe pixel budget exceeded")
    samples, points, area = _surface_samples(meshes[idx], check)
    backend = q.get("probe_backend", "auto")
    if backend not in ("auto", "bvh", "raster"):
        raise ValueError("expected probe_backend auto, bvh or raster")
    spatial = backend == "bvh" or (
        backend == "auto"
        and (len(meshes) >= 128 or sum(len(m["triangles"]) for m in meshes) >= 65536)
    )
    dense = spatial and len(meshes[idx]["triangles"]) > pw * ph
    indexes = {}
    if spatial:
        indexes[False] = prepare(session, meshes, q, check)[0]
    ref = fit(meshes, w, h, {"focus": target})
    distance = np.linalg.norm(np.subtract(ref["eye"], ref["target"]))

    candidates = []

    def probe(direction, action):
        check()
        eye = ref["target"] + unit(direction) * distance
        camera = fit([meshes[idx]], w, h, {"eye": eye.tolist()})
        batch = [meshes[idx]] if action == "isolate" else meshes
        focus = 0 if action == "isolate" else idx
        params = {"camera": camera}
        if action == "cut":
            normal = unit(direction)
            offset = float(np.max(meshes[idx]["vertices"] @ normal))
            params.update(clip=[*normal.tolist(), offset], cap=False)
        if spatial:
            isolated = action == "isolate"
            if isolated not in indexes:
                indexes[isolated] = prepare(None, batch, q, check)[0]
            obj, triangle, projected = spatial_probe(
                batch,
                indexes[isolated],
                camera,
                pw,
                ph,
                focus,
                check,
                params.get("clip"),
            )
            pixels = int((obj == focus).sum())
            stats = {
                target: {
                    "pixels": pixels,
                    "projected": len(projected),
                    "fraction": pixels / max(len(projected), 1),
                }
            }
        else:
            arrays, stats, _, hits = raster(
                batch,
                camera,
                pw,
                ph,
                dict(**params, memory_mb=q.get("memory_mb", 1024)),
                {},
                check,
            )
            obj = arrays["object"]
            projected = np.unique(hits["pixel"][hits["object"] == focus])
            triangle = arrays["triangle"]
        foreground = obj.ravel()[projected]
        counts = np.bincount(foreground[foreground != focus], minlength=len(batch))
        blockers = [
            {"id": batch[j]["id"], "pixels": int(counts[j])}
            for j in np.argsort(-counts)[:8]
            if counts[j]
        ]
        if dense:
            mask = coverage(
                batch,
                indexes[isolated],
                camera,
                focus,
                samples,
                points,
                check,
                params.get("clip"),
            )
        else:
            x, y = np.rint(project(camera, pw, ph, points)[:, :2]).astype(int).T
            inside = (x >= 0) & (y >= 0) & (x < pw) & (y < ph)
            mask = np.zeros(len(x), bool)
            u, v = x[inside], y[inside]
            mask[inside] = (obj[v, u] == focus) & (triangle[v, u] == samples[inside])
        candidates.append(
            (
                mask,
                dict(action=action, params=params, blockers=blockers, **stats[target]),
            )
        )

    dirs = list(VIEWS.values())[1 : min(7, count // 2 + 1)]
    dirs += list(_directions(count - len(dirs)))
    for d in dirs:
        probe(d, "natural")
    if q.get("reveal", True) and max(r["fraction"] for _, r in candidates) < 0.6:
        for d in dirs:
            probe(d, "cut")
        if max(r["fraction"] for _, r in candidates) < 0.6:
            for d in dirs:
                probe(d, "isolate")
    seen = np.zeros(len(samples), bool)
    selected = []
    pending = list(candidates)
    folder = Path(q["out"])
    for i in range(min(budget, len(pending))):

        def score(pair, seen=seen):
            visible, row = pair
            return float(np.mean(visible & ~seen)) + 0.25 * row["pixels"] / (pw * ph)

        best = max(range(len(pending)), key=lambda k: score(pending[k]))
        visible, row = pending.pop(best)
        if i and not (visible & ~seen).any():
            break
        seen |= visible
        batch = [meshes[idx]] if row["action"] == "isolate" else meshes
        frame = session.frame(
            batch,
            {
                **q,
                **row["params"],
                "out": str(folder / str(i)),
                "outputs": q.get("outputs", ["rgb", "object", "depth"]),
                "timeout": check(),
            },
        )
        selected.append(
            dict(**row, out=frame["out"], cumulative_coverage=float(seen.mean()))
        )
    return {
        "target": target,
        "probe_size": [pw, ph],
        "coverage_test": "sample_rays" if dense else "pixel",
        "probe_backend": "bvh" if spatial else "raster",
        "area_mm2": area,
        "estimated_coverage": float(seen.mean()),
        "views": selected,
        "candidates": [row for _, row in candidates],
    }


def _calibration(camera, w, h):
    z = unit(np.subtract(camera["target"], camera["eye"]))
    x = unit(np.cross(z, camera["up"]))
    R = np.stack((x, np.cross(z, x), z))
    extrinsic = np.column_stack((R, -R @ camera["eye"]))
    scale = h / camera["span"]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    if camera["perspective"]:
        focal = scale * np.linalg.norm(np.subtract(camera["target"], camera["eye"]))
        P = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]]) @ extrinsic
    else:
        P = np.vstack((scale * extrinsic[:2], [0, 0, 0, 1]))
        P[:2, 3] += [cx, cy]
    return {"world_to_camera": extrinsic.tolist(), "projection": P.tolist()}


def _dataset(session, meshes, q, check):
    mask_format = q.get("mask_format", "auto")
    if mask_format not in ("auto", "png16", "npy32"):
        raise ValueError("mask_format must be auto, png16 or npy32")
    wide = mask_format == "npy32" or (mask_format == "auto" and len(meshes) > 65535)
    if len(meshes) > (2147483647 if wide else 65535):
        raise ValueError("instance count exceeds mask format, use npy32")
    dtype = np.uint32 if wide else np.uint16
    w, h = q.get("size", [640, 480])
    views = q.get("views")
    if views is None:
        n = _limit(q.get("count", 8), 1, 512, "count")
        views = [_camera(meshes, w, h, d) for d in _directions(n)]
    if not isinstance(views, list) or not 1 <= len(views) <= 512:
        raise ValueError("expected 1..512 views")
    outputs = q.get("outputs", ["rgb", "object", "depth"])
    if "object" not in outputs:
        raise ValueError("dataset requires object output")
    if hasattr(meshes, "catalog"):
        lut = meshes.catalog.classes
    else:
        classes = [m["source"].get("class_id", 0) for m in meshes]
        if any(type(v) != int or not 0 <= v <= 65535 for v in classes):
            raise ValueError("class_id outside uint16")
        lut = np.asarray([0, *classes], dtype=np.uint16)
    augment = q.get("randomize", [])
    if not isinstance(augment, list) or not set(augment) <= {
        "camera",
        "light",
        "background",
        "exposure",
    }:
        raise ValueError("unknown randomization")
    if q.get("mode") == "studio" and ("light" in augment or "background" in augment):
        raise ValueError("studio lighting uses presets")
    rng = np.random.default_rng(q.get("seed", 0))
    if w * h * len(views) > q.get("max_image_pixels", w * h * len(views)):
        raise ValueError("dataset image pixel budget exceeded")
    from .object_index import share

    q = share(q, meshes, check)
    frames = []
    for i, cam in enumerate(views):
        variation = {}
        if "camera" in augment:
            d = rng.normal(size=3)
            cam = _camera(meshes, w, h, d)
        if "light" in augment:
            variation["light"] = unit(rng.normal(size=3)).tolist()
        if "background" in augment:
            variation["background"] = rng.uniform(0.1, 0.96, size=3).tolist()
        if "exposure" in augment:
            variation["exposure"] = float(rng.uniform(-0.7, 0.7))
        path = Path(q["out"]) / str(i)
        result = session.frame(
            meshes,
            {
                **q,
                "outputs": outputs,
                **variation,
                "camera": cam,
                "out": str(path),
                "timeout": check(),
            },
        )
        if result["storage"] == "npy":
            mask = (
                np.load(path / "object.npy", mmap_mode="r").astype(np.int64) + 1
            ).astype(dtype)
        else:
            with np.load(path / "data.npz") as data:
                mask = (data["object"].astype(np.int64) + 1).astype(dtype)
        if wide:
            np.save(path / "instances.npy", mask, allow_pickle=False)
        else:
            Image.fromarray(mask).save(path / "instances.png")
        if lut.any():
            Image.fromarray(lut[mask]).save(path / "classes.png")
        y, x = np.nonzero(mask)
        labels = mask[y, x]
        lo = np.full((len(meshes) + 1, 2), max(w, h))
        hi = np.zeros_like(lo)
        xy = np.column_stack([x, y])
        np.minimum.at(lo, labels, xy)
        np.maximum.at(hi, labels, xy + 1)
        if wide:
            visible = np.flatnonzero(hi[:, 0])
            boxes = np.column_stack((visible, lo[visible], hi[visible])).astype(
                np.uint32
            )
            np.save(path / "boxes.npy", boxes, allow_pickle=False)
            boxes = "boxes.npy"
        else:
            boxes = {
                str(k): [*lo[k].tolist(), *hi[k].tolist()] for k in np.unique(labels)
            }
        frames.append(
            dict(
                folder=str(i),
                frame_checkpoint=result.get("frame_checkpoint"),
                camera=result["camera"],
                boxes=boxes,
                variation=variation,
                **_calibration(result["camera"], w, h),
            )
        )
    if wide:
        root = Path(q["out"])
        np.save(root / "classes.npy", lut, allow_pickle=False)
        matrices = np.lib.format.open_memmap(
            root / "poses.npy",
            mode="w+",
            dtype=np.float64,
            shape=(len(meshes) + 1, 4, 4),
        )
        try:
            matrices[0] = np.eye(4)
            for i in range(0, len(meshes), 8192):
                check()
                if hasattr(meshes, "catalog"):
                    poses = meshes.items.group.transforms[i : i + 8192]
                    matrices[1 + i : 1 + i + len(poses)] = poses
                    continue
                if hasattr(meshes._packed, "transforms"):
                    transforms = meshes._packed.transforms[i : i + 8192]
                    matrices[1 + i : 1 + i + len(transforms)] = transforms
                    continue
                chunk = meshes[i : i + 8192]
                raw = b"".join(m["key"][1] for m in chunk)
                matrices[1 + i : 1 + i + len(chunk)] = np.frombuffer(
                    raw, dtype=np.float64
                ).reshape(-1, 4, 4)
            if hasattr(meshes, "catalog"):
                for i, mesh in meshes.items.edits.items():
                    matrices[1 + i] = np.frombuffer(
                        mesh["key"][1], dtype=np.float64
                    ).reshape(4, 4)
            matrices.flush()
        finally:
            del matrices
        return dict(
            size=[w, h],
            mask_format="npy32",
            mask="instances.npy",
            instance_count=len(meshes),
            background=0,
            objects="0/frame.json",
            object_index_offset=-1,
            boxes_columns=["label", "x0", "y0", "x1", "y1"],
            classes="classes.npy",
            local_to_world="poses.npy",
            frames=frames,
        )
    return {
        "size": [w, h],
        "instances": {str(i + 1): key for i, key in enumerate(meshes.by_id)},
        "classes": {str(i + 1): int(lut[i + 1]) for i in range(len(meshes))},
        "local_to_world": {
            str(i + 1): np.frombuffer(m["key"][1], dtype=np.float64)
            .reshape(4, 4)
            .tolist()
            for i, m in enumerate(meshes)
        },
        "frames": frames,
    }


def handle(session, meshes, q):
    start = time.perf_counter()

    def check():
        left = q.get("timeout", 120) - (time.perf_counter() - start)
        if left <= 0:
            raise TimeoutError("operation timed out")
        if "cancel" in q and Path(q["cancel"]).exists():
            raise InterruptedError("cancelled")
        return left

    check()
    op = q["op"]
    if op == "query" and q.get("device", "cpu") not in ("cpu", "auto"):
        raise ValueError("query requires float64 CPU geometry, use device=cpu or auto")
    budget = _limit(q.get("context_bytes", 4096), 128, 10000000, "context_bytes")
    if op != "query" and (
        meshes.triangle_count * 320 + meshes.vertex_count * 96
        > q.get("memory_mb", 1024) * 1000000
    ):
        raise MemoryError("geometry budget exceeded")
    if "region" in q or ("clip" in q and (op != "query" or q.get("cap"))):
        raise ValueError("region and explicit clip require render")
    if "out" in q:
        root = Path(q["out"])
        root.mkdir(parents=True, exist_ok=True)
        if op in ("observe", "dataset"):
            (root / (".incomplete-" + op)).touch()
    if op == "query":
        rays = q["rays"]
        if not isinstance(rays, list) or not 1 <= len(rays) <= 4096:
            raise ValueError("expected 1..4096 rays")
        layers = _limit(q.get("layers", 8), 1, 128, "layers")
        if len(rays) * layers * 2500 > q.get("memory_mb", 1024) * 1000000:
            raise MemoryError("ray result budget exceeded")
        index, info = prepare(session, meshes, q, check)
        report = {
            "backend": "cpu-float64",
            "results": query(meshes, index, rays, layers, check, q.get("clip")),
            "spatial": info,
        }
    elif op == "scan":
        from .scan import scan

        report = scan(session, meshes, q, check)
    elif op == "observe":
        if q.get("mode") == "studio" and q.get("reveal", True):
            raise ValueError("studio observation requires reveal=false")
        report = _observe(session, meshes, q, check)
    elif op == "dataset":
        report = _dataset(session, meshes, q, check)
    else:
        raise ValueError("unsupported operation")
    report.update(
        revision=session.revision,
        op=op,
        source={
            k: session.scene[k]
            for k in ("observation_id", "design_id", "assembly_id", "pose_id")
            if k in session.scene
        },
    )
    check()

    def encode(obj):
        return json.dumps(obj, allow_nan=False)

    if "out" not in q:
        if len(encode(report)) > budget:
            raise ValueError(
                "context budget exceeded; supply out or increase context_bytes"
            )
        return report
    manifest = root / (op + ".json")
    report["manifest"] = str(manifest)
    payload = encode(report)
    manifest.write_text(payload, encoding="utf8")
    if op in ("observe", "dataset"):
        from .replies import commit_batch

        commit_batch(root, op, len(report["views" if op == "observe" else "frames"]))
        (root / (".incomplete-" + op)).unlink()
    result = {"manifest": str(manifest), "truncated": True}
    if len(encode(result)) > budget:
        raise ValueError("context budget too small for manifest path")
    for field in ("candidates", "instances", "frames", "results", "views"):
        if field in report:
            if len(encode(report)) <= budget:
                return report
            report[field + "_count"] = len(report.pop(field))
            report["truncated"] = True
    return report if len(encode(report)) <= budget else result


def pixel_ray(c, size, pixel):
    x, y = pixel
    w, h = size
    if not (type(x) == int and type(y) == int and 0 <= x < w and 0 <= y < h):
        raise ValueError("outside frame")
    eye = np.array(c["eye"], float)
    z = unit(np.subtract(c["target"], eye))
    up = np.asarray(c["up"])
    offset = (
        ((x + 0.5 - w / 2) * np.cross(z, up) + (h / 2 - y - 0.5) * up) * c["span"] / h
    )
    if c["perspective"]:
        direction = unit(c["target"] - eye + offset)
    else:
        eye += offset
        direction = z
    return dict(origin=eye, direction=direction)


def pixel_query(meshes, meta, pixel, session=None, options=None):
    """Recast one centre ray in double precision, independent of display samples."""
    return pixel_queries(meshes, meta, [pixel], session, options, 128)[0][0]


def pixel_queries(meshes, meta, pixels, session, options, layers):
    c = meta["camera"]
    eye = np.asarray(c["eye"], float)
    z = unit(np.subtract(c["target"], eye))
    w, h = meta["size"]
    coords = np.asarray(pixels)
    if (
        coords.shape != (len(pixels), 2)
        or coords.dtype.kind not in "iu"
        or np.any(coords < 0)
        or np.any(coords >= [w, h])
    ):
        raise ValueError("outside frame")
    up = np.asarray(c["up"])
    x, y = coords.T
    offset = (
        ((x + 0.5 - w / 2)[:, None] * np.cross(z, up) + (h / 2 - y - 0.5)[:, None] * up)
        * c["span"]
        / h
    )
    if c["perspective"]:
        rays = [
            dict(origin=eye, direction=d)
            for d in (np.subtract(c["target"], eye) + offset)
        ]
    else:
        rays = [dict(origin=origin, direction=z) for origin in (eye + offset)]
    settings = meta["settings"]
    if settings.get("cap") and "clip" in settings:
        raise ValueError("render with hits for section caps")
    options = options or {}
    start = time.perf_counter()

    def check():
        if time.perf_counter() - start >= options.get("timeout", 120):
            raise TimeoutError("pick timed out")
        if "cancel" in options and Path(options["cancel"]).exists():
            raise InterruptedError("cancelled")

    index, info = prepare(
        session, meshes, dict(options, rays=rays, layers=layers), check
    )
    results = query(meshes, index, rays, layers, check, settings.get("clip"))
    answers = [_selection(meta, z, eye, result) for result in results]
    check()
    return answers, info


def _selection(meta, z, eye, result):
    hits = result["hits"]
    common = meta["source"]
    if not hits:
        if result["reason"]:
            return dict(
                status="ambiguous", reason=result["reason"], candidates=[], **common
            )
        return {"status": "miss"}
    for a in hits:
        a["depth"] = float(np.dot(z, np.subtract(a["mesh_point_mm"], eye)))
    reason = result["reason"] if result["reason"] == "possible coplanar" else None
    if meta["mode"] in ("studio", "wire", "xray"):
        reason = "display samples or refraction"
    if hits[0]["alpha"] < 1:
        reason = "transparent"
    if min(hits[0]["weights"]) <= 1e-10:
        reason = "boundary"
    if len(hits) > 1 and hits[1]["depth"] - hits[0]["depth"] <= max(
        1e-9, 1e-12 * hits[0]["depth"]
    ):
        reason = "tie"
    if reason:
        reply = dict(status="ambiguous", reason=reason, candidates=hits, **common)
        if result["count"] > len(hits):
            reply.update(candidate_count=result["count"], truncated=True)
        return reply
    return dict(status="ok", **{**common, **hits[0]})
