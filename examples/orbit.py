"""Plan a fitted orbit for static world-space meshes, then render and replay via a CUDA queue.

The optional floor from examples.stage is omitted from framing.  The camera
plan is independent of the GPU.  This example expects a neutral product scene
whose vertices have already been transformed to world coordinates.
"""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np
from PIL import Image

from os_render import store
from os_render.durable import Queue


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan(scene, size, n):
    if not 2 <= n <= 512 or min(size) < 16:
        raise ValueError("require 2..512 frames and images of at least 16x16 pixels")
    meshes = []
    for obj in scene["objects"]:
        if (
            obj.get("id") == "display/stage"
            and obj.get("source") == "presentation geometry"
        ):
            continue
        if any(
            k in obj
            for k in (
                "transform",
                "matrix",
                "translate",
                "rotate",
                "scale",
                "parent",
                "instances",
            )
        ):
            raise ValueError(
                "use world-space vertex arrays without additional transformations"
            )
        v = np.asarray(obj["vertices"], dtype=np.float64)
        if v.ndim != 2 or v.shape[1] != 3 or not v.size or not np.isfinite(v).all():
            raise ValueError("expected nonempty finite Nx3 vertex arrays")
        meshes.append(v)
    if not meshes:
        raise ValueError("no product geometry")
    points = np.concatenate(meshes)
    low = points.min(0)
    high = points.max(0)
    t = low + (high - low) * 0.5
    radius = float(np.max(np.linalg.norm(points - t, axis=1)))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("degenerate product")
    cameras = []
    # Use one span for the complete orbit to avoid abrupt zoom changes.
    # Leave 6 percent of each dimension free on each side of the closest view.
    width, height = size
    required = 0.0
    for i in range(n):
        a = math.radians(-121) + i * math.tau / n
        u = math.sin(a) ** 2
        elevation = math.radians(11.0 + 7 * u)
        distance = (5.75 - 0.65 * u) * radius
        eye = t + distance * np.array(
            [
                math.cos(elevation) * math.cos(a),
                math.cos(elevation) * math.sin(a),
                math.sin(elevation),
            ]
        )
        forward = (t - eye) / distance
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        cameras.append(
            dict(eye=eye.tolist(), target=t.tolist(), up=up.tolist(), perspective=True)
        )
        coords = (points - eye) @ np.array([right, -up, forward]).T
        if np.min(coords[:, 2]) <= 0:
            raise ValueError("orbit intersects the product")
        projection = coords[:, :2] * distance / coords[:, 2:] * height / [width, height]
        required = max(required, float(np.abs(projection).max()))
    span = required / 0.44
    for camera in cameras:
        camera["span"] = span
    return cameras, 0.5 - required / span


def _panels(rig):
    # Physical rectangle half-extents and centers from Studio's three softboxes.
    # Only the positions matter here. Emission and materials stay in the renderer.
    def unit(v):
        return v / np.linalg.norm(v)

    target = np.asarray(rig["target"])
    back = unit(np.asarray(rig["eye"]) - target)
    right = unit(np.cross(rig["up"], back))
    vertical = np.cross(back, right)
    boxes = []
    for x, y, z, w, h in (
        (-1.3, 1.7, 1.0, 1.2, 0.8),
        (1.6, 0.1, 0.5, 0.21, 1.0),
        (0.3, 1.2, -1.4, 1.0, 0.24),
    ):
        center = x * right + y * vertical + z * back
        normal = unit(-center)
        horizontal = unit(np.cross(vertical, normal))
        up = np.cross(normal, horizontal)
        boxes.append(
            [center + i * w * horizontal + j * h * up for i in (-1, 1) for j in (-1, 1)]
        )
    return target + rig["span"] * np.asarray(boxes)


def panel_clearance(cameras, size, rig):
    """Lower bound on each emitter's distance outside every perspective frustum.

    Positive means a common separating plane was found for all four corners.
    A nonpositive bound is inconclusive, so the planner tries another placement.
    """
    eyes = np.asarray([v["eye"] for v in cameras])
    up = np.asarray([v["up"] for v in cameras])
    direction = np.asarray([v["target"] for v in cameras]) - eyes
    distance = np.linalg.norm(direction, axis=1, keepdims=True)
    forward = direction / distance
    right = np.cross(forward, up)
    half = forward * np.asarray([v["span"] for v in cameras])[:, None] / (2 * distance)
    horizontal = half * (size[0] / size[1])
    planes = np.stack(
        [-forward, up - half, -up - half, right - horizontal, -right - horizontal],
        axis=1,
    )
    planes /= np.linalg.norm(planes, axis=2, keepdims=True)
    offsets = _panels(rig)[None, :, :, :] - eyes[:, None, None, :]
    return np.einsum("njk,nipk->nijp", planes, offsets).min(axis=3).max(axis=2)


def fixed_lights(cameras, size):
    """Fit one world-space studio to the entire orbit before starting a worker."""
    first = cameras[0]
    target = np.array(first["target"])
    axis = (np.asarray(first["eye"]) - target) * [1.0, 1.0, 0.0]
    axis /= np.linalg.norm(axis)
    # Roll the tall side panel upwards. With this tilt and roll all 12
    # corners are above the center of the rig. Keep the cameras inside it.
    z = np.array([0.0, 0.0, 1.0])
    pitch, roll = map(math.radians, (18, 26))
    back = math.cos(pitch) * axis + math.sin(pitch) * z
    right = np.cross(z, axis)
    up = math.cos(roll) * np.cross(back, right) - math.sin(roll) * right
    radius = max(math.dist(c["eye"], c["target"]) for c in cameras)
    span = 1.25 * radius
    for lift in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
        center = target + lift * span * z
        rig = dict(
            eye=(center + span * back).tolist(),
            target=center.tolist(),
            up=up.tolist(),
            span=span,
        )
        bounds = panel_clearance(cameras, size, rig)
        if np.min(bounds) > 0.01 * first["span"]:
            return rig, bounds
    raise ValueError("no clear fixed lighting for this orbit")


def run(opts):
    from .ultra import sample

    source = json.loads(opts.stage.read_bytes())
    folder = opts.root.resolve()
    if not 1 <= opts.fps <= 120:
        raise ValueError("fps must be 1..120")
    folder.mkdir(exist_ok=True, parents=True)
    cameras, margin = plan(source, opts.size, opts.frames)
    request = dict(
        mode="studio",
        device="cuda",
        preset="precision",
        exposure=0.15,
        seed=402,
        spp=opts.spp,
        max_depth=16,
        outputs=["rgb"],
        timeout=1200,
        max_batch_samples=opts.batch,
        vram_mb=opts.vram,
        memory_mb=3072,
        tile_size=opts.size,
        checkpoint_every=12,
        denoise=True,
        smooth_angle=25,
        object_table="shared",
        views=cameras,
        size=opts.size,
        max_pixels=opts.size[0] * opts.size[1],
        context_bytes=1024,
    )
    framing = {}
    if opts.fixed:
        request["studio_rig"], bounds = fixed_lights(cameras, opts.size)
        framing = dict(
            panels_checked=int(bounds.size), min_panel_clearance=float(bounds.min())
        )
    (folder / "request.json").write_text(
        json.dumps(dict(request, scene="stage.json", out="frames"))
    )
    (folder / "stage.json").write_bytes(opts.stage.read_bytes())
    if opts.plan:
        print(
            json.dumps(
                dict(
                    views=len(cameras),
                    request=str(folder / "request.json"),
                    samples=len(cameras) * opts.size[0] * opts.size[1] * opts.spp,
                    min_projection_margin=margin,
                    **framing,
                )
            )
        )
        return
    handle = store.publish(source, folder / "store")["scene"]
    queue = Queue(folder / "queue")
    request["scene"] = handle
    readings = []
    stop = Event()
    monitor = Thread(target=sample, args=(stop, readings, folder), daemon=True)
    monitor.start()
    start = time.perf_counter()
    try:
        first = queue.apply(
            request,
            agent="motion",
            timeout=1400,
            broker=dict(workers=1, memory_mb=3584),
        )
    finally:
        stop.set()
        monitor.join()
    elapsed = time.perf_counter() - start
    assert first["status"] == "done", str(first)[:600]
    t = time.perf_counter()
    repeat = queue.apply(
        request,
        agent="motion-replay",
        timeout=120,
        broker=dict(workers=1, memory_mb=3584),
    )
    replay = time.perf_counter() - t
    assert (
        repeat["duplicate"]
        and repeat["job"] == first["job"]
        and not repeat["broker_runs"]
    )
    out = Path(first["out"])
    rows = json.loads((out / "render.json").read_bytes())["frames"]
    assert len(rows) == opts.frames
    stats = []
    images = []
    for i, r in enumerate(rows):
        assert r["backend"] == "cuda-studio" and r["size"] == opts.size
        assert (
            r["studio_plan"]["spp"] == opts.spp
            and r["studio_plan"]["denoiser"] == "optix"
        )
        np.testing.assert_allclose(
            r["camera"]["eye"], cameras[i]["eye"], rtol=0, atol=1e-9
        )
        img = out / str(i) / "rgb.png"
        with Image.open(img) as f:
            assert list(f.size) == opts.size
            rgb = f.convert("RGB")
            pixels = np.array(rgb)
            assert pixels.std() > 0
            border = np.concatenate(
                (pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1])
            )
            dark_edge = int(np.count_nonzero(border.max(axis=1) <= 2))
            if opts.fixed and dark_edge > len(border) * 0.02:
                raise ValueError(
                    f"unexpected dark border in fixed-light product frame {i}"
                )
            images.append(rgb)
            stats.append(
                dict(
                    i=i,
                    time=i / opts.fps,
                    eye=cameras[i]["eye"],
                    sha256=digest(img),
                    mean=float(pixels.mean()),
                    std=float(pixels.std()),
                    dark_edge_pixels=dark_edge,
                    seconds=r["seconds"],
                    reused=r["compiled_reused"],
                    shape_groups_reused=r["studio_plan"]["shape_groups_reused"],
                    shape_groups_built=r["studio_plan"]["shape_groups_built"],
                    checkpoint=r.get("frame_checkpoint"),
                )
            )
    distinct = len({x["sha256"] for x in stats})
    delta = [
        float(
            np.abs(np.asarray(img).astype(np.int16) - np.asarray(images[i - 1])).mean()
        )
        for i, img in enumerate(images)
    ]
    preview = folder / "orbit.webp"
    delays = [
        round((i + 1) * 1000 / opts.fps) - round(i * 1000 / opts.fps)
        for i in range(opts.frames)
    ]
    images[0].save(
        preview,
        save_all=True,
        append_images=images[1:],
        duration=delays,
        loop=0,
        quality=92,
        method=4,
    )
    with Image.open(preview) as f:
        assert f.is_animated and f.n_frames == opts.frames
        for i in range(f.n_frames):
            f.seek(i)
            f.load()
            assert f.info.get("duration") == delays[i]
    (folder / "frames.json").write_text(json.dumps(stats, indent=2))
    report = dict(
        schema="os-render/orbit-run/1",
        width=opts.size[0],
        height=opts.size[1],
        spp=opts.spp,
        cap=opts.batch,
        vram=opts.vram,
        passes=rows[0]["passes"],
        seconds=elapsed,
        fps=opts.fps,
        frames=len(images),
        unique_hashes=distinct,
        playback_seconds=sum(delays) / 1000,
        samples=opts.frames * int(np.prod(opts.size)) * opts.spp,
        backend="cuda-studio",
        denoiser="optix",
        attempts=first["attempt"],
        repeat_seconds=replay,
        repeat_broker_runs=repeat["broker_runs"],
        min_projection_margin=margin,
        lighting="fixed" if opts.fixed else "camera",
        compiled_reuse=sum(r["reused"] for r in stats),
        native_groups_reused=sum(r["shape_groups_reused"] for r in stats),
        native_groups_built=sum(r["shape_groups_built"] for r in stats),
        frame_time_p50_p95=np.percentile(
            [r["seconds"] for r in stats], [50, 95]
        ).tolist(),
        frame_checkpoints=sum(r["checkpoint"] == "rendered" for r in stats),
        mean_step_delta_p50=float(np.median(delta)),
        loop_delta=delta[0],
        webp_sha256=digest(preview),
        webp_bytes=preview.stat().st_size,
        trajectory_sha256=digest(folder / "request.json"),
        image_manifest=digest(folder / "frames.json"),
        **framing,
        peak_sample={
            k: max(r[k] for r in readings)
            for k in ("total_mib", "busy", "temperature", "watts")
        }
        if readings
        else None,
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--plan", action="store_true", help="only write stage.json and request.json"
    )
    p.add_argument(
        "--fixed",
        action="store_true",
        help="fit one fixed lighting rig outside all camera frustums",
    )
    p.add_argument("--batch", type=int, default=12000000)
    p.add_argument("--vram", type=int, default=3200)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--size", type=int, nargs=2, default=[1152, 648])
    p.add_argument("--spp", type=int, default=96)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(p.parse_args())
