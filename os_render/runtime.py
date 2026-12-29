"""Local capability checks, conservative preflight and error responses."""

import os
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from ._native import NativeTempError, temp_mode

CHANNELS = (
    "rgb",
    "linear",
    "depth",
    "object",
    "triangle",
    "world",
    "normal",
    "weights",
    "face",
    "cap",
    "visibility",
    "hits",
)


def channels(q):
    names = q.get("outputs", list(CHANNELS))
    if not isinstance(names, list) or not names or not set(names) <= set(CHANNELS):
        raise ValueError("outputs must be a nonempty list of " + ",".join(CHANNELS))
    return set(names)


def _gpu_devices():
    binary = shutil.which("nvidia-smi")
    if not binary:
        return []
    try:
        data = subprocess.check_output(
            [
                binary,
                "--query-gpu=index,uuid,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=4,
            text=True,
        )
        devices = [
            dict(index=int(i), token=uuid, name=n, total_mib=int(t), free_mib=int(f))
            for i, uuid, n, t, f in (row.split(", ") for row in data.splitlines())
        ]
        # Preserve the parent device mask. Never substitute a hardware UUID
        # for an inherited ordinal, since the CUDA enumeration may differ.
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if mask is None:
            return devices
        visible = []
        for token in mask.split(","):
            token = token.strip()
            match = [
                row
                for row in devices
                if str(row["index"]) == token
                or (token.startswith("GPU-") and row["token"].startswith(token))
            ]
            if len(match) != 1 or any(
                row["index"] == match[0]["index"] for row in visible
            ):
                break
            visible.append(dict(match[0], token=token))
        return visible
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def gpu_info():
    return [{k: v for k, v in row.items() if k != "token"} for row in _gpu_devices()]


def gpu_bindings(indices):
    """Explicit pool selection uses a dedicated subprocess per visible GPU."""
    if indices is None:
        return [(None, None)]
    if (
        not isinstance(indices, (list, tuple))
        or not indices
        or any(type(i) != int or i < 0 for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("gpu_indices requires distinct nonnegative integers")
    available = {row["index"]: row["token"] for row in _gpu_devices()}
    if not set(indices) <= available.keys():
        raise ValueError(
            "CUDA GPU index unavailable, run doctor and check visible devices"
        )
    return [(i, available[i]) for i in indices]


def diagnostic(e):
    msg = str(e)
    code = "INVALID_REQUEST"
    action = "correct request using capabilities"
    retry = False
    if isinstance(e, TimeoutError):
        code, action, retry = "TIMEOUT", "increase timeout or reduce work", True
    elif isinstance(e, InterruptedError):
        code, action = "CANCELLED", "resubmit without cancellation marker"
    elif isinstance(e, NativeTempError):
        code, action = (
            "NATIVE_TEMP_PATH",
            "set OS_RENDER_JIT_DIR to an existing writable absolute ASCII path before starting the worker",
        )
    elif isinstance(e, ImportError):
        code, action = (
            "MISSING_COMPONENT",
            "install matching wheel extras in a local environment",
        )
    elif "context budget" in msg:
        code, action, retry = (
            "CONTEXT_LIMIT",
            "supply a manifest directory (out, or report_dir for pick) or raise context_bytes",
            True,
        )
    elif "stale geometry" in msg:
        code, action = (
            "STALE_FRAME",
            "reload the exact rendered revision or render a fresh frame",
        )
    elif "lock camera and size" in msg:
        code, action = (
            "CAMERA_MISMATCH",
            "copy the full camera and size from the first frame",
        )
    elif "supply scene" in msg:
        code, action = (
            "SCENE_REQUIRED",
            "load a scene or pass an immutable scene handle",
        )
    elif "checksum" in msg or "integrity" in msg:
        code, action = (
            "INTEGRITY",
            "verify source bytes, rebuild in a fresh store or resubmit with reuse=false",
        )
    elif "capacity reached" in msg:
        code, action, retry = (
            "CAPACITY",
            "wait for an active job to finish then resubmit",
            True,
        )
    elif "lock busy" in msg:
        code, action, retry = (
            "QUEUE_BUSY",
            "check queue stats and retry after release",
            True,
        )
    elif "cuda requires" in msg:
        code, action = (
            "GPU_OUTPUTS",
            "use capabilities gpu for primary outputs or select device=cpu",
        )
    elif "memory" in msg.lower() and ("cuda" in msg.lower() or "gpu" in msg.lower()):
        code, action, retry = "GPU_MEMORY", "reduce sample batch or use cpu", True
    elif isinstance(e, MemoryError) or "budget" in msg:
        code, action, retry = "BUDGET", "reduce size, outputs or scene complexity", True
    elif isinstance(e, OSError):
        code, action = "IO", "check input and output paths"
    elif "cuda" in msg.lower():
        code, action = "GPU_UNAVAILABLE", "run doctor or request cpu"
    elif isinstance(e, RuntimeError):
        code, action = "BACKEND", "check backend via doctor"
    return dict(
        status="error",
        error=type(e).__name__,
        code=code,
        message=msg,
        retryable=retry,
        action=action,
    )


def pixel_limit(q):
    color_only = q.get("mode") == "studio" and channels(q) <= {"rgb", "linear"}
    maximum = q.get("max_pixels", 1_000_000)
    if type(maximum) is not int or maximum < 1:
        raise ValueError("max_pixels must be a positive integer")
    return min(16_777_216 if color_only else 4_000_000, maximum)


def _box(coords, w, h, label):
    if (
        not isinstance(coords, (tuple, list))
        or len(coords) != 4
        or any(type(i) is not int for i in coords)
        or not (0 <= coords[0] < coords[2] <= w and 0 <= coords[1] < coords[3] <= h)
    ):
        raise ValueError(f"{label} must be an integer box inside the frame")
    return coords


def check_step(q, step):
    if not isinstance(step, dict) or "snapshot_storage" in step:
        raise ValueError(
            "timeline steps must be objects with batch-level snapshot_storage"
        )
    if q.get("object_table") == "shared":
        if set(step) & {
            "scene",
            "views",
            "timeline",
            "object_table",
            "_label_ref",
        } or any(
            set(v) - {"matrix", "translate"} for v in step.get("patch", {}).values()
        ):
            raise ValueError(
                "shared object_table requires fixed labels and pose-only patches"
            )
    elif step.get("object_table") == "shared":
        raise ValueError("shared object_table must be set at batch level")
    for k in ("max_pixels", "memory_mb", "timeout", "vram_mb", "max_batch_samples"):
        if k in q and k in step and step[k] > q[k]:
            raise ValueError(f"step exceeds job {k} budget")


def preflight(meshes, q):
    w, h = q.get("size", [640, 480])
    if any(type(n) != int or n <= 0 for n in (w, h)):
        raise ValueError("invalid size")
    if w * h > pixel_limit(q):
        raise ValueError("pixel budget exceeded")
    if "region" in q:
        x0, y0, x1, y1 = _box(q["region"], w, h, "region")
        scale = q.get("scale", 2)
        if type(scale) is not int or scale < 1:
            raise ValueError("invalid scale")
        w, h = (x1 - x0) * scale, (y1 - y0) * scale
        if w * h > pixel_limit(q):
            raise ValueError("region pixel budget exceeded")
    if "crop" in q:
        _box(q["crop"], w, h, "crop")
    if "timeout" in q and (
        type(q["timeout"]) not in (int, float) or not 0 <= q["timeout"] < float("inf")
    ):
        raise ValueError("timeout must be finite and nonnegative")
    wanted = channels(q)
    mode = q.get("mode", "solid")
    device = q.get("device", "cpu")
    if device not in ("cpu", "auto", "cuda"):
        raise ValueError("invalid device")
    if q.get("storage", "npz") not in ("npz", "compressed", "npy"):
        raise ValueError("invalid storage")
    if q.get("object_table", "inline") not in ("inline", "indexed", "auto", "shared"):
        raise ValueError("invalid object_table")
    if q.get("object_table") == "shared" and not (
        "_label_ref" in q
        or q.get("op") == "dataset"
        or (q.get("op", "render") == "render" and ("views" in q or "timeline" in q))
    ):
        raise ValueError("shared object_table requires views, timeline or dataset")
    if q.get("snapshot_storage", "full") not in ("full", "delta"):
        raise ValueError("invalid snapshot_storage")
    if q.get("snapshot_storage") == "delta" and not (
        "timeline" in q or "_timeline_digest" in q
    ):
        raise ValueError("delta snapshot_storage requires a timeline")
    if "vram_mb" in q and (type(q["vram_mb"]) is not int or q["vram_mb"] < 1):
        raise ValueError("invalid vram_mb")
    if "memory_mb" in q and (
        type(q["memory_mb"]) not in (int, float)
        or not 0 <= q["memory_mb"] < float("inf")
    ):
        raise ValueError("invalid memory_mb")
    if mode != "studio" and (
        {
            "tile_size",
            "checkpoint_dir",
            "smooth_angle",
            "studio_rig",
            "denoise",
            "ordered_samples",
        }
        & q.keys()
    ):
        raise ValueError("requested Studio option in engineering mode")
    if "studio_rig" in q:
        from .studio import light_frame

        light_frame(q["studio_rig"])
    angle = q.get("smooth_angle", 0)
    if type(angle) not in (int, float) or not 0 <= angle <= 89:
        raise ValueError("smooth_angle must be between 0 and 89 degrees")
    if type(q.get("denoise", False)) is not bool:
        raise ValueError("denoise must be boolean")
    if q.get("denoise") and (device != "cuda" or "rgb" not in wanted):
        raise ValueError("denoise requires device=cuda and rgb")
    count = (
        meshes.triangle_count
        if hasattr(meshes, "triangle_count")
        else sum(len(m["triangles"]) for m in meshes)
    )
    vertices = (
        meshes.vertex_count
        if hasattr(meshes, "vertex_count")
        else sum(len(m["vertices"]) for m in meshes)
    )
    simple = mode == "studio" and wanted <= {"rgb", "linear"}
    ram = (
        w * h * (64 if simple else 600)
        + count * (900 if angle else 320)
        + vertices * 144
    )
    if q.get("denoise"):
        ram += w * h * 24
    geometry = (320_000_000 + count * 256 + vertices * 64 + 999999) // 1_000_000
    vram = geometry + (w * h * 192 + 999999) // 1_000_000
    plan = None
    if mode == "studio":
        from .checkpoint import schedule

        plan = schedule(q, w, h, geometry)
        if device != "cpu":
            try:
                plan = schedule(q, w, h, geometry, q.get("vram_mb", 4096))
            except MemoryError:
                plan["gpu_estimate_mb"] = None
        vram = geometry
    return dict(
        size=[w, h],
        objects=len(meshes),
        triangles=count,
        vertices=vertices,
        outputs=sorted(wanted),
        ram_estimate_mb=int(np.ceil(ram / 1e6)),
        gpu_base_estimate_mb=vram,
        studio_plan=plan,
        fits_ram_estimate=ram <= q.get("memory_mb", 1024) * 1e6,
    )


def validate(meshes, q):
    result = preflight(meshes, q)
    warnings = []
    for m in meshes:
        tri = m["vertices"][m["triangles"]]
        area = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        if not np.isfinite(area).all():
            raise ValueError("nonfinite geometry " + m["id"])
        count = int(np.sum(area == 0))
        if count:
            warnings.append(dict(id=m["id"], degenerate=count))
    return dict(**result, warnings=warnings[:32], warning_count=len(warnings))


def doctor(session, q):
    from . import EXAMPLE

    packages = {}
    for name in [
        "os-render",
        "numpy",
        "pillow",
        "trimesh",
        "manifold3d",
        "mitsuba",
        "drjit",
    ]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    result = dict(
        python=sys.version.split()[0],
        executable=sys.executable,
        platform=platform.platform(),
        cpu_count=os.cpu_count(),
        packages=packages,
        gpus=[] if q.get("device") == "cpu" else gpu_info(),
        disk_free=shutil.disk_usage(".").free,
        checks={},
    )
    from tempfile import TemporaryDirectory

    from . import Session

    device = q.get("device", "auto")
    if device not in ("cpu", "auto", "cuda"):
        raise ValueError("invalid device")
    checks = [("core", "solid", "cpu")]
    if packages["mitsuba"]:
        checks.append(("studio_cpu", "studio", "cpu"))
        if device != "cpu":
            checks.extend(
                [("cuda", "solid", "cuda"), ("studio_cuda", "studio", "cuda")]
            )
    for key, mode, d in checks:
        start = time.perf_counter()
        try:
            with TemporaryDirectory() as root:
                Session().request(
                    dict(
                        scene=EXAMPLE,
                        mode=mode,
                        device=d,
                        size=[64, 48],
                        spp=2,
                        out=root,
                        outputs=["linear"],
                    )
                )
                with np.load(Path(root) / "data.npz") as data:
                    rgb = data["linear"]
                    if not np.isfinite(rgb).all() or np.ptp(rgb) == 0:
                        raise RuntimeError("invalid probe frame")
            result["checks"][key] = dict(
                verified=True, seconds=round(time.perf_counter() - start, 5)
            )
        except Exception as e:
            result["checks"][key] = dict(verified=False, **diagnostic(e))
    ready = result["checks"]["core"]["verified"]
    if packages["mitsuba"]:
        ready &= result["checks"]["studio_cpu"]["verified"]
    if device == "cuda":
        ready &= all(
            result["checks"].get(k, {}).get("verified", False)
            for k in ["cuda", "studio_cuda"]
        )
    if packages["mitsuba"]:
        result["native_temp"] = temp_mode()
    result["status"] = "ready" if ready else "error"
    result["recommended_studio"] = (
        "cuda"
        if result["checks"].get("studio_cuda", {}).get("verified")
        else "cpu"
        if result["checks"].get("studio_cpu", {}).get("verified")
        else None
    )
    return result
