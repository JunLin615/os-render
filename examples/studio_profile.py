"""Profile CUDA Studio sample batches on a fixed set of representative cameras."""

import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

SCHEMA = "os-render/examples/studio-profile/1"
DEFAULT = 4194304
OPTIONS = {
    "scene",
    "size",
    "camera",
    "views",
    "device",
    "mode",
    "outputs",
    "max_pixels",
    "memory_mb",
    "vram_mb",
    "timeout",
    "seed",
    "spp",
    "passes",
    "preset",
    "exposure",
    "max_depth",
    "smooth_angle",
    "studio_rig",
    "tile_size",
    "max_batch_samples",
    "ordered_samples",
    "denoise",
    "checkpoint_every",
    "threads",
    "object_table",
    "context_bytes",
}


def _number(x, lo, hi, *, integer=True):
    if type(x) not in ((int,) if integer else (int, float)) or not lo <= x <= hi:
        raise ValueError(f"expected {'integer' if integer else 'number'} in {lo}..{hi}")
    return x


def plan(
    request,
    *,
    caps=None,
    views=None,
    repeats=2,
    max_samples=2_000_000_000,
    max_pilot_fraction=None,
    min_saving=0.1,
    max_mae=1.0,
    max_delta=32,
    trial="default",
):
    """No device, installation or scene access required."""
    if not isinstance(request, dict) or request.keys() - OPTIONS:
        raise ValueError(
            "expected an independent Studio request without out, timeline, edits or private fields"
        )
    if (
        request.get("mode") != "studio"
        or request.get("device") != "cuda"
        or request.get("outputs") != ["rgb"]
        or not isinstance(request.get("scene"), (str, dict))
    ):
        raise ValueError("requires scene, mode=studio, device=cuda and outputs=['rgb']")
    if not isinstance(trial, str) or not 1 <= len(trial) <= 128:
        raise ValueError("trial must be a nonempty name up to 128 characters")
    if "views" in request and "camera" in request:
        raise ValueError("use either views or camera")
    cameras = request.get("views", [request.get("camera")])
    if (
        not isinstance(cameras, list)
        or not 1 <= len(cameras) <= 512
        or not all(isinstance(c, dict) for c in cameras)
    ):
        raise ValueError("provide an explicit camera or 1..512 camera objects")
    if "views" not in request and request.get("object_table") == "shared":
        raise ValueError("shared labels require views")
    width, height = request["size"]
    limit = min(_number(request.get("max_pixels", 1_000_000), 1, 2**31), 16_777_216)
    pixels = _number(width, 1, limit) * _number(height, 1, limit)
    if pixels > limit:
        raise ValueError("pixel budget exceeded")
    _number(request["memory_mb"], 1, 2**31)
    _number(request["vram_mb"], 1, 2**31)
    _number(request.get("timeout", 120), 0.001, 86400, integer=False)
    _number(request.get("seed", 0), 0, 2**32 - 1)
    _number(request.get("checkpoint_every", 1), 1, 2**32)
    if request.get("object_table", "inline") not in (
        "inline",
        "auto",
        "indexed",
        "shared",
    ):
        raise ValueError("unknown object table")
    _number(repeats, 1, 8)
    _number(min_saving, 0, 1, integer=False)
    _number(max_mae, 0, 255, integer=False)
    _number(max_delta, 0, 255)
    _number(max_samples, 1, 2**60)
    if max_pilot_fraction is not None:
        _number(max_pilot_fraction, 0, 1024, integer=False)
    spp = _number(request["spp"], 1, 2**24)
    passes = _number(request.get("passes", 1), 1, spp)
    ordered = request.get("ordered_samples", False)
    if type(ordered) is not bool:
        raise ValueError("ordered_samples must be boolean")
    n = len(cameras)
    if views is None:
        views = [i * n // min(n, 3) for i in range(min(n, 3))]
    if (
        not isinstance(views, list)
        or not 1 <= len(views) <= 8
        or any(type(i) is not int or not 0 <= i < n for i in views)
        or len(set(views)) != len(views)
    ):
        raise ValueError("views must select 1..8 distinct zero-based input cameras")
    reference = _number(request.get("max_batch_samples", DEFAULT), 1, 2**28)
    ceiling = request.get("max_batch_samples", 2**28)
    if caps is None:
        caps = [v for v in (2400000, DEFAULT, 6000000, 12000000) if v <= ceiling]
    if not isinstance(caps, list) or len(caps) > 7:
        raise ValueError("at most seven additional sample caps")
    choices = [
        reference,
        *sorted(set(_number(c, 1, ceiling) for c in caps) - {reference}),
    ]
    reason = None
    if ordered or passes == spp:
        reason = "fixed sample order"
    elif len(choices) == 1:
        reason = "only one permitted cap"
    production = n * pixels * spp
    proposed = len(choices) * repeats * len(views) * pixels * (spp + 1)
    if (
        not reason
        and max_pilot_fraction is not None
        and proposed / production > max_pilot_fraction
    ):
        reason = "over pilot fraction"
    count = 0 if reason else len(choices) * repeats
    samples = 0 if reason else proposed
    return dict(
        reference=reference,
        reference_explicit="max_batch_samples" in request,
        caps=choices,
        indices=views,
        repeats=repeats,
        jobs=count,
        frames=count * len(views) * 2,
        primary_samples=samples,
        production_samples=production,
        qualify_samples_upper_bound=samples + production * (2 if count else 1),
        proposed_samples=proposed,
        max_pilot_fraction=max_pilot_fraction,
        pilot_fraction=samples / production,
        max_samples=max_samples,
        fits=samples <= max_samples,
        skip=reason,
        trial=trial,
        min_saving=min_saving,
        max_mae=max_mae,
        max_delta=max_delta,
    )


def _hardware(index):
    from os_render import Session

    with Session() as s:
        rows = s.request(dict(op="devices"))["gpus"]
    if index is not None:
        _number(index, 0, 2**31)
        rows = [r for r in rows if r["index"] == index]
    if not rows:
        raise RuntimeError(
            "CUDA profiling requires a visible NVIDIA device and nvidia-smi"
        )
    row = rows[0]
    driver = subprocess.check_output(
        [
            shutil.which("nvidia-smi"),
            "--id=" + str(row["index"]),
            "--query-gpu=driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    from os_render._publication import build_id

    return dict(
        index=row["index"],
        name=row["name"],
        total_mib=row["total_mib"],
        driver=driver,
        engine=version("os-render"),
        build=build_id(),
    )


def _write(root, name, value):
    from os_render import store

    body = store.canonical(value)
    path = root / name / (hashlib.sha256(body).hexdigest() + ".json")
    if not path.exists():
        try:
            store.atomic_file(path, lambda f: f.write(body))
        except PermissionError:
            if not path.exists():
                raise
    if path.read_bytes() != body:
        raise ValueError("profile integrity failure")
    return str(path)


def _jobs(request, config, hardware):
    from os_render import store

    cameras = request.get("views", [request.get("camera")])
    base = {k: v for k, v in request.items() if k not in ("views", "camera")}
    # Distinct driver / device / repeat / trial streams. All caps use the same
    # stream for one measurement. The production seed remains untouched.
    raw = store.canonical([SCHEMA, hardware, config["trial"], base.get("seed", 0)])
    base_seed = int.from_bytes(hashlib.sha256(raw).digest()[:4], "little")
    choices = config["caps"]
    for t in range(config["repeats"]):
        for cap in choices if not t % 2 else reversed(choices):
            frames = []
            for i in config["indices"]:
                seed = (base_seed + 2 * (t * 512 + i)) % 2**32
                frames.extend(
                    [
                        dict(camera=cameras[i], seed=seed, spp=1, passes=1),
                        dict(camera=cameras[i], seed=(seed + 1) % 2**32),
                    ]
                )
            yield (
                t,
                cap,
                dict(
                    base,
                    max_batch_samples=cap,
                    object_table="shared",
                    timeline=frames,
                    snapshot_storage="delta",
                    context_bytes=1024,
                ),
            )


def _difference(original, candidate, size):
    import numpy as np
    from PIL import Image

    # Decode one pair at a time. Keep integer difference buffers below
    # 1M pixels even for strips wider than a conventional image.
    with Image.open(original) as a, Image.open(candidate) as b:
        if (
            a.mode != "RGB"
            or b.mode != a.mode
            or list(a.size) != size
            or a.size != b.size
        ):
            raise ValueError("unexpected profile images")
        total = maximum = changed = 0
        step = max(1, min(128, 1_000_000 // a.width))
        for y in range(0, a.height, step):
            for x in range(0, a.width, 1_000_000):
                box = (x, y, min(x + 1_000_000, a.width), min(y + step, a.height))
                diff = np.abs(
                    np.asarray(a.crop(box), dtype=np.int16) - np.asarray(b.crop(box))
                )
                total += int(diff.sum())
                changed += int(np.any(diff, axis=2).sum())
                maximum = max(maximum, int(diff.max()))
        return dict(
            mae=total / (a.width * a.height * 3),
            max_delta=maximum,
            changed_pixels=changed,
        )


def _measure(queue, jobs, records, config, hardware):
    summaries = []
    ordered = sorted(
        zip(jobs, records, strict=True),
        key=lambda item: (item[0][0], item[0][1] != config["reference"]),
    )
    baseline = {}
    for (repeat, cap, q), status in ordered:
        if status["status"] != "done":
            raise RuntimeError(
                f"profile job {status['job']} ended in {status['status']}"
            )
        state = queue.status(status["job"])
        latest = queue.history(status["job"])["runs"][-1]
        if latest["gpu_index"] != hardware["index"]:
            raise RuntimeError("different GPU executed the pilot")
        folder = Path(state["out"])
        frames = json.loads((folder / "render.json").read_bytes())["frames"]
        if len(frames) != len(q["timeline"]):
            raise ValueError("incomplete profile job")
        for j, index in enumerate(config["indices"]):
            step = 2 * j + 1
            row = frames[step]
            layout = row["studio_plan"]
            path = folder / str(step) / "rgb.png"
            if (
                row["backend"] != "cuda-studio"
                or layout["spp"] != q["spp"]
                or row["size"] != q["size"]
                or frames[step - 1]["camera"] != row["camera"]
            ):
                raise RuntimeError("unexpected pilot format")
            rec = dict(
                repeat=repeat,
                view=index,
                cap=cap,
                job=status["job"],
                frame=step,
                compiled_reused=row["compiled_reused"],
                seconds=row["seconds"],
                passes=row["passes"],
                restored_samples=layout["resumed_tile_passes"],
                tile_size=layout["tile_size"],
                estimate_mb=layout["gpu_estimate_mb"],
            )
            if cap == config["reference"]:
                baseline[repeat, index] = (path, row)
                rec.update(mae=0.0, max_delta=0, relative=1.0)
            else:
                original, ref = baseline[repeat, index]
                if ref["camera"] != row["camera"]:
                    raise ValueError("unequal cameras")
                diff = _difference(original, path, q["size"])
                rec.update(
                    mae=diff["mae"],
                    max_delta=diff["max_delta"],
                    relative=row["seconds"] / max(1e-9, ref["seconds"]),
                )
            summaries.append(rec)
    return summaries


def choose(config, observations):
    base = winner = config["reference"]
    if config["skip"]:
        return dict(cap=base, changed=False, reason=config["skip"], trials=[])
    summaries = []
    complete = all(
        r["seconds"] > 0 and not r["restored_samples"] and r["compiled_reused"]
        for r in observations
        if r["cap"] == base
    )
    best = 1.0
    expected = {(i, v) for i in range(config["repeats"]) for v in config["indices"]}
    reference_plan = {
        (r["repeat"], r["view"]): (r["passes"], r["tile_size"])
        for r in observations
        if r["cap"] == base
    }
    for cap in config["caps"]:
        rows = [r for r in observations if r["cap"] == cap]
        if (
            len(rows) != len(expected)
            or {(r["repeat"], r["view"]) for r in rows} != expected
        ):
            raise ValueError("missing or repeated trial")
        valid = complete and all(
            r["seconds"] > 0 and not r["restored_samples"] and r["compiled_reused"]
            for r in rows
        )
        ratio = statistics.median(r["relative"] for r in rows)
        mae = max(r["mae"] for r in rows)
        delta = max(r["max_delta"] for r in rows)
        quality = mae <= config["max_mae"] and delta <= config["max_delta"]
        # Memory or passes can bind before the proposed maximum. A faster
        # sample of the same schedule is timing noise, not a new plan.
        different = any(
            reference_plan[r["repeat"], r["view"]] != (r["passes"], r["tile_size"])
            for r in rows
        )
        summaries.append(
            dict(
                cap=cap,
                valid_timing=valid,
                different_schedule=different,
                quality=quality,
                median_seconds=statistics.median(r["seconds"] for r in rows),
                relative=ratio,
                worst_mae=mae,
                max_delta=delta,
                estimate_mb=max(r["estimate_mb"] for r in rows),
            )
        )
        if (
            different
            and valid
            and quality
            and ratio < best
            and ratio <= 1.0 - config["min_saving"]
        ):
            best = ratio
            winner = cap
    return dict(
        cap=winner,
        changed=winner != base,
        reason="measured" if winner != base else "retain reference",
        trials=summaries,
    )


def _queue_path(root, hardware):
    # Rebuilds and driver changes can alter the production image without
    # changing the user request, which must keep its original seed.
    from os_render import store

    fingerprint = hashlib.sha256(store.canonical(hardware)).hexdigest()[:16]
    return root / f"gpu-{hardware['index']}-{fingerprint}"


def _pool(root, hardware, memory):
    from os_render.durable import Queue

    return (
        Queue(_queue_path(root, hardware)),
        dict(workers=1, memory_mb=memory, gpu_indices=[hardware["index"]]),
    )


def profile(
    request, root, *, device_index=None, agent="studio-profile", timeout=1800, **options
):
    from os_render import store
    from os_render._publication import validate

    config = plan(request, **options)
    if not config["fits"]:
        raise ValueError(
            "pilot exceeds max_samples, reduce repeats, views or cap count"
        )
    hardware = _hardware(device_index)
    root = Path(root).resolve()
    scene = request["scene"]
    if not store.is_handle(scene):
        scene = store.publish(scene, root / "scenes")["scene"]
    base = dict(request, scene=scene)
    # Guard the complete caller request even when ordered sampling skips
    # the pilot or only a small subset of cameras will be measured.
    validate(base)
    observations = []
    result = {"accepted": 0, "duplicates": 0, "broker_runs": 0}
    if not config["skip"]:
        queue, broker = _pool(root, hardware, request["memory_mb"])
        jobs = list(_jobs(base, config, hardware))
        result = queue.apply_many(
            [q for _, _, q in jobs], agent=agent, broker=broker, timeout=timeout
        )
        observations = _measure(queue, jobs, result["jobs"], config, hardware)
    selection = choose(config, observations)
    chosen = base.copy()
    if selection["changed"]:
        chosen["max_batch_samples"] = selection["cap"]
    data = dict(
        schema=SCHEMA,
        hardware=hardware,
        plan=config,
        measurements=observations,
        selection=selection,
        request=chosen,
    )
    path = _write(root, "profiles", data)
    return dict(
        profile=path,
        queue=str(_queue_path(root, hardware)),
        cap=selection["cap"],
        changed=selection["changed"],
        reason=selection["reason"],
        accepted=result["accepted"],
        duplicates=result["duplicates"],
        broker_runs=result["broker_runs"],
        primary_samples=config["primary_samples"],
        trials=selection["trials"],
    )


def _load(profile):
    path = Path(profile).resolve()
    payload = path.read_bytes()
    if (
        path.parent.name != "profiles"
        or hashlib.sha256(payload).hexdigest() != path.stem
    ):
        raise ValueError("profile integrity failure")
    data = json.loads(payload)
    if data["schema"] != SCHEMA or data["hardware"] != _hardware(
        data["hardware"]["index"]
    ):
        raise RuntimeError("device or build mismatch, run profile again")
    return path.parent.parent, data


def _request(data, reference):
    if type(reference) is not bool:
        raise ValueError("reference must be boolean")
    request = data["request"].copy()
    if reference:
        if data["plan"]["reference_explicit"]:
            request["max_batch_samples"] = data["plan"]["reference"]
        else:
            request.pop("max_batch_samples", None)
    return request


def apply(profile, *, agent="studio-production", timeout=1800, reference=False):
    root, data = _load(profile)
    request = _request(data, reference)
    queue, broker = _pool(root, data["hardware"], request["memory_mb"])
    state = queue.apply(request, agent=agent, broker=broker, timeout=timeout)
    if state["status"] != "done":
        raise RuntimeError(f"production job {state['job']} ended in {state['status']}")
    frames = len(request.get("views", [None]))
    out = Path(state["out"])
    plans = set()
    for i in range(frames):
        folder = out / str(i) if "views" in request else out
        row = json.loads((folder / "frame.json").read_bytes())
        layout = row["studio_plan"]
        if (
            row["backend"] != "cuda-studio"
            or row["size"] != request["size"]
            or layout["gpu_estimate_mb"] > request["vram_mb"]
            or layout["spp"] != request["spp"]
        ):
            raise RuntimeError(
                "unexpected production backend, size, memory or sample count"
            )
        plans.add((tuple(layout["tile_size"]), layout["passes"]))
    summary = {
        k: state[k]
        for k in ("job", "attempt", "out", "publication", "duplicate", "broker_runs")
    }
    return dict(summary, frames=frames, backend="cuda-studio", schedules=len(plans))


def audit(profile):
    """Read only completed, verified products. Never submit missing baseline work."""
    from os_render._publication import build_id, digest, encode, validate

    root, data = _load(profile)
    request = data["request"]
    folder = _queue_path(root, data["hardware"])
    if not (folder / ".os-render-queue-v1").is_file():
        raise ValueError("run apply before audit")
    queue, _ = _pool(root, data["hardware"], request["memory_mb"])

    def finished(reference):
        q = validate(_request(data, reference))
        job = digest(build_id() + encode(q))
        try:
            state = queue.status(job, verify=True)
        except KeyError:
            state = None
        if not state or state["status"] != "done":
            raise ValueError(
                f"requires successful apply with reference={str(reference).lower()} for {job}"
            )
        return dict(job=job, out=state["out"], publication=state["publication"])

    candidate = finished(False)
    n = len(request.get("views", [None]))
    if not data["selection"]["changed"]:
        return dict(**candidate, selected="reference", frames=n, compared=False)
    baseline = finished(True)
    if baseline["job"] == candidate["job"]:
        raise ValueError("identical jobs with a changed plan")
    config = data["plan"]
    rows = []
    rejected = []
    for i in range(n):
        suffix = Path(str(i)) / "rgb.png" if "views" in request else Path("rgb.png")
        diff = _difference(
            Path(baseline["out"]) / suffix,
            Path(candidate["out"]) / suffix,
            request["size"],
        )
        if diff["mae"] > config["max_mae"] or diff["max_delta"] > config["max_delta"]:
            rejected.append(i)
        rows.append(diff)
    return dict(
        **(baseline if rejected else candidate),
        compared=True,
        frames=n,
        selected="reference" if rejected else "candidate",
        candidate_job=candidate["job"],
        reference_job=baseline["job"],
        rejected_frames=len(rejected),
        first_rejections=rejected[:16],
        worst_mae=max(r["mae"] for r in rows),
        average_mae=statistics.mean(r["mae"] for r in rows),
        max_delta=max(r["max_delta"] for r in rows),
        changed_pixels=sum(r["changed_pixels"] for r in rows),
        changed_frames=sum(r["changed_pixels"] > 0 for r in rows),
    )


def _budget(config, max_total_samples, on_budget):
    _number(max_total_samples, 1, 2**62)
    if on_budget not in ("reference", "reject"):
        raise ValueError("on_budget must be reference or reject")
    bound = config["qualify_samples_upper_bound"]
    production = config["production_samples"]
    if bound <= max_total_samples and config["fits"]:
        action = "reference" if not config["jobs"] else "qualify"
        reserved = bound
    elif on_budget == "reference" and production <= max_total_samples:
        action = "reference"
        reserved = production
    else:
        action = "reject"
        reserved = 0
    return dict(
        action=action,
        reserved=reserved,
        original_upper_bound=bound,
        max_total_samples=max_total_samples,
        reference_only_due_to_budget=action == "reference" and reserved < bound,
    )


def qualify(
    request,
    root,
    *,
    max_total_samples,
    on_budget="reject",
    device_index=None,
    agent="studio-qualify",
    timeout=1800,
    **options,
):
    """Publish only an audited selection, reserving for the worst case up front.

    A bound counts nominal primary samples, including warmups and any baseline.
    It is independent of cache hits and does not price retries, rays or wall time.
    """
    _number(timeout, 0.001, 86400, integer=False)
    config = plan(request, **options)
    production = config["production_samples"]
    budget = _budget(config, max_total_samples, on_budget)
    if budget["action"] == "reject":
        raise ValueError(
            "qualification exceeds max_total_samples or max_samples, use plan or request on_budget=reference if the reference fits"
        )
    if budget["reference_only_due_to_budget"]:
        options["max_pilot_fraction"] = 0
        config = plan(request, **options)
        if config["jobs"] or config["qualify_samples_upper_bound"] != production:
            raise ValueError("reference-only plan unavailable")
    start = time.monotonic()

    def remaining():
        seconds = timeout - (time.monotonic() - start)
        if seconds <= 0:
            raise TimeoutError(
                "qualification deadline reached before starting next phase"
            )
        return seconds

    pilot = profile(
        request,
        root,
        device_index=device_index,
        agent=agent,
        timeout=remaining(),
        **options,
    )
    path = pilot["profile"]
    stages = {}
    for key in ("reference", "candidate") if pilot["changed"] else ("reference",):
        before = time.monotonic()
        result = apply(
            path, agent=agent, timeout=remaining(), reference=key == "reference"
        )
        stages[key] = dict(
            job=result["job"],
            attempt=result["attempt"],
            duplicate=result["duplicate"],
            broker_runs=result["broker_runs"],
            seconds=time.monotonic() - before,
        )
    before = time.monotonic()
    selection = audit(path)
    if selection["job"] != stages[selection["selected"]]["job"]:
        raise RuntimeError("audit did not match completed production jobs")
    nominal = pilot["primary_samples"] + len(stages) * production
    if nominal > budget["reserved"]:
        raise RuntimeError("unexpected production schedule")
    return dict(
        **selection,
        profile=path,
        pilot=pilot,
        stages=stages,
        budget=dict(**budget, nominal_samples=nominal),
        audit_seconds=time.monotonic() - before,
        seconds=time.monotonic() - start,
    )


def dispatch(op, **args):
    if op == "capabilities":
        return dict(
            schema=SCHEMA,
            operations=["capabilities", "plan", "profile", "apply", "audit", "qualify"],
            qualification=dict(
                op="qualify",
                required=["request", "root", "max_total_samples"],
                estimate="plan.qualify_samples_upper_bound",
                on_budget=["reject", "reference"],
                result="selected, out and job are the audited selection",
            ),
            backend="cuda-studio",
            limits=dict(views=8, repeats=8, caps=8, max_samples=2_000_000_000),
            thresholds=dict(max_mae=1.0, max_delta=32, min_saving=0.1),
            budget="max_samples rejects oversized pilots. max_pilot_fraction skips oversized pilots and retains the reference.",
            audit_steps=[
                dict(op="apply", profile="{profile}"),
                dict(op="apply", profile="{profile}", reference=True),
                dict(op="audit", profile="{profile}"),
            ],
            metric="maximum per-image mean absolute 8-bit channel error against reference and median paired frame time ratio",
            example=dict(
                op="plan",
                root="out/profiles",
                request=dict(
                    mode="studio",
                    device="cuda",
                    size=[320, 200],
                    scene=dict(objects=[dict(id="part", box=[4, 2, 1])]),
                    camera=dict(view="iso"),
                    outputs=["rgb"],
                    memory_mb=1024,
                    vram_mb=2048,
                    spp=8,
                    seed=7,
                ),
                caps=[128000, 256000],
                repeats=2,
            ),
        )
    if op == "plan":
        for k in ("agent", "timeout", "root", "device_index"):
            args.pop(k, None)
        on_budget = args.pop("on_budget", "reject")
        if "max_total_samples" in args:
            limit = args.pop("max_total_samples")
            config = plan(**args)
            return dict(**config, qualification=_budget(config, limit, on_budget))
        if on_budget != "reject":
            raise ValueError("specify max_total_samples to plan a budget fallback")
        return plan(**args)
    if op == "qualify":
        return qualify(**args)
    if op == "profile":
        return profile(**args)
    if op == "apply":
        return apply(**args)
    if op == "audit":
        return audit(**args)
    raise ValueError("request capabilities for supported operations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", nargs="?", type=Path)
    p.add_argument("--unpacked", type=Path)
    args = p.parse_args()
    try:
        if args.unpacked:
            entry = args.unpacked.resolve(strict=True)
            if (
                entry.name != "run.py"
                or not (entry.parent / "os_render" / "__init__.py").is_file()
            ):
                raise ValueError("expected unpacked OS Render run.py")
            sys.path.insert(0, str(entry.parent))
        payload = args.file.read_bytes() if args.file else sys.stdin.buffer.read()
        answer = dispatch(**json.loads(payload))
        print(json.dumps(dict(status="ok", result=answer), allow_nan=False))
    except Exception as exc:
        print(
            json.dumps(
                dict(
                    status="error",
                    code="PROFILE_FAILED",
                    error=type(exc).__name__,
                    message=str(exc)[:2048],
                    retryable=isinstance(exc, TimeoutError),
                    action="check plan, local device and job status before retrying",
                )
            )
        )
        sys.exit(2)
