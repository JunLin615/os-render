"""Exercise an installed command through public messages only, with an analytic oracle."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from threading import Timer


def moved(point, axis, offset):
    result = list(point)
    result[axis] += offset
    return result


def test_scene(child, root, tag, seed, device):
    # The agent is given unordered cameras and target IDs. Keep the expected
    # camera indexes and depths in the checker, outside the request stream.
    rng = random.Random(seed + tag)
    center = [(rng.randrange(-10000, 10001) / 8) for _ in range(3)]
    size = [rng.randrange(15, 39) / 16.0 for _ in range(3)]
    target = f"sensor-{rng.getrandbits(48):012x}"
    faces = [(axis, d) for axis in range(3) for d in (-1, 1)]
    gap = faces[tag % 6]
    next_gap = faces[(tag + 1 + 2 * (tag % 2)) % 6]
    rng.shuffle(faces)
    cameras = []
    objects = [dict(id=target, box=size, translate=center)]
    panels = {}
    for axis, sign in faces:
        up = [0, 0, 0]
        up[(axis + 1) % 3] = 1
        cameras.append(
            dict(eye=moved(center, axis, sign * 32), target=center, up=up, span=10)
        )
        full = moved(center, axis, sign * 4)
        apart = moved(full, (axis + 1) % 3, 14)
        box = [9, 9, 9]
        box[axis] = 0.5
        name = f"shutter-{rng.getrandbits(40):010x}"
        panels[axis, sign] = (name, full, apart)
        objects.append(
            dict(id=name, box=box, translate=apart if (axis, sign) == gap else full)
        )
    rng.shuffle(objects)
    sub = f"trial-{tag}"
    audit = []

    def ask(message, error=None):
        body = (json.dumps(message, allow_nan=False) + "\n").encode()
        child.stdin.write(body)
        child.stdin.flush()
        raw = child.stdout.readline()
        if not raw:
            raise RuntimeError("render service exited")
        reply = json.loads(raw)
        audit.append(
            dict(
                op=message["op"],
                request=len(body),
                reply=len(raw),
                error=reply.get("code"),
            )
        )
        if error:
            assert audit[-1]["error"] == error, str(reply)[:340]
        else:
            assert "error" not in reply, str(reply)[:340]
        return reply

    scene = dict(objects=objects)
    ask(dict(op="load", scene=scene))
    scan = dict(
        op="scan",
        targets=[target],
        views=cameras,
        device=device,
        size=[128, 128],
        max_views=1,
        min_pixels=5,
        context_bytes=4096,
    )

    def locate(face):
        data = ask(scan)
        assert data["visible"] == 1 and len(data["results"]) == 1
        result = data["results"][0]
        assert result["view"] == faces.index(face) and result["status"] == "visible"
        hit = result["pick"]
        assert hit["status"] == "ok" and hit["id"] == target
        axis, sign = face
        expect = 32 - size[axis] / 2
        point = hit["mesh_point_mm"]
        error = max(
            abs(point[axis] - center[axis] - sign * size[axis] / 2),
            abs(hit["distance_mm"] - expect),
        )
        assert error < 1e-8 and all(
            abs(x - c) <= s / 2 + 1e-8 for x, c, s in zip(point, center, size)
        )
        assert abs(sum(hit["weights"]) - 1) < 1e-10
        assert data["views"][0]["backend"] == device and not data["fallback"]
        return result, error, data["views"][0]["backend"]

    first, err1, backend = locate(gap)
    before = sub + "/before"
    frame = ask(
        dict(
            op="render",
            camera=cameras[first["view"]],
            size=scan["size"],
            device=device,
            out=before,
            outputs=["depth", "object", "triangle"],
        )
    )
    assert frame["backend"] == ("cuda-primary" if device == "cuda" else "cpu")
    recast = dict(op="pick", out=before, pixel=first["pixel"])
    assert ask(recast)["id"] == target
    name, full, apart = panels[gap]
    ask(dict(op="patch", patch={name: dict(translate=full)}))
    ask(recast, error="STALE_FRAME")
    closed = ask(scan)["results"][0]
    assert closed["status"] == "not_seen" and "pick" not in closed
    follow = closed["next"]
    assert follow == dict(op="observe", id=target)
    reply = ask(
        dict(
            follow,
            out=sub + "/reveal",
            size=[96, 96],
            probe_size=48,
            probes=8,
            max_images=1,
            context_bytes=1024,
        )
    )
    evidence = json.loads((root / reply["manifest"]).read_bytes())
    assert evidence["target"] == target and evidence["estimated_coverage"] > 0
    natural = [c for c in evidence["candidates"] if c["action"] == "natural"]
    assert natural and all(c["pixels"] == 0 for c in natural)
    assert len(evidence["views"]) == 1 and evidence["views"][0]["action"] in {
        "cut",
        "isolate",
    }
    # Showing a cutaway must leave the shared engineering scene unchanged.
    assert ask(scan)["visible"] == 0
    name, full, apart = panels[next_gap]
    ask(dict(op="patch", patch={name: dict(translate=apart)}))
    second, err2, backend2 = locate(next_gap)
    assert first["view"] != second["view"] and backend == backend2
    # An exactly coincident second part cannot provide a unique CAD point.
    twin = target + "-twin"
    tied = dict(
        objects=[dict(id=s, box=size, translate=center) for s in (target, twin)]
    )
    ask(dict(op="load", scene=tied))
    tied_result = ask(dict(scan, targets=[target, twin]))
    hits = [r["pick"] for r in tied_result["results"] if r["status"] == "visible"]
    assert hits and all(
        x["status"] == "ambiguous"
        and {v["id"] for v in x["candidates"]} == {target, twin}
        for x in hits
    )
    ask(dict(op="unload"))
    return dict(
        case=tag,
        first=first["view"],
        second=second["view"],
        target=target,
        backend=backend,
        max_error_mm=max(err1, err2),
        reveal=evidence["views"][0]["action"],
        observed_fraction=evidence["estimated_coverage"],
        ambiguous=len(hits),
        messages=len(audit),
        input_bytes=sum(a["request"] for a in audit),
        reply_bytes=sum(a["reply"] for a in audit),
        max_reply_bytes=max(a["reply"] for a in audit),
        stale=sum(a["error"] == "STALE_FRAME" for a in audit),
    )


def run(root, device, seed, cases, argv):
    if not 1 <= cases <= 1024:
        raise ValueError("cases must be between 1 and 1024")
    if argv is not None and (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(s, str) and s for s in argv)
    ):
        raise ValueError("--argv must be a nonempty command array")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    exe = argv or [sys.executable, "-I", "-B", "-m", "os_render"]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    recipe = json.loads(
        subprocess.check_output(
            exe + ["capabilities", "observe"], cwd=root, env=env, timeout=60
        )
    )
    assert recipe["entry"] == ["serve"]
    start = time.monotonic()
    with (root / "diagnostic.log").open("wb") as err:
        child = subprocess.Popen(
            exe + recipe["entry"],
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        )
        guard = Timer(120 + 10 * cases, child.kill)
        guard.daemon = True
        guard.start()
        try:
            results = [test_scene(child, root, i, seed, device) for i in range(cases)]
            child.stdin.close()
            assert child.wait(timeout=60) == 0
        finally:
            guard.cancel()
            if child.poll() is None:
                child.kill()
                child.wait()
            child.stdin.close()
            child.stdout.close()
    record = root / "cases.json"
    record.write_bytes(json.dumps(results, indent=2, allow_nan=False).encode())
    summary = dict(
        seed=seed,
        cases=cases,
        device=device,
        seconds=time.monotonic() - start,
        verified_openings=2 * cases,
        stale_rejections=sum(d["stale"] for d in results),
        closed_unchanged=cases,
        ties=cases,
        actions={a: sum(x["reveal"] == a for x in results) for a in ("cut", "isolate")},
        max_error_mm=max(x["max_error_mm"] for x in results),
        messages=sum(d["messages"] for d in results),
        input_bytes=sum(d["input_bytes"] for d in results),
        reply_bytes=sum(d["reply_bytes"] for d in results),
        max_reply_bytes=max(d["max_reply_bytes"] for d in results),
        records_sha256=hashlib.sha256(record.read_bytes()).hexdigest(),
    )
    (root / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=9231)
    p.add_argument("--cases", type=int, default=12)
    p.add_argument(
        "--argv", type=json.loads, help="optional absolute install.command JSON array"
    )
    run(**vars(p.parse_args()))
