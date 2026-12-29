"""Black-box archive checks and offline cold/reuse installation. Standard library only."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_unicode(python, planner):
    entry = {
        "scene": {"store": "记录 场景", "scene_id": "a" * 64},
        "outputs": ["object"],
    }
    msg = {
        "op": "apply_many",
        "agent": "装配线 甲",
        "requests": [
            dict(entry, patch={"压圈-A": {"translate": [x, 0, 0]}}) for x in range(2)
        ],
    }
    body = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    for prefix in (b"", bytes.fromhex("efbbbf")):
        result = subprocess.run(
            [str(python), "-I", "-B", "-S", str(planner)],
            input=prefix + body,
            capture_output=True,
            timeout=60,
            check=True,
        )
        reply = json.loads(result.stdout)
        assert reply["status"] == "ok" and reply["control"]["agent"] == msg["agent"]
        (job,) = reply["control"]["requests"]
        assert job["scene"] == entry["scene"] and job["timeline"] == [
            {"patch": q["patch"]} for q in msg["requests"]
        ]
        assert reply["positions"] == [[0, 0], [0, 1]]


def check_queue(cmd, python, planner, folder, device):
    """Raw UTF-8 messages, including executable paths, jobs, snapshots and labels."""
    folder.mkdir()

    def exchange(argv, messages):
        lines = [json.dumps(m, ensure_ascii=False, allow_nan=False) for m in messages]
        body = ("\ufeff" + "\n".join(lines) + "\n").encode("utf-8")
        result = subprocess.run(
            argv, input=body, capture_output=True, cwd=folder, timeout=180
        )
        if result.returncode:
            raise RuntimeError((result.stdout + result.stderr)[-1200:])
        values = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(values) == len(lines) and all(
            row.get("status") != "error" for row in values
        ), values
        return values

    pin = "压圈 A"
    base = "导轨 B"
    scene = dict(
        objects=[
            dict(id=base, box=[16, 8, 1]),
            dict(id=pin, box=[2, 2, 2], translate=[-2, 0, 1.5]),
        ]
    )
    [pub] = exchange(
        cmd + ["serve"],
        [dict(op="publish", store=str(folder / "场景 库"), scene=scene)],
    )
    render = dict(
        scene=pub["scene"],
        device=device,
        outputs=["depth", "object"],
        memory_mb=1024,
        size=[160, 100],
        camera=dict(
            eye=[0, 0, 12], target=[0, 0, 0], up=[0, 1, 0], span=10, perspective=False
        ),
    )
    request = dict(
        op="apply_many",
        agent="机台 01",
        broker=dict(workers=1, memory_mb=2048),
        reset={pin: dict(translate=[-2, 0, 1.5])},
        requests=[
            render,
            dict(render, patch={pin: dict(translate=[2, 0, 1.5])}),
            render,
        ],
    )
    [plan] = exchange([str(python), "-I", "-B", "-S", str(planner)], [request])
    assert plan["positions"] == [[0, 0], [0, 1], [0, 2]]
    route = cmd + ["queue", "client", str(folder / "队列")]
    first, again = exchange(route, [plan["control"], plan["control"]])
    assert (
        first["counts"] == again["counts"] == {"done": 1} and again["duplicates"] == 1
    )
    job = first["jobs"][0]["job"]
    assert job == again["jobs"][0]["job"]
    [state] = exchange(route, [dict(op="status", job=job, verify=True)])
    assert state["status"] == "done" and state["attempt"] == 1
    root = Path(state["out"])
    frames = [root / str(i) for i in range(3)]
    hits = exchange(
        cmd + ["serve"],
        [
            dict(op="pick", scene=str(d / "scene.json"), out=str(d), pixel=[57, 48])
            for d in frames
        ],
    )
    assert [hit["id"] for hit in hits] == [pin, base, pin], hits
    for hit, value in zip(hits, [9.5, 11.5, 9.5], strict=True):
        assert hit["status"] == "ok" and abs(hit["depth"] - value) < 1e-6
    actual = [json.loads((d / "frame.json").read_bytes())["backend"] for d in frames]
    assert actual == [("cuda-primary" if device == "cuda" else "cpu")] * 3
    return dict(
        backends=actual,
        attempt=state["attempt"],
        deduplicated=again["duplicates"],
        ids=[hit["id"] for hit in hits],
        depth_mm=[hit["depth"] for hit in hits],
    )


def client(folder, root, cmd, kind):
    # Start from the machine-readable manifest and use only the installed files.
    manifest = json.loads((folder / "artifacts.json").read_bytes())
    [row] = [x for x in manifest["artifacts"] if x["kind"] == kind]

    def expand(target):
        replacements = {
            "{install.command[0]}": cmd[0],
            "{install.command[-1]}": cmd[-1],
            "{installed_python}": cmd[0],
            row["file"]: str(folder / row["file"]),
            "python": sys.executable,
        }
        return [replacements.get(v, v) for v in row[target]]

    def execute(args, messages):
        payload = "\ufeff" + "".join(
            json.dumps(x, ensure_ascii=False) + "\n" for x in messages
        )
        run = subprocess.run(
            args,
            cwd=root,
            input=payload.encode("utf-8"),
            capture_output=True,
            timeout=240,
        )
        if run.returncode:
            raise RuntimeError((run.stdout + run.stderr)[-1500:])
        values = [json.loads(line) for line in run.stdout.splitlines()]
        assert len(values) == len(messages), values
        return values

    [meta] = execute(expand("discover"), [row["input"]])
    return meta, expand, execute


def check_profile(folder, root, role, cmd, device):
    meta, expand, execute = client(folder, root, cmd, "studio-profile")
    assert meta["result"]["backend"] == "cuda-studio"
    assert "qualify" in meta["result"]["operations"]
    request = meta["result"]["example"]
    request["root"] = str(root / ("采样 " + role))
    request["request"]["scene"]["objects"][0]["id"] = "固定 构件"
    request.update(caps=[128000], repeats=1, max_mae=0.0, max_delta=0)
    [plan] = execute(expand("discover"), [request])
    assert plan["result"]["jobs"] == 2 and not Path(request["root"]).exists()
    report = dict(planned=plan["result"]["primary_samples"])
    if device == "cuda":
        command = expand("entry" if role == "portable" else "unpack")
        [trial] = execute(command, [dict(request, op="profile")])
        value = trial["result"]
        assert value["accepted"] == 2 and not value["changed"]
        apply = dict(op="apply", profile=value["profile"])
        [first] = execute(command, [apply])
        [second] = execute(command, [apply])
        assert not first["result"]["duplicate"] and second["result"]["duplicate"]
        assert not second["result"]["broker_runs"]
        [audit] = execute(command, [dict(apply, op="audit")])
        assert audit["result"]["job"] == first["result"]["job"]
        assert not audit["result"]["compared"]
        [joined] = execute(
            command,
            [
                dict(
                    request,
                    op="qualify",
                    max_total_samples=plan["result"]["qualify_samples_upper_bound"],
                )
            ],
        )
        assert joined["result"]["job"] == audit["result"]["job"]
        assert not joined["result"]["pilot"]["accepted"]
        assert not joined["result"]["stages"]["reference"]["broker_runs"]
        frame = json.loads((Path(first["result"]["out"]) / "frame.json").read_bytes())
        assert frame["backend"] == "cuda-studio" and frame["studio_plan"]["spp"] == 8
        report.update(backend=frame["backend"], accepted=2, replayed=1, audited=True)
    return report


def check_tiles(folder, root, role, cmd, device):
    meta, expand, execute = client(folder, root, cmd, "tiled-observation")
    request = meta["result"]["example"]
    assert "sample" in meta["result"]["operations"]
    name = "壳体 夹具"
    request["root"] = str(root / ("分块 " + role))
    request["request"]["device"] = device
    request["request"]["scene"]["objects"][0]["id"] = name
    [estimate] = execute(expand("discover"), [dict(request, op="plan")])
    assert estimate["result"]["tiles"] == 4 and not Path(request["root"]).exists()
    command = expand("entry" if role == "portable" else "unpack") + ["--cache-mb", "8"]
    first, again = execute(command, [request, request])
    assert first["result"]["accepted"] == again["result"]["duplicates"] == 2
    index = first["result"]["index"]
    assert index == again["result"]["index"]
    assert first["result"]["backend"] == ("cuda-primary" if device == "cuda" else "cpu")
    pixels = [[159, 99], [160, 99], [159, 100], [160, 100], [0, 0], [159, 99]]
    sparse = dict(op="sample", pixels=pixels, index=index)
    a, b, stats, invalid, picks, project, read, done = execute(
        command,
        [
            sparse,
            sparse,
            dict(op="stats"),
            dict(sparse, pixels=[[320, 0]]),
            dict(sparse, op="pick"),
            dict(op="project", index=index, points=[[0, 0, 0.5]]),
            dict(op="read", index=index, region=[159, 99, 161, 101]),
            dict(op="unload"),
        ],
    )
    assert invalid["code"] == "INVALID_REQUEST" and done["result"]["released"]
    assert stats["result"]["hits"] == stats["result"]["checked_files"] == 8
    for output in (a, b, read):
        path = Path(output["result"]["manifest"])
        files = json.loads(path.read_bytes())["sha256"]
        assert all(digest(path.parent / k) == sha for k, sha in files.items())
        assert set(files) >= {"depth.npy", "object.npy"}
    hits = json.loads(Path(picks["result"]["manifest"]).read_bytes())["results"]
    assert hits[4]["status"] == "miss" and hits[0] == hits[-1]
    assert all(
        hit["id"] == name and hit["depth"] == 9.5
        for i, hit in enumerate(hits)
        if i != 4
    )
    uv = json.loads(Path(project["result"]["manifest"]).read_bytes())["pixels"]
    assert uv == [[159.5, 99.5, 9.5]]
    return dict(
        backend=first["result"]["backend"],
        tiles=4,
        replayed_groups=again["result"]["duplicates"],
        checked_files=stats["result"]["checked_files"],
        mapped_hits=stats["result"]["hits"],
        picks=picks["result"]["counts"],
        projected=uv,
        invalid_rejected=True,
    )


def run(folder, root, cuda=False):
    folder = folder.resolve()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    sha = digest(folder / "artifacts.json")
    info = json.loads((folder / "artifacts.json").read_bytes())
    index = {r["file"]: r for r in info["artifacts"]}
    assert len(index) == len(info["artifacts"])
    sums = {
        name: value
        for value, name in (
            row.split("  ", 1)
            for row in (folder / "SHA256SUMS").read_text().splitlines()
        )
    }
    assert sums == dict(
        {n: r["sha256"] for n, r in index.items()}, **{"artifacts.json": sha}
    )
    check_unicode(sys.executable, folder / "pose_batches.py")
    bundles = {}
    smoke = {}
    tiled = {}
    profiles = {}
    for name, row in index.items():
        path = folder / name
        assert (
            path.parent == folder
            and path.stat().st_size == row["bytes"]
            and digest(path) == row["sha256"]
        )
        if not name.endswith(".zip"):
            continue
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            prefix = "examples/" if row["kind"] == "source" else ""
            for script in (
                "pose_batches.py",
                "studio_profile.py",
                "tiled_observation.py",
            ):
                assert z.read(prefix + script) == (folder / script).read_bytes()
            for guide in ("TILED.md", "PROFILE.md"):
                assert z.read(guide) == (folder / guide).read_bytes()
            assert f"ACCEPTANCE-{info['version']}.md" in z.namelist()
            if row["kind"] == "portable" and sys.platform == "win32":
                mobile = root / "便携 运行"
                z.extractall(mobile)
                check_unicode(mobile / "python.exe", mobile / "pose_batches.py")
                smoke["portable"] = check_queue(
                    [str(mobile / "python.exe"), "-B", "-m", "os_render"],
                    mobile / "python.exe",
                    mobile / "pose_batches.py",
                    root / "免安装 验收",
                    "cuda" if cuda else "cpu",
                )
                tiled["portable"] = check_tiles(
                    folder,
                    root,
                    "portable",
                    [str(mobile / "python.exe")],
                    "cuda" if cuda else "cpu",
                )
                profiles["portable"] = check_profile(
                    folder,
                    root,
                    "portable",
                    [str(mobile / "python.exe")],
                    "cuda" if cuda else "cpu",
                )
            if row["kind"] not in ("studio", "core"):
                continue
            manifest = z.read("bundle.json")
            assert hashlib.sha256(manifest).hexdigest() == row["bundle_sha256"]
            wheels = json.loads(manifest)["files"]
            assert len(wheels) == row["wheels"] and {
                n for n in z.namelist() if n.endswith(".whl")
            } == set(wheels)
            for file, sha256 in wheels.items():
                with z.open(file) as stream:
                    assert hashlib.file_digest(stream, "sha256").hexdigest() == sha256
            bundles[row["target"], row["kind"]] = wheels
    for platform in ("windows-x64", "linux-x64"):
        assert bundles[platform, "core"].items() < bundles[platform, "studio"].items()

    command = [
        sys.executable,
        "-I",
        "-B",
        "-S",
        str(folder / "provision.py"),
        "--env",
        str(root / "agent 运行"),
    ]

    def invoke(*args, expected=0, checksum=sha):
        p = subprocess.run(
            command + ["--index-sha256", checksum, *args],
            capture_output=True,
            timeout=360,
            cwd=root,
        )
        if p.returncode != expected:
            raise RuntimeError((p.stdout + p.stderr)[-1800:])
        return json.loads(p.stdout)

    assert invoke("--plan", expected=2, checksum="f" * 64)["code"] == "PROVISION_FAILED"
    assert (
        invoke("--device", "cuda", "--profile", "core", expected=2)["status"] == "error"
    )
    assert invoke("--device", "cpu", "--plan")["status"] == "verified"
    assert not (root / "agent 运行").exists()
    reports = {}
    for profile, device in [("core", "cpu"), ("studio", "cuda" if cuda else "cpu")]:
        opts = ["--device", device, "--profile", profile]
        plan = invoke(*opts, "--plan")
        assert (
            plan["status"] == "verified" and plan["distribution"]["selected"] == profile
        )
        first = invoke(*opts)
        again = invoke(*opts)
        assert (
            first["install"]["action"] == "created"
            and again["install"]["action"] == "reused"
        )
        install = first["install"]
        assert install["command"] == again["install"]["command"]
        assert install["bundle_id"] == plan["install"]["bundle_id"] and install[
            "studio"
        ] == (profile == "studio")
        assert again["checks"]["core"]["verified"]
        if device == "cuda":
            assert (
                again["checks"]["cuda"]["verified"]
                and again["checks"]["studio_cuda"]["verified"]
            )
        cap = json.loads(
            subprocess.check_output(install["command"] + ["capabilities"], cwd=root)
        )
        assert cap["version"] == info["version"]
        smoke[profile] = check_queue(
            install["command"],
            sys.executable,
            folder / "pose_batches.py",
            root / ("验证 " + profile),
            device,
        )
        tiled[profile] = check_tiles(folder, root, profile, install["command"], device)
        profiles[profile] = check_profile(
            folder, root, profile, install["command"], device
        )
        reports[profile] = dict(
            device=device,
            files=install["verified_files"],
            bundle=install["bundle_id"],
            actions=[install["action"], again["install"]["action"]],
            checks=again["checks"],
        )
    assert invoke("--device", "cpu")["install"]["action"] == "reused"
    result = dict(
        sha256=sha,
        entries=len(index),
        bundles=len(bundles),
        installs=reports,
        smoke=smoke,
        tiled=tiled,
        profiles=profiles,
    )
    (root / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--cuda", action="store_true")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
