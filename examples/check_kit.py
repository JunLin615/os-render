"""Cold-install a trusted ZIP from multiple independent interpreters without extracting it."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exercise_supervision(meta, runtime, root, env):
    """Replay a discovery example with only the machine-readable kit instructions."""
    route = meta["supervision"]

    def call(args, body=None):
        p = subprocess.run(
            runtime + args,
            cwd=root,
            env=env,
            timeout=120,
            input=(json.dumps(body) + "\n").encode() if body else None,
            capture_output=True,
        )
        if p.returncode:
            raise RuntimeError((p.stdout + p.stderr)[-1500:])
        return json.loads(p.stdout)

    assert call(route["discover"])["supervised_file"][:2] == ["queue", "run"]
    model, render, pick, _ = call(["capabilities", "scene"])["requests"]
    source = root / "输入 请求.json"
    source.write_text(json.dumps(dict(render, scene=model["scene"])), encoding="utf-8")
    bindings = {"{queue_root}": str(root / "shared"), "{request_file}": str(source)}

    def submit(agent):
        params = {**bindings, "{agent}": agent}
        args = [params.get(token, token) for token in route["append_argv"]]
        row = call(args)
        assert row["status"] == route["success"]["status"] == "done"
        assert set(route["success"]["fields"]) <= row.keys()
        assert Path(row["publication"]).is_file() and row["queue_managed"] == ["out"]
        return row

    initial = submit("first")
    again = submit("second")
    assert not initial["duplicate"] and again["duplicate"] and not again["broker_runs"]
    assert initial["job"] == again["job"] and initial["out"] == again["out"]
    assert not (root / render["out"]).exists()
    # A new process has no session state. A compact frame needs the
    # immutable scene handle returned by the file supervisor.
    compact = dict(pick, out=initial["out"])
    assert call(["serve"], compact)["code"] == "SCENE_REQUIRED"
    probe = route["compact_pick"]
    x, y = pick["pixel"]
    values = {
        "{reply.out}": initial["out"],
        "{reply.scene}": initial["scene"],
        "{x}": x,
        "{y}": y,
    }
    body = {
        name: (
            [values[k] for k in value] if name == "pixel" else values.get(value, value)
        )
        for name, value in probe["request"].items()
    }
    hit = call(probe["append_argv"], body)
    assert hit["status"] == "ok" and hit["id"] == "post"
    policy = route["retry"]
    h = call(
        [bindings.get(s, s) for s in policy["history"]],
        dict(policy["history_request"], job=initial["job"]),
    )
    assert len(h["runs"]) == 1 and h["events"][-1]["status"] == "done"
    return dict(
        attempts=len(h["runs"]),
        shared=True,
        repeat_brokers=again["broker_runs"],
        picked=hit["id"],
        depth=hit["depth"],
    )


def check(kit, root, *, sha256, clients, cuda):
    kit = kit.resolve(strict=True)
    if digest(kit) != sha256.lower():
        raise ValueError(
            "check the authoritative external digest before starting Python from this ZIP"
        )
    with zipfile.ZipFile(kit) as z:
        meta = json.loads(z.read("START.json"))
        index = meta["release_sha256"]
        assert hashlib.sha256(z.read("artifacts.json")).hexdigest() == index
        assert z.read("__main__.py") == z.read("provision.py")
        sums = {
            name: h
            for h, name in (
                line.split("  ")
                for line in z.read("KIT-SHA256SUMS").decode().splitlines()
            )
        }
        assert sorted(z.namelist()) == sorted([*sums, "KIT-SHA256SUMS"])
        for name, checksum in sums.items():
            with z.open(name) as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == checksum
    root = root.resolve()
    root.mkdir(exist_ok=False, parents=True)
    scratch = root / "临时 路径"
    scratch.mkdir()
    env = dict(
        os.environ, TMP=str(scratch), TEMP=str(scratch), OPENBLAS_NUM_THREADS="1"
    )
    target = root / "多进程 运行"
    cmd = [sys.executable, "-I", "-B", "-S", str(kit)]
    # Ensure the advertised direct command is executable with only the placeholders changed.
    assert meta["direct_argv"][:5] == [
        "{CPython_3.12_x64}",
        "-I",
        "-B",
        "-S",
        "{trusted_kit_zip}",
    ]

    def send(*args, bad=False):
        p = subprocess.run(
            [*cmd, *args], capture_output=True, env=env, cwd=root, timeout=420
        )
        if p.returncode != (2 if bad else 0):
            raise RuntimeError((p.stdout + p.stderr)[-1500:])
        data = json.loads(p.stdout)
        if bad:
            assert data["code"] == "PROVISION_FAILED"
        else:
            assert (
                data["kit"]["index_sha256"]
                == data["distribution"]["index_sha256"]
                == index
            )
        return data

    send("--env", str(target), "--kit-sha256", "0" * 64, bad=True)
    send("--env", str(target), "--index-sha256", "0" * 64, bad=True)
    plan = send("--device", "cpu", "--kit-sha256", sha256, "--plan")
    assert plan["status"] == "verified" and plan["kit"]["outer_verified"]
    assert plan["distribution"]["selected"] == "core" and not target.exists()
    gate = Barrier(clients)

    def cold(_):
        gate.wait(60)
        before = time.monotonic()
        reply = send("--device", "cpu", "--index-sha256", index, "--env", str(target))
        assert reply["status"] == "ready" and reply["checks"]["core"]["verified"]
        assert reply["install"]["bundle_id"] == plan["install"]["bundle_id"]
        return reply["install"], time.monotonic() - before

    with ThreadPoolExecutor(max_workers=clients) as pool:
        rows = list(pool.map(cold, range(clients)))
    installs, seconds = zip(*rows, strict=True)
    actions = [r["action"] for r in installs]
    assert actions.count("created") == 1 and actions.count("reused") == clients - 1
    assert len({tuple(r["command"]) for r in installs}) == 1
    assert not any(
        (root / name).exists()
        for name in ("examples", "artifacts.json", "os_render", "START.json")
    )

    def smoke(runtime):
        cap = json.loads(
            subprocess.check_output(
                runtime + ["capabilities"], cwd=root, env=env, timeout=90
            )
        )
        assert cap["version"] == meta["version"]

    smoke(installs[0]["command"])
    record = dict(
        kit=sha256,
        index=index,
        digests=len(sums),
        version=meta["version"],
        clients=clients,
        created=actions.count("created"),
        reused=actions.count("reused"),
        rejections=2,
        verified_files=installs[0]["verified_files"],
        seconds=list(seconds),
    )
    if "supervision" in meta:
        record["supervision"] = exercise_supervision(
            meta, installs[0]["command"], root, env
        )
    if cuda:
        first = send("--device", "cuda", "--index-sha256", index, "--env", str(target))
        second = send("--device", "cuda", "--kit-sha256", sha256, "--env", str(target))
        assert first["status"] == second["status"] == "ready"
        assert (
            first["install"]["action"] == "created"
            and second["install"]["action"] == "reused"
        )
        assert (
            first["install"]["command"]
            == second["install"]["command"]
            != installs[0]["command"]
        )
        assert all(
            first["checks"][k]["verified"] and second["checks"][k]["verified"]
            for k in ("cuda", "studio_cuda")
        )
        smoke(first["install"]["command"])
        smoke(installs[0]["command"])
        record.update(
            cuda=True,
            studio_files=first["install"]["verified_files"],
            core_retained=True,
        )
    (root / "report.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--clients", type=int, default=6, choices=range(1, 33))
    p.add_argument("--cuda", action="store_true")
    check(**vars(p.parse_args()))
