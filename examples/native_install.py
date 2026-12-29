"""Exercise Windows probe failures, automatic CPU selection and interrupted offline installation.

Use a new root with no live installers. Only processes and disposable files
created here are targeted. The script does not need an installed engine.
"""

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


def run(release, root, cuda=False):
    if sys.platform != "win32":
        raise SystemExit("Windows-only Dr.Jit initialization regression")
    release = release.resolve()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    temp = root / "临时 空间"
    temp.mkdir()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", TMP=str(temp), TEMP=str(temp))
    env.pop("OS_RENDER_JIT_DIR", None)
    unavailable = dict(env, OS_RENDER_JIT_DIR="relative")
    index = hashlib.sha256((release / "artifacts.json").read_bytes()).hexdigest()
    args = [
        sys.executable,
        "-I",
        "-B",
        "-S",
        str(release / "provision.py"),
        "--index-sha256",
        index,
    ]
    manifest = json.loads((release / "artifacts.json").read_bytes())
    [bundle] = [
        a
        for a in manifest["artifacts"]
        if a["target"] == "windows-x64" and a["kind"] == "studio"
    ]
    path = release / bundle["file"]
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == bundle["sha256"]
    unpack = root / "bundle"
    with zipfile.ZipFile(path) as z:
        for filename in [
            "bootstrap.py",
            "bundle.json",
            *json.loads(z.read("bundle.json"))["files"],
        ]:
            assert Path(filename).name == filename
            z.extract(filename, unpack)
    direct = [
        sys.executable,
        "-I",
        "-B",
        "-S",
        str(unpack / "bootstrap.py"),
        "--layout",
        "unpack",
    ]
    device = "cuda" if cuda else "cpu"

    def call(cmd, problem=False, auto=False):
        p = subprocess.run(
            cmd,
            env=unavailable if problem else env,
            capture_output=True,
            cwd=root,
            timeout=300,
        )
        if p.returncode != (2 if problem and not auto else 0):
            raise RuntimeError((p.stdout + p.stderr)[-1800:])
        reply = json.loads(p.stdout)
        if p.returncode:
            assert reply["status"] == "error" and reply["code"] == "NATIVE_TEMP_PATH", (
                reply
            )
            assert "OS_RENDER_JIT_DIR" in reply["action"]
        else:
            assert reply["status"] == "ready" and reply["checks"]["core"]["verified"]
        return reply

    def accepted(row):
        assert row["checks"]["studio_cpu"]["verified"]
        if cuda:
            assert (
                row["checks"]["cuda"]["verified"]
                and row["checks"]["studio_cuda"]["verified"]
            )
        return row["install"]["command"]

    def count(folder):
        return len(list(folder.glob("packages-*")))

    target = root / "部署"
    common = [*args, "--env", str(target)]
    strict = [*common, "--device", device, "--profile", "studio"]
    start = time.monotonic()
    call(strict, True)
    assert count(target) == 1 and not list(target.glob("ready-*.json"))
    [pending] = list(target.glob("pending-*.json"))
    directory = target / json.loads(pending.read_bytes())["package"]
    assert directory.is_dir() and directory.parent == target
    automatic = call(common, True, True)
    assert automatic["distribution"]["fallback"]["code"] == "NATIVE_TEMP_PATH"
    assert (
        automatic["distribution"]["selected"] == "core"
        and not automatic["install"]["studio"]
    )
    assert count(target) == 2 and pending.exists()
    repaired = call(strict)
    command = accepted(repaired)
    assert (
        repaired["install"]["action"] == "repaired"
        and Path(command[-1]).parent == directory
    )
    assert not pending.exists()
    before = {p.name: p.read_bytes() for p in target.glob("ready-*.json")}
    assert len(before) == 2
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda _: call(strict, True), range(3)))
    assert count(target) == 2
    assert before == {p.name: p.read_bytes() for p in target.glob("ready-*.json")}
    reused = call(strict)
    assert accepted(reused) == command and reused["install"]["action"] == "reused"

    # Terminate a new owner after its complete package becomes pending.
    # A second client must verify and promote these exact unpacked bytes.
    scratch = root / "重启"
    again = [*direct, "--studio", "--device", device, "--env", str(scratch)]
    with subprocess.Popen(
        again, cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ) as child:
        try:
            deadline = time.monotonic() + 210
            while child.poll() is None and time.monotonic() < deadline:
                if list(scratch.glob("pending-*.json")):
                    break
                time.sleep(0.01)
            assert child.poll() is None and list(scratch.glob("pending-*.json"))
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=20)
    assert not list(scratch.glob("ready-*.json"))
    [initial] = list(scratch.glob("packages-*"))
    takeover = call(again)
    assert Path(accepted(takeover)[-1]).parent == initial and count(scratch) == 1
    assert takeover["install"]["action"] == "repaired"

    # Reject a damaged pending launcher before invoking it. Its directory
    # remains available for the caller to inspect after the repair.
    bad = root / "拒绝 损坏"
    attempt = [*direct, "--studio", "--device", device, "--env", str(bad)]
    call(attempt, True)
    [entry] = list(bad.glob("packages-*/run.py"))
    assert entry.resolve().is_relative_to(bad)
    entry.write_text("raise SystemExit(87)", encoding="ascii")
    valid = call(attempt)
    assert Path(accepted(valid)[-1]) != entry and count(bad) == 2
    assert not list(bad.glob("pending-*.json"))
    metrics = dict(
        version=repaired["packages"]["os-render"],
        index=index,
        device=device,
        native_temp=repaired["native_temp"],
        explicit_failures=5,
        concurrent_failures=3,
        fallback=automatic["distribution"]["selected"],
        unmodified_receipts=len(before),
        same_directory_after_configuration=True,
        owner_interrupted=True,
        same_directory_after_restart=True,
        rejected_corrupt_pending=True,
        verified_files=repaired["install"]["verified_files"],
        seconds=round(time.monotonic() - start, 4),
    )
    (root / "report.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--cuda", action="store_true")
    run(**vars(p.parse_args()))
