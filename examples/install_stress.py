"""Exercise a local bootstrap with racing clients and an interrupted installation."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run(bundle, root, clients, studio):
    root.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable,
        "-I",
        "-B",
        "-S",
        str(bundle / "bootstrap.py"),
        "--layout",
        "unpack",
        "--env",
        str(root / "runtime"),
        "--device",
        "cuda" if studio else "cpu",
    ]

    def invoke(_):
        result = subprocess.run(command, capture_output=True, text=True, timeout=240)
        if result.returncode != 0:
            raise RuntimeError((result.stdout + result.stderr)[-1200:])
        reply = json.loads(result.stdout)
        assert reply["status"] == "ready"
        return reply["install"]

    plan = json.loads(subprocess.check_output(command + ["--plan"]))
    assert plan["status"] == "verified" and not (root / "runtime").exists()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        records = list(pool.map(invoke, range(clients)))
    elapsed = time.monotonic() - start
    assert sum(r["action"] == "created" for r in records) == 1
    assert sum(r["action"] == "reused" for r in records) == clients - 1
    assert len({tuple(r["command"]) for r in records}) == 1
    cmd = records[0]["command"]
    cap = json.loads(subprocess.check_output(cmd + ["capabilities"]))
    # Damage only our intentionally disposable test launcher's bytes. The
    # installer must choose a fresh version directory and verify it by rendering.
    launcher = Path(cmd[-1])
    assert (
        launcher.resolve().is_relative_to(root.resolve()) and launcher.name == "run.py"
    )
    launcher.write_text("raise SystemExit(99)", encoding="ascii")
    repair = invoke(None)
    assert repair["action"] == "repaired" and repair["command"] != cmd
    lazy = Path(repair["command"][-1]).parent / "os_render" / "durable.py"
    assert lazy.is_file() and lazy.resolve().is_relative_to(root.resolve())
    lazy.write_text("raise SystemExit(87)", encoding="ascii")
    healed = invoke(None)
    assert healed["action"] == "repaired" and healed["command"] != repair["command"]
    replay = invoke(None)
    assert replay["action"] == "reused" and replay["command"] == healed["command"]
    result = dict(
        clients=clients,
        installed=1,
        reused=clients - 1,
        repair=repair["action"],
        lazy_module=healed["action"],
        verified_files=replay["verified_files"],
        version=cap["version"],
        seconds=elapsed,
        bundle_id=plan["install"]["bundle_id"],
        command=replay["command"],
    )
    (root / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--clients", type=int, default=6)
    p.add_argument("--studio", action="store_true")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
