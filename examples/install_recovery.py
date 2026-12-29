"""Interrupt a fresh offline unpack and a repair in separate processes, then replay."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(bundle, root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    dest = root / "env"
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-S",
        str(bundle / "bootstrap.py"),
        "--env",
        str(dest),
        "--layout",
        "unpack",
        "--device",
        "cpu",
    ]
    verified = json.loads(subprocess.check_output(cmd + ["--plan"]))
    assert verified["status"] == "verified" and not dest.exists()
    receipt = dest / ("ready-" + verified["install"]["bundle_id"] + ".json")

    def interrupt(extra):
        """Terminate only our own freshly spawned installer while it extracts its payload."""
        before = set(dest.glob("packages-*"))
        old = receipt.read_bytes() if receipt.exists() else None
        with subprocess.Popen(
            cmd + extra, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as child:
            deadline = time.monotonic() + 60
            try:
                while child.poll() is None and time.monotonic() < deadline:
                    pending = set(dest.glob("packages-*")) - before
                    if pending:
                        [folder] = pending
                        if any(folder.iterdir()):
                            child.kill()
                            break
                    time.sleep(0.005)
                else:
                    raise RuntimeError("could not observe package extraction")
            finally:
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=30)
            assert child.returncode
        assert not (folder / "run.py").exists()
        assert (receipt.read_bytes() if receipt.exists() else None) == old
        return sum(p.is_file() for p in folder.rglob("*"))

    def replay(action, extra=()):
        response = json.loads(subprocess.check_output(cmd + list(extra), timeout=240))
        assert response["status"] == "ready"
        assert response["install"]["action"] == action
        argv = response["install"]["command"]
        assert Path(argv[-1]).resolve().is_relative_to(dest)
        cap = json.loads(subprocess.check_output(argv + ["capabilities"], timeout=60))
        assert response["packages"]["os-render"] == cap["version"]
        return response["install"]

    first = interrupt([])
    initial = replay("created")
    second = interrupt(["--repair"])
    reused = replay("reused")
    assert reused["command"] == initial["command"]
    repaired = replay("repaired", ["--repair"])
    assert repaired["command"] != initial["command"]
    assert replay("reused")["command"] == repaired["command"]
    assert json.loads(subprocess.check_output(initial["command"] + ["capabilities"]))[
        "version"
    ]
    result = dict(
        partial_files=[first, second],
        attempts_interrupted=2,
        previous_receipt_unchanged=True,
        old_command_usable=True,
        verified_files=repaired["verified_files"],
        bundle_id=verified["install"]["bundle_id"],
    )
    (root / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("root", type=Path)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(parser.parse_args()))
