"""Verify a trusted, extracted OS Render Windows bundle and render actual test frames."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def verify(root, device):
    manifest = json.loads((root / "runtime.json").read_bytes())
    argv = ["python.exe", "-B", "-m", "os_render"]
    if manifest["schema"] != "os-render/portable/1" or manifest["command"] != argv:
        raise ValueError("invalid portable manifest")
    files = manifest["files"]
    total = 0
    for entry in (
        "python.exe",
        "python312._pth",
        "packages/os_render/__init__.py",
        "verify_runtime.py",
    ):
        if entry not in files:
            raise ValueError("missing required manifest entry")
    for name, sha in files.items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("invalid manifest path")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"file mismatch {name}")
            total += path.stat().st_size
    argv[0] = str(root / argv[0])
    result = subprocess.run(
        argv + ["doctor", "--device", device], stdout=subprocess.PIPE, timeout=180
    )
    try:
        report = json.loads(result.stdout)
        if not isinstance(report, dict):
            raise ValueError("invalid doctor report")
    except (ValueError, UnicodeError):
        return dict(
            status="error",
            code="PROBE_EXIT",
            returncode=result.returncode,
            verified_files=len(files),
            verified_bytes=total,
            message="doctor did not return a JSON object",
            action="check the host runtime and driver before retrying",
            retryable=False,
        )

    if result.returncode or report["status"] != "ready":
        error = next(
            (
                r
                for r in report.get("checks", {}).values()
                if r.get("code") == "NATIVE_TEMP_PATH"
            ),
            None,
        )
        return dict(
            report,
            status="error",
            code=error["code"] if error else "PROBE_FAILED",
            message=error["message"]
            if error
            else "required component did not pass doctor",
            retryable=False,
            returncode=result.returncode,
            command=argv,
            verified_files=len(files),
            verified_bytes=total,
            action=error["action"]
            if error
            else "inspect doctor checks and requested device",
        )
    if report["packages"]["os-render"] != manifest["version"]:
        raise ValueError("unexpected installed version")
    return dict(report, command=argv, verified_files=len(files), verified_bytes=total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    try:
        result = verify(Path(__file__).resolve().parent, p.parse_args().device)
    except Exception as error:
        result = dict(
            status="error",
            code="PORTABLE_CHECK_FAILED",
            message=str(error),
            action="verify the trusted archive digest and extract to an empty directory",
        )
    print(json.dumps(result))
    sys.exit(0 if result["status"] == "ready" else 2)
