"""Standalone, concurrent offline installer for a trusted OS Render wheel set."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath


@contextmanager
def exclusive(path, timeout):
    with path.open("a+b") as f:
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("another installer is still active")
                time.sleep(0.1)
        yield


def commit(path, text):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="ascii", delete=False, prefix=".osr-tmp-"
    ) as f:
        temp = Path(f.name)
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def check_wheels(args, folder):
    manifest = json.loads((folder / "bundle.json").read_text(encoding="utf8"))
    if (
        sys.version_info[:2] != (3, 12)
        or sys.implementation.name != "cpython"
        or platform.machine().lower() not in ("amd64", "x86_64")
        or sys.platform != {"win": "win32", "linux": "linux"}[manifest["target"]]
    ):
        raise RuntimeError("requires CPython 3.12 x64 for " + manifest["target"])
    if args.device == "cuda":
        args.studio = True
    selected = {}
    for name, expected in manifest["files"].items():
        if not args.studio and name.startswith(
            ("drjit-", "mitsuba-", "nanobind_backend-")
        ):
            continue
        if (
            name != Path(name).name
            or not name.endswith(".whl")
            or "/" in name
            or "\\" in name
        ):
            raise ValueError("invalid wheel name")
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("checksum mismatch " + name)
        selected[name] = expected
    required = {"numpy", "pillow", "trimesh", "manifold3d", "os_render"}
    if args.studio:
        required.update(["mitsuba", "drjit"])
    if not required <= {name.split("-")[0] for name in selected}:
        raise ValueError("incomplete bundle")
    tag = hashlib.sha256(
        json.dumps([args.layout, selected], sort_keys=True).encode("ascii")
    ).hexdigest()
    wheels = [folder / name for name in selected]
    return tag, wheels


_LAUNCHER = (
    "import sys,os\n"
    "sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))\n"
    'if __name__=="__main__":\n'
    "    from os_render.cli import main\n"
    "    raise SystemExit(main())\n"
)


def _relative(name):
    parts = PurePosixPath(name).parts
    if not parts or any(x in (".", "..", "/") or ":" in x or "\\" in x for x in parts):
        raise ValueError("invalid wheel member")
    if parts[0].endswith(".data"):
        if len(parts) < 3 or parts[1] not in ("purelib", "platlib"):
            raise ValueError("unhandled wheel scheme")
        parts = parts[2:]
    return Path(*parts)


def check_install(wheels, root, package):
    """Verify installed payloads against the already checked wheels, before import."""
    if package is not None:
        folder = root / package
        if (folder / "run.py").read_text(encoding="ascii") != _LAUNCHER:
            raise ValueError("damaged unpack launcher")
    else:
        folder = root / (
            "Lib/site-packages" if os.name == "nt" else "lib/python3.12/site-packages"
        )
    count = total = 0
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            [record] = [
                n for n in archive.namelist() if n.endswith(".dist-info/RECORD")
            ]
            rows = csv.reader(io.StringIO(archive.read(record).decode("utf8")))
            for name, field, length in rows:
                if name == record:  # pip rewrites its unhashed RECORD on installation.
                    continue
                if not field.startswith("sha256="):
                    raise ValueError("unsupported wheel entry digest")
                path = folder / _relative(name)
                with path.open("rb") as source:
                    actual = hashlib.file_digest(source, "sha256").digest()
                    size = os.fstat(source.fileno()).st_size
                encoded = base64.urlsafe_b64encode(actual).rstrip(b"=").decode("ascii")
                if encoded != field[7:] or size != int(length):
                    raise ValueError("installed file mismatch " + name)
                count += 1
                total += size
    return dict(verified_files=count, verified_bytes=total)


def unpack(wheels, root):
    """Immutable version directory. A receipt only points here after a real render."""
    release = Path(tempfile.mkdtemp(prefix="packages-", dir=root))
    for path in wheels:
        with zipfile.ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                target = release / _relative(entry.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest, length=1024**2)
    entry = release / "run.py"
    entry.write_text(_LAUNCHER, encoding="ascii")
    return [sys.executable, "-I", "-B", "-S", str(entry)]


def python_env(wheels, root, repair):
    import venv

    venv.EnvBuilder(with_pip=True).create(root)
    exe = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    cmd = [str(exe), "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run(
        cmd
        + ["install", "--no-index", "--no-cache-dir", "--no-deps"]
        + (["--force-reinstall"] if repair else [])
        + list(map(str, wheels)),
        check=True,
        stdout=sys.stderr,
    )
    subprocess.run(cmd + ["check"], check=True, stdout=sys.stderr)
    return [str(exe), "-I", "-m", "os_render"]


class ProbeFailure(Exception):
    """An intact installation can fail due to its host. Do not rebuild it."""

    def __init__(self, code, message, action, **details):
        super().__init__(message)
        self.reply = dict(
            status="error",
            code=code,
            message=message,
            action=action,
            retryable=code == "PROBE_TIMEOUT",
            **details,
        )


def probe(command, args):
    try:
        p = subprocess.run(
            command + ["doctor", "--device", args.device],
            stdout=subprocess.PIPE,
            timeout=180,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProbeFailure(
            "PROBE_TIMEOUT", "doctor timed out", "retry with available worker resources"
        ) from exc
    try:
        report = json.loads(p.stdout)
        if not isinstance(report, dict):
            raise ValueError("invalid doctor report")
    except (ValueError, UnicodeError) as exc:
        raise ProbeFailure(
            "PROBE_EXIT",
            "doctor did not return a JSON object",
            "check the host runtime and driver, then retry the same installation",
            returncode=p.returncode,
        ) from exc
    if (
        p.returncode
        or report.get("status") != "ready"
        or (args.studio and not report.get("recommended_studio"))
    ):
        checks = report.get("checks", {})
        failed = next(
            (r for r in checks.values() if r.get("code") == "NATIVE_TEMP_PATH"), None
        )
        if failed:
            raise ProbeFailure(
                failed["code"], failed["message"], failed["action"], checks=checks
            )
        raise ProbeFailure(
            "PROBE_FAILED",
            "required component did not pass doctor",
            "inspect checks and device availability, then retry or install the CPU core",
            returncode=p.returncode,
            checks=checks,
        )
    return report


def install(args):
    if not 0 <= args.lock_timeout <= 3600:
        raise ValueError("lock timeout outside 0..3600")
    folder = Path(__file__).resolve().parent
    tag, wheels = check_wheels(args, folder)
    details = dict(
        layout=args.layout,
        bundle_id=tag,
        studio=args.studio,
        wheels=[p.name for p in wheels],
        wheel_bytes=sum(p.stat().st_size for p in wheels),
    )
    if args.plan:
        return dict(status="verified", install=details)
    if not args.env:
        raise ValueError("provide --env for installation")
    root = Path(args.env).resolve()
    marker = root / ".os-render-env"
    expected = "os-render-local-v1" if args.layout == "venv" else "os-render-unpack-v1"
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".os-render-install.lock"
    if (
        not marker.exists()
        and any(
            p not in (marker, lock) and not p.name.startswith(".osr-tmp-")
            for p in root.iterdir()
        )
        and not marker.exists()
    ):
        raise FileExistsError("choose a new isolated --env directory")
    receipt = root / (
        f"ready-{tag}.json" if args.layout == "unpack" else "os-render-ready.json"
    )

    pending = root / f"pending-{tag}.json"

    def ready(command, package, action):
        verified = check_install(wheels, root, package)
        report = probe(command, args)
        report["install"] = dict(
            details, **verified, action=action, command=command, receipt=str(receipt)
        )
        return report

    def reuse(raw, action="reused"):
        try:
            record = json.loads(raw)
            if record["bundle_id"] != tag:
                return None
            if args.layout == "unpack":
                package = record["package"]
                if (
                    not package.startswith("packages-")
                    or Path(package).name != package
                    or ":" in package
                    or "/" in package
                    or "\\" in package
                ):
                    raise ValueError("invalid package")
                command = [
                    sys.executable,
                    "-I",
                    "-B",
                    "-S",
                    str(root / package / "run.py"),
                ]
            else:
                package = None
                exe = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                command = [str(exe), "-I", "-m", "os_render"]
            return ready(command, package, action)
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OSError,
            RuntimeError,
            subprocess.TimeoutExpired,
        ):
            return None

    # Package directories never change after publication. First writers and
    # repairs remain exclusive. CPU readers can verify/probe concurrently.
    # Serialize CUDA probes to avoid creating many contexts during a rollout.
    concurrent = args.layout == "unpack" and (not args.studio or args.device == "cpu")
    broken = None
    while True:
        with exclusive(lock, args.lock_timeout):
            interrupted = marker.exists()
            if interrupted and marker.read_text() != expected:
                raise FileExistsError("incompatible installation directory or layout")
            if not interrupted:
                commit(marker, expected)
            raw = receipt.read_bytes() if receipt.exists() else None
            probe_old = raw is not None and raw != broken and not args.repair
            if probe_old and not concurrent:
                report = reuse(raw)
                if report is not None:
                    return report
            if not probe_old or not concurrent:
                repair = (
                    args.repair
                    or raw is not None
                    or (interrupted and args.layout == "venv")
                )
                if args.layout == "unpack":
                    # A previous owner may have exited after extraction but
                    # before the probe succeeded. Recheck every file and the
                    # actual device. Only a passed probe can promote it.
                    if not args.repair and pending.is_file():
                        report = reuse(pending.read_bytes(), "repaired")
                        if report is not None:
                            package = Path(report["install"]["command"][-1]).parent.name
                            commit(
                                receipt,
                                json.dumps(dict(**report["install"], package=package)),
                            )
                            pending.unlink(missing_ok=True)
                            return report
                    command = unpack(wheels, root)
                    package = Path(command[-1]).parent.name
                    commit(pending, json.dumps(dict(bundle_id=tag, package=package)))
                else:
                    command = python_env(wheels, root, repair)
                    package = None
                report = ready(command, package, "repaired" if repair else "created")
                commit(receipt, json.dumps(dict(**report["install"], package=package)))
                if args.layout == "unpack":
                    pending.unlink(missing_ok=True)
                return report
        report = reuse(raw)
        if report is not None:
            return report
        broken = raw


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env")
    p.add_argument("--layout", choices=["venv", "unpack"], default="venv")
    p.add_argument("--studio", action="store_true")
    p.add_argument("--repair", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--lock-timeout", type=float, default=180)
    p.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    try:
        print(json.dumps(install(p.parse_args()), allow_nan=False))
    except ProbeFailure as exc:
        print(json.dumps(exc.reply, allow_nan=False))
        sys.exit(2)
    except Exception as e:
        print(
            json.dumps(
                dict(
                    status="error",
                    code="INSTALL_FAILED",
                    message=str(e),
                    retryable=isinstance(e, TimeoutError),
                    action="verify bundle with --plan, use an isolated directory and --layout unpack if venv is unavailable",
                )
            )
        )
        sys.exit(2)
