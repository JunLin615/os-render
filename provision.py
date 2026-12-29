"""Select and verify a local offline OS Render distribution, then run its bootstrap."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import zipfile
import zipimport
from copy import copy
from pathlib import Path


def missing_studio_libs(target):
    if target != "linux-x64":
        return []
    import ctypes

    try:
        ctypes.CDLL("libatomic.so.1")
    except OSError:
        return ["libatomic.so.1"]
    return []


def select(index, expected, profile, device):
    target = {"win32": "windows-x64", "linux": "linux-x64"}.get(sys.platform)
    if (
        not target
        or platform.machine().lower() not in ("amd64", "x86_64")
        or sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 12)
        or sys.maxsize < 2**32
    ):
        raise RuntimeError(
            "offline bundles require x64 CPython 3.12 on Windows or Linux"
        )
    raw = index.read_bytes()
    index_hash = hashlib.sha256(raw).hexdigest()
    if expected and index_hash != expected.lower():
        raise ValueError("unexpected artifacts.json checksum")
    manifest = json.loads(raw)
    if manifest["schema"] != "os-render/artifacts/1":
        raise ValueError("unsupported release manifest")
    if profile == "core" and device == "cuda":
        raise ValueError("CUDA requires the studio profile")
    if profile == "auto":
        profile = "core" if device == "cpu" else "studio"

    def find(kind):
        [row] = [
            r
            for r in manifest["artifacts"]
            if r["target"] == target and r["kind"] == kind
        ]
        name = row["file"]
        if (
            Path(name).name != name
            or "\\" in name
            or ":" in name
            or not name.endswith(".zip")
        ):
            raise ValueError("invalid bundle path")
        return row

    row = find(profile)
    if profile == "core" and not (index.parent / row["file"]).is_file():
        # The full archive also contains the complete CPU subset.
        row = find("studio")
    return manifest, row, index_hash, profile


def provision(args):
    """Use the same platform checks and bootstrap for unpacked and single-file kits."""
    if not getattr(args, "kit", None):
        if getattr(args, "kit_sha256", None):
            raise ValueError("--kit-sha256 requires a kit")
        return _provision(args)
    if args.index is not None:
        raise ValueError("choose a kit or an external index")
    with args.kit.resolve(strict=True).open("rb") as raw:
        verified = False
        if args.kit_sha256:
            if (
                hashlib.file_digest(raw, "sha256").hexdigest()
                != args.kit_sha256.lower()
            ):
                raise ValueError("unexpected offline kit checksum")
            verified = True
            raw.seek(0)
        with zipfile.ZipFile(raw) as archive:
            names = archive.namelist()
            if len({n.casefold() for n in names}) != len(names):
                raise ValueError("duplicate kit member")
            header = json.loads(archive.read("START.json"))
            if (
                header["schema"] != "os-render/local-offline-kit/1"
                or header["release"] != "artifacts.json"
            ):
                raise ValueError("unsupported offline kit")
            expected = header["release_sha256"]
            if args.index_sha256 and args.index_sha256.lower() != expected:
                raise ValueError("unexpected artifacts.json checksum")
            nested = copy(args)
            nested.index = zipfile.Path(archive, "artifacts.json")
            nested.index_sha256 = expected
            manifest = nested.index.read_bytes()
            if (
                hashlib.sha256(manifest).hexdigest() != expected
                or json.loads(manifest)["version"] != header["version"]
            ):
                raise ValueError("kit metadata mismatch")
            reply, code = _provision(nested)
            reply["kit"] = dict(
                version=header["version"],
                outer_verified=verified,
                index_sha256=expected,
            )
            return reply, code


def _provision(args):
    index = args.index
    if not isinstance(index, zipfile.Path):
        index = (index or Path(__file__).with_name("artifacts.json")).resolve(
            strict=True
        )
    manifest, row, index_hash, profile = select(
        index, args.index_sha256, args.profile, args.device
    )
    fallback = None
    if profile == "studio":
        missing = missing_studio_libs(row["target"])
        if missing:
            if args.device == "cuda" or args.profile == "studio":
                return dict(
                    status="error",
                    code="SYSTEM_LIBRARY_MISSING",
                    missing=missing,
                    retryable=False,
                    message="missing Linux Studio runtime library",
                    action="use a host with libatomic.so.1 or select --profile core --device cpu",
                ), 2
            profile = "core"
            fallback = dict(code="SYSTEM_LIBRARY_MISSING", missing=missing)
        elif (
            args.device == "auto"
            and args.profile == "auto"
            and not (index.parent / row["file"]).is_file()
        ):
            profile = "core"
            fallback = dict(code="STUDIO_ARCHIVE_MISSING")
        if fallback:
            _, row, checked_hash, _ = select(index, index_hash, "core", "cpu")
            assert checked_hash == index_hash
    path = index.parent / row["file"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("unexpected offline archive checksum")
        stream.seek(0)
        with (
            zipfile.ZipFile(stream) as z,
            tempfile.TemporaryDirectory(prefix="osr-") as tmp,
        ):
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError("duplicate archive member")
            plain = z.read("bundle.json")
            if hashlib.sha256(plain).hexdigest() != row["bundle_sha256"]:
                raise ValueError("unexpected wheel manifest checksum")
            wheels = json.loads(plain)["files"]
            [engine] = [name for name in wheels if name.startswith("os_render-")]
            if (
                wheels[engine] != manifest["wheel_sha256"]
                or len(wheels) != row["wheels"]
            ):
                raise ValueError("unexpected engine or dependencies")
            for name in ["bootstrap.py", "bundle.json", *wheels]:
                if (
                    Path(name).name != name
                    or "\\" in name
                    or ":" in name
                    or name in ("", ".", "..")
                ):
                    raise ValueError("unexpected archive path")
                z.extract(name, tmp)
            command = [
                sys.executable,
                "-I",
                "-B",
                "-S",
                str(Path(tmp) / "bootstrap.py"),
                "--device",
                args.device,
                "--layout",
                args.layout,
            ]
            if profile == "studio":
                command.append("--studio")
            if args.plan:
                command.append("--plan")
            else:
                command.extend(["--env", str(args.env.resolve())])
            if args.repair:
                command.append("--repair")
            result = subprocess.run(command, stdout=subprocess.PIPE)
    data = json.loads(result.stdout)
    if (
        result.returncode
        and data.get("code") == "NATIVE_TEMP_PATH"
        and args.profile == "auto"
        and args.device == "auto"
        and args.layout == "unpack"
        and profile == "studio"
    ):
        # The default layout isolates the CPU subset in its own directory.
        # Keep the exact index pinned even across the second selection.
        retry = copy(args)
        retry.profile = "core"
        retry.device = "cpu"
        retry.index_sha256 = index_hash
        core, code = _provision(retry)
        if "distribution" in core:
            core["distribution"]["fallback"] = dict(
                code=data["code"], action=data["action"]
            )
        return core, code
    if result.returncode == 0 and not args.plan:
        if (
            data["status"] != "ready"
            or data["packages"]["os-render"] != manifest["version"]
        ):
            raise RuntimeError("unexpected installed runtime")
    data["distribution"] = dict(
        file=path.name,
        selected=profile,
        fallback=fallback,
        version=manifest["version"],
        index_sha256=index_hash,
        wheel_sha256=manifest["wheel_sha256"],
        sha256=row["sha256"],
    )
    return data, result.returncode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # When the kit itself is the requested Python program, avoid extracting
    # unrelated platforms, samples, sources or portable interpreters.
    embedded = (
        Path(__loader__.archive)
        if isinstance(__loader__, zipimport.zipimporter) and __name__ == "__main__"
        else None
    )
    p.add_argument(
        "--kit", type=Path, default=embedded, help="Read a single local offline ZIP"
    )
    p.add_argument("--kit-sha256", help="Check the entire ZIP against a trusted digest")
    p.add_argument("--index", type=Path)
    p.add_argument("--index-sha256", help="Optional trusted SHA-256 of artifacts.json")
    p.add_argument("--env", type=Path)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--profile", choices=("auto", "studio", "core"), default="auto")
    p.add_argument("--layout", choices=("unpack", "venv"), default="unpack")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--repair", action="store_true")
    try:
        args = p.parse_args()
        if not args.plan and args.env is None:
            raise ValueError("provide an isolated --env directory")
        data, code = provision(args)
    except Exception as e:
        data = dict(
            status="error",
            code="PROVISION_FAILED",
            message=str(e),
            retryable=False,
            action="check platform, trusted index and matching local archive, then retry --plan",
        )
        code = 2
    print(json.dumps(data, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
