"""Reproducible local archives from the working tree and two locked CPython bundles.

Run from the repository root. No network, package installation or publication.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

DOCS = (
    "QUICKSTART",
    "DURABLE",
    "JOBS",
    "STORE",
    "OBSERVE",
    "SPATIAL",
    "STUDIO",
    "OPTICS",
    "PATHS",
    "README",
    "REPORT",
    "ACCEPTANCE-0.2",
    "ACCEPTANCE-0.3",
    "ACCEPTANCE-0.3.1",
    "ACCEPTANCE-0.3.2",
    "ACCEPTANCE-0.3.3",
    "TILED",
    "PROFILE",
)
CLIENTS = ("pose_batches.py", "tiled_observation.py", "studio_profile.py")
CORE = {"os_render", "trimesh", "manifold3d", "numpy", "pillow"}
FULL = CORE | {"mitsuba", "drjit", "nanobind_backend"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("ascii")


def valid_names(names):
    seen = set()
    for name in names:
        p = PurePosixPath(name)
        if (
            not p.parts
            or p.is_absolute()
            or p.as_posix() != name
            or ".." in p.parts
            or "\\" in name
            or ":" in name
            or name.casefold() in seen
        ):
            raise ValueError(f"invalid or duplicate archive entry {name!r}")
        seen.add(name.casefold())


def archive(destination, files):
    """Stable order, modes and timestamp. Only replace after testing the complete ZIP."""
    valid_names(files)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with zipfile.ZipFile(temp, "w") as out:
            for name, source in sorted(files.items()):
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                entry.compress_type = (
                    zipfile.ZIP_STORED
                    if name.endswith(".whl")
                    else zipfile.ZIP_DEFLATED
                )
                if isinstance(source, bytes):
                    out.writestr(entry, source)
                else:
                    if source.is_symlink() or not source.is_file():
                        raise ValueError(f"unsupported file {source}")
                    with source.open("rb") as src, out.open(entry, "w") as dst:
                        shutil.copyfileobj(src, dst, 1024**2)
        with zipfile.ZipFile(temp) as check:
            if check.testzip() is not None or set(check.namelist()) != set(files):
                raise ValueError(f"archive write failed {destination}")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def verify_engine(wheel):
    sources = {p.as_posix(): p for p in Path("os_render").glob("*.py")}
    with zipfile.ZipFile(wheel) as z:
        valid_names(z.namelist())
        if z.testzip() is not None or {
            n for n in z.namelist() if n.startswith("os_render/")
        } != set(sources):
            raise ValueError("unexpected engine module list")
        for name, file in sources.items():
            if z.read(name) != file.read_bytes():
                raise ValueError(f"wheel differs from worktree {file}")
    return digest(wheel)


def verify_set(folder, target, locked, wheel):
    bundle = json.loads((folder / "bundle.json").read_bytes())
    names = bundle["files"]
    valid_names(names)
    if (
        bundle["target"] != target
        or wheel.name not in names
        or len(names) != len(FULL)
        or {n.split("-")[0] for n in names} != FULL
        or (folder / "bootstrap.py").read_bytes() != Path("bootstrap.py").read_bytes()
    ):
        raise ValueError(f"unexpected wheel set {folder}")
    for name, sha in names.items():
        if (
            Path(name).name != name
            or not name.endswith(".whl")
            or (
                "-py3-none-any.whl" not in name
                and not (
                    name.endswith("-win_amd64.whl")
                    if target == "win"
                    else "manylinux" in name and name.endswith("_x86_64.whl")
                )
            )
            or locked.get(name) != sha
            or digest(folder / name) != sha
        ):
            raise ValueError(f"wheel set mismatch {name}")
    return names


def check_portable(path, version, wheels):
    with zipfile.ZipFile(path) as z:
        valid_names(z.namelist())
        data = json.loads(z.read("runtime.json"))
        if (
            data["version"] != version
            or data["target"] != "windows-x64"
            or data["wheel_sha256"] != wheels
            or set(z.namelist()) != set(data["files"]) | {"runtime.json"}
        ):
            raise ValueError("portable runtime mismatch")
        for name, sha in data["files"].items():
            with z.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                    raise ValueError(f"bad bundled file {name}")
        for name in ["verify_runtime.py", *(doc + ".md" for doc in DOCS)]:
            if digest(Path(name)) != data["files"][name]:
                raise ValueError(f"stale bundled file {name}")
        for client in CLIENTS:
            if digest(Path("examples") / client) != data["files"][client]:
                raise ValueError(f"stale bundled client {client}")
    return data


def tracked(git):
    items = (
        subprocess.check_output([git, "ls-files", "-z"])
        .decode("utf-8")
        .split("\0")[:-1]
    )
    valid_names(items)
    required = {
        "portable.py",
        "release_files.py",
        "release_kit.py",
        "examples/check_kit.py",
        "examples/check_observer.py",
        "examples/check_part_change.py",
        "examples/check_qualification.py",
        "examples/check_studio_motion.py",
        "examples/studio_assembly.py",
        "examples/native_install.py",
        "examples/orbit.py",
        "verify_runtime.py",
        "provision.py",
        "examples/pose_batches.py",
        "examples/tiled_observation.py",
        "examples/studio_profile.py",
        "examples/check_profile.py",
        "PROFILE.md",
        "TILED.md",
        "bootstrap.py",
        "uv.lock",
        "pyproject.toml",
        "LICENSE",
        *(name + ".md" for name in DOCS),
    }
    if not required <= set(items):
        raise ValueError(f"missing tracked files {required - set(items)}")
    for n in items:
        if (
            Path(n).parts[0] in ("out", "dist", "build", ".venv", ".git")
            or Path(n).suffix not in (".py", ".md", ".toml", ".yml", ".lock", ".json")
            and n not in {
                "LICENSE",
                ".gitignore",
                ".gitattributes",
                ".github/release/build-requirements.txt",
                ".github/release/check-requirements.txt",
            }
        ):
            raise ValueError(f"review unexpected source entry {n}")
    return {n: Path(n) for n in items}


def assemble(git, evidence=None):
    version = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    root = Path("dist") / version
    prefix = "os-render-" + version
    wheel = root.parent / f"os_render-{version}-py3-none-any.whl"
    wheel_hash = verify_engine(wheel)
    packages = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))["package"]
    locked = {
        w["url"].split("/")[-1]: w["hash"].removeprefix("sha256:")
        for p in packages
        for w in p.get("wheels", [])
    }
    locked[wheel.name] = wheel_hash
    docs = {n + ".md": Path(n + ".md") for n in DOCS}
    docs["LICENSE"] = Path("LICENSE")
    docs.update({client: Path("examples") / client for client in CLIENTS})
    entries = []

    def add(file, kind, target, **extra):
        entries.append(
            dict(
                file=file.name,
                kind=kind,
                target=target,
                bytes=file.stat().st_size,
                sha256=digest(file),
                **extra,
            )
        )

    for target, platform in (("win", "windows-x64"), ("linux", "linux-x64")):
        folder = root / platform
        wheels = verify_set(folder, target, locked, wheel)
        if target == "win":
            path = root / (prefix + "-win64.zip")
            runtime = check_portable(path, version, wheels)
            add(
                path,
                "portable",
                platform,
                entry=runtime["command"],
                verify=runtime["check"],
                python="embedded CPython 3.12.6",
                help="QUICKSTART.md",
            )
        for profile, selection in (("core", CORE), ("studio", FULL)):
            path = root / f"{prefix}-{platform}-{profile}.zip"
            selected = {n: h for n, h in wheels.items() if n.split("-")[0] in selection}
            manifest = (
                (folder / "bundle.json").read_bytes()
                if selection == FULL
                else encode(dict(target=target, files=selected))
            )
            archive(
                path,
                {
                    **docs,
                    **{n: folder / n for n in selected},
                    "bootstrap.py": folder / "bootstrap.py",
                    "bundle.json": manifest,
                },
            )
            command = ["python", "-I", "-B", "-S", "bootstrap.py", "--layout", "unpack"]
            args = (
                ["--device", "cpu"]
                if selection == CORE
                else ["--studio", "--device", "auto"]
            )
            add(
                path,
                profile,
                platform,
                python="CPython 3.12 x64",
                wheels=len(selected),
                install=command + args + ["--env", "./runtime"],
                plan=command + args + ["--plan"],
                help="QUICKSTART.md",
                bundle_sha256=hashlib.sha256(manifest).hexdigest(),
            )
    source = root / f"{prefix}-source.zip"
    archive(source, tracked(git))
    add(source, "source", "any", help="QUICKSTART.md")
    shutil.copyfile(wheel, root / wheel.name)
    add(root / wheel.name, "engine-wheel", "any", requires_dependencies=True)
    shutil.copyfile("examples/pose_batches.py", root / "pose_batches.py")
    add(
        root / "pose_batches.py",
        "pose-planner",
        "any",
        entry=["python", "-I", "-B", "-S", "pose_batches.py"],
    )
    shutil.copyfile("examples/tiled_observation.py", root / "tiled_observation.py")
    shutil.copyfile("TILED.md", root / "TILED.md")
    add(root / "TILED.md", "tiles-doc", "any")
    add(
        root / "tiled_observation.py",
        "tiled-observation",
        "any",
        help="TILED.md",
        discover=["python", "-I", "-B", "-S", "tiled_observation.py"],
        input={"op": "capabilities"},
        entry=["{installed_python}", "-I", "-B", "tiled_observation.py", "--serve"],
        unpack=[
            "{install.command[0]}",
            "-I",
            "-B",
            "-S",
            "tiled_observation.py",
            "--unpacked",
            "{install.command[-1]}",
            "--serve",
        ],
    )
    shutil.copyfile("examples/studio_profile.py", root / "studio_profile.py")
    shutil.copyfile("PROFILE.md", root / "PROFILE.md")
    add(root / "PROFILE.md", "studio-profile-doc", "any")
    add(
        root / "studio_profile.py",
        "studio-profile",
        "any",
        requires="CUDA Studio and nvidia-smi for profile and apply",
        help="PROFILE.md",
        discover=["python", "-I", "-B", "-S", "studio_profile.py"],
        input={"op": "capabilities"},
        entry=["{installed_python}", "-I", "-B", "studio_profile.py"],
        unpack=[
            "{install.command[0]}",
            "-I",
            "-B",
            "-S",
            "studio_profile.py",
            "--unpacked",
            "{install.command[-1]}",
        ],
    )
    shutil.copyfile("provision.py", root / "provision.py")
    add(
        root / "provision.py",
        "installer",
        "windows-x64 or linux-x64",
        python="CPython 3.12 x64",
        plan=["python", "-I", "-B", "-S", "provision.py", "--plan"],
        install=["python", "-I", "-B", "-S", "provision.py", "--env", "./runtime"],
    )
    if evidence:
        data = json.loads(evidence.read_bytes())
        if data["version"] != version or data["wheel_sha256"] != wheel_hash:
            raise ValueError("unexpected evidence build")
        (root / "verification.json").write_bytes(encode(data))
        add(root / "verification.json", "verification", "any")
    index = root / "artifacts.json"
    index.write_bytes(
        encode(
            dict(
                schema="os-render/artifacts/1",
                version=version,
                wheel_sha256=wheel_hash,
                artifacts=entries,
            )
        )
    )
    sums = "".join(f"{item['sha256']}  {item['file']}\n" for item in entries)
    (root / "SHA256SUMS").write_bytes(
        (sums + f"{digest(index)}  artifacts.json\n").encode("ascii")
    )
    print(
        json.dumps(
            dict(
                status="ok", index=str(index), sha256=digest(index), count=len(entries)
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git", required=True, type=Path)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    assemble(args.git, args.evidence)
