"""Build an unpack-and-run Windows runtime from a verified local wheelhouse."""

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from bootstrap import check_install, unpack
from release_files import CLIENTS, DOCS, archive


def build(embed, folder, out):
    if (
        hashlib.sha256(embed.read_bytes()).hexdigest()
        != "a86a2e28870967745d255cc597d1e4d19ae79e65e927cdc324baa0256202231c"
    ):
        raise ValueError("expected official python-3.12.6-embed-amd64.zip")
    manifest = json.loads((folder / "bundle.json").read_bytes())
    if manifest["target"] != "win":
        raise ValueError("expected a Windows wheel set")
    wheels = []
    for name, expected in manifest["files"].items():
        path = folder / name
        if path.parent != folder or path.suffix != ".whl":
            raise ValueError("unexpected file")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("checksum " + name)
        wheels.append(path)
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(embed) as z:
        z.extractall(out)
    # Use exactly the same installation scheme as offline agents. No host
    # Python executables, script wrappers, site packages or pip are required.
    staged = Path(unpack(wheels, out)[-1]).resolve().parent
    root = out.resolve()
    if (
        staged.parent != root
        or not staged.name.startswith("packages-")
        or (root / "packages").exists()
    ):
        raise ValueError("unexpected package directory")
    staged.rename(root / "packages")
    check_install(wheels, out, "packages")
    (out / "python312._pth").write_text("python312.zip\n.\npackages\n")
    (out / "os-render.cmd").write_text(
        '@echo off\n"%~dp0python.exe" -B -m os_render %*\n'
    )
    shutil.copy2("LICENSE", out / "OS-Render-LICENSE")
    shutil.copy2("verify_runtime.py", out)
    for client in CLIENTS:
        shutil.copy2(Path("examples") / client, out)
    for name in DOCS:
        shutil.copy2(name + ".md", out)
    files = {}
    for path in sorted(out.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(out).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    [version] = [
        p.name.split("-")[1] for p in wheels if p.name.startswith("os_render-")
    ]
    receipt = dict(
        schema="os-render/portable/1",
        version=version,
        target="windows-x64",
        command=["python.exe", "-B", "-m", "os_render"],
        check=["python.exe", "-I", "-B", "-S", "verify_runtime.py"],
        help="QUICKSTART.md",
        wheel_sha256=manifest["files"],
        files=files,
    )
    (out / "runtime.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2), encoding="ascii"
    )
    subprocess.run(
        [
            str(root / "python.exe"),
            "-I",
            "-B",
            "-S",
            "verify_runtime.py",
            "--device",
            "cpu",
        ],
        check=True,
        cwd=out,
    )
    archive(
        out.with_name(out.name + ".zip"), {n: out / n for n in [*files, "runtime.json"]}
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
