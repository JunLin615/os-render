"""Collect unmodified, lock-verified binary wheels. No package installation."""

import argparse
import hashlib
import json
import shutil
import tomllib
import urllib.request
from pathlib import Path


def collect(target, folder):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    packages = {
        p["name"]: p for p in tomllib.loads(Path("uv.lock").read_text())["package"]
    }
    manifest = {}
    for name, p in packages.items():
        if name == "os-render":
            continue

        def match(w):
            file = w["url"].split("/")[-1]
            if "py3-none-any" in file:
                return True
            return ("cp312-cp312" in file or "cp310-abi3" in file) and (
                ("win_amd64" in file)
                if target == "win"
                else "manylinux" in file and "x86_64" in file
            )

        (wheel,) = [w for w in p["wheels"] if match(w)]
        path = root / wheel["url"].split("/")[-1]
        expected = wheel["hash"].split(":")[1]
        if (
            not path.exists()
            or hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != expected
        ):
            with (
                urllib.request.urlopen(wheel["url"], timeout=90) as src,
                path.open("wb") as out,
            ):
                shutil.copyfileobj(src, out)
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError("wheel checksum " + path.name)
        manifest[path.name] = expected
        print(path.name, flush=True)
    wheel = Path("dist") / (
        "os_render-" + packages["os-render"]["version"] + "-py3-none-any.whl"
    )
    if wheel.exists():
        shutil.copy2(wheel, root / wheel.name)
        manifest[wheel.name] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        shutil.copy2("bootstrap.py", root / "bootstrap.py")
        (root / "bundle.json").write_text(
            json.dumps(dict(target=target, files=manifest), indent=2)
        )
    else:
        raise FileNotFoundError("build local wheel before packaging")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=["win", "linux"])
    parser.add_argument("folder")
    a = parser.parse_args()
    collect(a.target, a.folder)
