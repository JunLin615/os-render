"""Check the Git tag, locked version and candidate distributions from the repo root."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from importlib.metadata import version
from pathlib import Path

NAME = "os-render"
PROJECT = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = PROJECT["version"]
TAG = f"v{VERSION}"
STEM = f"os_render-{VERSION}"


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def guard(tag):
    require(PROJECT["name"] == NAME, "Unexpected distribution name")
    require(
        re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", VERSION), "Expected a final version"
    )
    require(tag == TAG, f"Expected tag {TAG}, got {tag}")
    lock = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))
    require(
        [p["version"] for p in lock["package"] if p["name"] == NAME] == [VERSION],
        "Lock and project versions differ",
    )


def verify_metadata(data):
    headers = BytesParser().parsebytes(data)
    require(
        headers["Name"] == NAME and headers["Version"] == VERSION,
        "Invalid package metadata",
    )
    require(headers["Summary"] == PROJECT["description"], "Missing summary")
    require(headers["License-Expression"] == "MIT", "Missing license expression")
    require(
        headers["Description-Content-Type"] == "text/markdown",
        "Missing project description",
    )
    require(headers.get_all("Project-URL"), "Missing project links")
    require("studio" in headers.get_all("Provides-Extra", []), "Missing Studio extra")


def inspect_dist(dist):
    whl = dist / f"{STEM}-py3-none-any.whl"
    sdist = dist / f"{STEM}.tar.gz"
    require(
        set(dist.iterdir()) == {whl, sdist}, "Expected one wheel and one source archive"
    )
    info = f"{STEM}.dist-info"
    with zipfile.ZipFile(whl) as wheel:
        names = set(wheel.namelist())
        require(
            len(names) == len(wheel.namelist()) and wheel.testzip() is None, "Bad wheel"
        )
        verify_metadata(wheel.read(f"{info}/METADATA"))
        required = {
            f"{info}/licenses/LICENSE",
            f"{info}/entry_points.txt",
            "os_render/__main__.py",
            "os_render/studio.py",
            "os_render/durable.py",
        }
        require(required <= names, f"Missing files {required - names}")
        allowed = {"os_render", info}
        require(
            all(n.split("/")[0] in allowed for n in names), "Unexpected wheel contents"
        )
        sources = [Path("os_render")]
        for source in sources:
            for path in source.rglob("*.py"):
                name = path.relative_to(source.parent).as_posix()
                require(
                    wheel.read(name) == path.read_bytes(), f"Source mismatch: {name}"
                )
    with tarfile.open(sdist) as archive:
        verify_metadata(archive.extractfile(f"{STEM}/PKG-INFO").read())
        for filename in ("pyproject.toml", "PYPI.md", "LICENSE"):
            require(
                archive.getmember(f"{STEM}/{filename}").isfile(), f"Missing {filename}"
            )
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (whl, sdist)}
    identity = {
        "name": NAME,
        "version": VERSION,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "python": sys.version,
        "tools": {name: version(name) for name in ("build", "setuptools", "twine")},
        "sha256": files,
    }
    print(json.dumps(identity, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=TAG)
    parser.add_argument("--dist", type=Path)
    args = parser.parse_args()
    guard(args.tag)
    if args.dist:
        inspect_dist(args.dist)
    else:
        print(TAG)
