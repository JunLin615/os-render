"""Build a deterministic, directly runnable offline kit from a verified local release."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def encoded(data):
    return (
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode("ascii")


def checksum(value):
    return (
        hashlib.sha256(value).hexdigest() if isinstance(value, bytes) else digest(value)
    )


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write_verified(files, output):
    # Same directory for publication. Zip files are already compressed.
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with zipfile.ZipFile(temp, "w") as archive:
            for key, src in sorted(files.items()):
                info = zipfile.ZipInfo(key)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = (
                    zipfile.ZIP_STORED
                    if key.endswith((".zip", ".whl"))
                    else zipfile.ZIP_DEFLATED
                )
                if isinstance(src, bytes):
                    archive.writestr(info, src)
                else:
                    with src.open("rb") as source, archive.open(info, "w") as target:
                        shutil.copyfileobj(source, target, 1024**2)
        with zipfile.ZipFile(temp) as archive:
            check(sorted(archive.namelist()) == sorted(files), "incomplete kit")
            for key, source in files.items():
                with archive.open(key) as f:
                    check(
                        hashlib.file_digest(f, "sha256").hexdigest()
                        == checksum(source),
                        f"cannot verify {key}",
                    )
        sha = digest(temp)
        if output.exists():
            check(sha == digest(output), "refusing to replace a different kit")
        else:
            os.replace(temp, output)
        output.with_name(output.name + ".sha256").write_bytes(
            (sha + "  " + output.name + "\n").encode("utf-8")
        )
        return sha
    finally:
        temp.unlink(missing_ok=True)


def supervision_route(sample_files):
    """Describe a supervised run without requiring an interactive setup."""
    result = dict(
        guide="DURABLE.md",
        command_prefix="install.command",
        discover=["capabilities", "queue"],
        append_argv=[
            "queue",
            "run",
            "{queue_root}",
            "{request_file}",
            "--agent",
            "{agent}",
            "--retries",
            "2",
        ],
        inputs=dict(
            queue_root="shared trusted local directory",
            request_file="absolute path to a complete request JSON file",
            agent="distinct client name",
        ),
        managed_fields=["out", "checkpoint_dir"],
        compact_pick=dict(
            scope="single compact render without pose or geometry overrides",
            append_argv=["serve"],
            request=dict(
                op="pick",
                out="{reply.out}",
                scene="{reply.scene}",
                pixel=["{x}", "{y}"],
            ),
            bind_as="retain JSON types for the scene object and integer pixels",
        ),
        success=dict(
            exit_code=0, status="done", fields=["job", "out", "publication", "scene"]
        ),
        retry=dict(
            repeat_unchanged=True,
            history=["queue", "client", "{queue_root}"],
            history_request=dict(op="history", job="{job}"),
        ),
        probe_argv=[
            "{CPython_3.12_x64}",
            "-I",
            "-B",
            "-S",
            "examples/check_supervision.py",
            "{new_output_dir}",
            "--argv",
            "{install_command_json}",
        ],
    )
    if sample_files:
        result["examples"] = [
            dict(file=k, sha256=sample_files[k]["sha256"], device=device)
            for k, device in [
                ("spindle-request.json", "cpu"),
                ("reference-request.json", "cuda-studio"),
            ]
            if k in sample_files
        ]
    return result


def build(release, output, index_sha256, audit=None, samples=None):
    files = {}

    def add(key, src):
        path = PurePosixPath(key)
        check(
            bool(path.parts)
            and path.as_posix() == key
            and not path.is_absolute()
            and not (".." in path.parts or "\\" in key or ":" in key),
            "invalid kit name",
        )
        check(key not in files, f"duplicate kit file {key}")
        files[key] = src

    artifact = release / "artifacts.json"
    sha = digest(artifact)
    check(sha == index_sha256.lower(), "unexpected release index")
    index = json.loads(artifact.read_bytes())
    check(index["schema"] == "os-render/artifacts/1", "unknown release index")
    version = index["version"]
    name = f"os-render-{version}"
    sums = release / "SHA256SUMS"
    expected = {"artifacts.json": sha}
    add("artifacts.json", artifact)
    add("SHA256SUMS", sums)
    for item in index["artifacts"]:
        key = item["file"]
        check(key == Path(key).name, "expected a flat release")
        path = release / key
        check(
            not path.is_symlink()
            and path.stat().st_size == item["bytes"]
            and digest(path) == item["sha256"],
            key,
        )
        expected[key] = item["sha256"]
        add(key, path)
    hashes = sorted(sums.read_text(encoding="ascii").splitlines())
    check(
        hashes == sorted(f"{h}  {k}" for k, h in expected.items()),
        "release sums mismatch",
    )
    with zipfile.ZipFile(files[name + "-source.zip"]) as source:
        check(
            source.read("provision.py") == files["provision.py"].read_bytes(),
            "installer mismatch",
        )
        for key in source.namelist():
            if (
                key == "LICENSE"
                or key.startswith("examples/")
                or ("/" not in key and key.endswith(".md"))
            ):
                if key in files:
                    check(
                        files[key].read_bytes() == source.read(key),
                        f"source mismatch {key}",
                    )
                else:
                    add(key, source.read(key))
    add("__main__.py", files["provision.py"])
    cmd = [
        "{CPython_3.12_x64}",
        "-I",
        "-B",
        "-S",
        "provision.py",
        "--index-sha256",
        sha,
    ]
    start = dict(
        schema="os-render/local-offline-kit/1",
        version=version,
        release="artifacts.json",
        release_sha256=sha,
        checksums="KIT-SHA256SUMS",
        entry_doc="QUICKSTART.md",
        source=name + "-source.zip",
        root="extracted directory",
        direct_argv=cmd[:4]
        + [
            "{trusted_kit_zip}",
            "--index-sha256",
            sha,
            "--env",
            "./runtime",
            "--device",
            "auto",
        ],
        without_python=dict(
            target="windows-x64",
            unpack=name + "-win64.zip",
            cwd="extracted portable directory",
            verify=[
                "./python.exe",
                "-I",
                "-B",
                "-S",
                "verify_runtime.py",
                "--device",
                "cpu",
            ],
            capabilities=["./python.exe", "-B", "-m", "os_render", "capabilities"],
        ),
        with_python=dict(
            targets=["windows-x64", "linux-x64"],
            cpu_plan=cmd + ["--device", "cpu", "--plan"],
            cpu=cmd + ["--env", "./runtime", "--device", "cpu"],
            cuda=cmd + ["--env", "./runtime", "--device", "cuda"],
            auto=cmd + ["--env", "./runtime", "--device", "auto"],
            require="status=ready and successful exit",
            entry_field="install.command",
            append_argv=[["capabilities"], ["serve"], ["queue", "client", "./queue"]],
        ),
        auxiliary_clients=["tiled-observation", "studio-profile", "pose-planner"],
        evidence=[
            k
            for k in (f"ACCEPTANCE-{version}.md", "TILED.md", "PROFILE.md")
            if k in files
        ],
        restrictions=[
            "Verify the complete ZIP against a trusted external SHA-256 before direct execution.",
            "Linux Studio requires libatomic.so.1. Check hardware support with doctor.",
        ],
    )
    if "verification.json" in files:
        evidence = json.loads(files["verification.json"].read_bytes())
        check(
            evidence["version"] == version
            and evidence["wheel_sha256"] == index["wheel_sha256"],
            "verification build",
        )
        start["source_commit"] = evidence["source_commit"]
        start["evidence"].append("verification.json")
    if audit:
        record = json.loads(audit.read_bytes())
        check(
            record["index_sha256"] == sha
            and record["commit"] == start["source_commit"],
            "different audit build",
        )
        add("verification-archives.json", audit)
        start["evidence"].append("verification-archives.json")
    if samples:
        with zipfile.ZipFile(samples) as archive:
            table = archive.read("index.json")
            data = json.loads(table)
            check(
                data["release_sha256"] == sha
                and data["version"] == version
                and data["source_commit"] == start["source_commit"],
                "different sample build",
            )
            check(
                sorted(archive.namelist()) == sorted(["index.json", *data["files"]]),
                "unexpected sample files",
            )
            for key, entry in data["files"].items():
                with archive.open(key) as f:
                    check(
                        hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"],
                        key,
                    )
        add("samples-index.json", table)
        add(name + "-samples.zip", samples)
        start["samples"] = dict(
            index="samples-index.json",
            archive=name + "-samples.zip",
            cwd="extracted samples directory",
        )
    if "examples/check_supervision.py" in files:
        start["supervision"] = supervision_route(data["files"] if samples else {})
    add("START.json", encoded(start))
    values = {k: checksum(p) for k, p in files.items()}
    add(
        "KIT-SHA256SUMS",
        "".join(f"{h}  {k}\n" for k, h in sorted(values.items())).encode("utf-8"),
    )
    check(len(files) == len({s.casefold() for s in files}), "ambiguous kit paths")
    for key, h in expected.items():
        check(values[key] == h, "release changed while building")
    check(values["__main__.py"] == values["provision.py"], "launcher mismatch")
    check(output.suffix.lower() == ".zip", "expected a ZIP output")
    sha256 = write_verified(files, output)
    return dict(
        file=output.name,
        bytes=output.stat().st_size,
        sha256=sha256,
        files=len(files),
        verified=len(values),
        release_sha256=sha,
        samples_sha256=values.get(name + "-samples.zip"),
        commit=start.get("source_commit"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--index-sha256", required=True)
    p.add_argument("--audit", type=Path)
    p.add_argument("--samples", type=Path)
    print(json.dumps(build(**vars(p.parse_args())), allow_nan=False))
