"""Read small unsorted pixel sets over four large, shared CUDA tiles in separate processes."""

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .stress import memory
from .tiled_observation import Client, ImageMap, _digest


def init(barrier):
    global gate
    gate = barrier


def queries(n):
    rng = np.random.default_rng(710)
    for _ in range(n):
        values = rng.integers(7500, 8500, size=(254, 2)).tolist()
        yield values + [values[-1], values[0]]


def check(values, points):
    x, y = np.asarray(points).T
    hit = (2 <= x % 16) & (x % 16 <= 13) & (1 <= y % 16) & (y % 16 <= 14)
    objects = (999 - y // 16) * 1000 + x // 16
    np.testing.assert_array_equal(values["object"], np.where(hit, objects, -1))
    assert np.isnan(values["depth"][~hit]).all()
    np.testing.assert_allclose(
        values["depth"][hit],
        4000 - (0.45 + 0.1 * (objects[hit] % 7)),
        atol=0.002,
        rtol=0,
    )


def client(index, rounds, cache_mb, sync=False):
    img = ImageMap(index, cache_mb=cache_mb)
    times = []
    sha = hashlib.sha256()
    before = memory()
    if sync:
        gate.wait(timeout=120)
    for points in queries(rounds):
        start = time.perf_counter()
        result = img.sample(points)
        times.append((time.perf_counter() - start) * 1000)
        check(result, points)
        for key in ("object", "depth"):
            sha.update(result[key].tobytes())
    after = memory()
    stats = img.stats()
    assert stats["mapped"] == (8 if cache_mb else 0)
    assert stats["hits"] == (8 * (rounds - 1) if cache_mb else 0)
    assert stats["checked_files"] == (8 if cache_mb else 8 * rounds)
    img.clear()
    assert img.stats()["mapped_bytes"] == 0
    return dict(
        pid=os.getpid(),
        sha256=sha.hexdigest(),
        first_ms=times[0],
        later_ms=times[1:],
        stats=stats,
        private_delta=after.get("private", 0) - before.get("private", 0)
        if "private" in before
        else None,
    )


def local_copy(root, index):
    """An unrelated, writable replica, with no hard links to published files."""
    source = ImageMap(index)
    scratch = root / "replica"
    clone = scratch / "maps" / index.name
    clone.parent.mkdir(parents=True)
    shutil.copyfile(index, clone)
    replica = ImageMap(clone, cache_mb=20)
    entries = [
        e
        for e in source.data["entries"]
        if e["rect"][:2] in ([6000, 6000], [8000, 6000])
    ]
    assert len(entries) == 2
    for e in entries:
        dst = replica._path(e, "object.npy")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source._file(e, "object.npy"), dst)
    coords = [[7997, 7997], [8002, 7997]]
    for point in (coords[0], coords[0], coords[1], coords[0]):
        replica.sample([point], ["object"])
    stat = replica.stats()
    assert (
        stat["hits"] == 1
        and stat["mapped"] == 1
        and stat["checked_files"] == 3
        and stat["mapped_bytes"] <= 20_000_000
    )
    path = replica._path(entries[0], "object.npy")
    with path.open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\x45")
    # NTFS may defer the write timestamp while a reader is holding the mapping.
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    try:
        replica.sample([coords[0]], ["object"])
    except ValueError as e:
        assert "checksum" in str(e)
    else:
        raise AssertionError("stale mapping accepted")
    assert replica.stats()["mapped"] == 0
    return stat


def run(root, reuse, clients, rounds):
    assert 2 <= clients <= 16 and 4 <= rounds <= 4096
    root.mkdir(parents=True, exist_ok=False)
    index = Path(json.loads((reuse / "clients.json").read_bytes())[0]["index"])
    assert ImageMap(index).data["size"] == [16000, 16000]
    replica = local_copy(root, index)
    control = client(index, 12, 0)
    single = client(index, 12, 256)
    assert control["sha256"] == single["sha256"]
    print(
        "control and cache",
        np.median(control["later_ms"]),
        np.median(single["later_ms"]),
        flush=True,
    )
    # The stream API writes only gathered values and an ordered list of original coordinates.
    reader = Client(256)
    points = next(queries(1))
    payload = dict(op="sample", index=index, pixels=points)
    for _ in range(2):
        reply = reader.request(**payload)
        manifest = Path(reply["manifest"])
        data = json.loads(manifest.read_bytes())
        for key, sha in data["sha256"].items():
            assert _digest(manifest.parent / key) == sha
        arrays = {p.stem: np.load(p) for p in manifest.parent.glob("*.npy")}
        np.testing.assert_array_equal(arrays.pop("pixels"), points)
        check(arrays, points)
    assert reader.request("stats")["hits"] == 8
    reader.request("unload")
    assert reader.request("stats")["mapped"] == 0
    ctx = get_context("spawn")
    start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=clients,
        mp_context=ctx,
        initializer=init,
        initargs=(ctx.Barrier(clients),),
    ) as pool:
        tasks = [pool.submit(client, index, rounds, 256, True) for _ in range(clients)]
        results = [t.result() for t in tasks]
    total = time.perf_counter() - start
    assert len({r["pid"] for r in results}) == clients
    assert len({r["sha256"] for r in results}) == 1
    (root / "clients.json").write_text(json.dumps(results))
    private = [r["private_delta"] for r in results if r["private_delta"] is not None]
    return dict(
        clients=clients,
        rounds=rounds,
        points_per_request=256,
        verified_points=rounds * 256 * clients,
        simultaneous_seconds=total,
        cache_mb_per_client=256,
        measured="sample call excludes output files and independent analytic verification",
        serial_p50_ms=dict(
            recheck=float(np.median(control["later_ms"])),
            mapped=float(np.median(single["later_ms"])),
        ),
        parallel_cold_p50_ms=float(np.median([r["first_ms"] for r in results])),
        parallel_warm_p50_p95_ms=np.percentile(
            [t for r in results for t in r["later_ms"]], [50, 95]
        ).tolist(),
        mapped_bytes_per_client=results[0]["stats"]["mapped_bytes"],
        combined_private_delta_bytes=sum(private) if private else None,
        hits=sum(r["stats"]["hits"] for r in results),
        verified_arrays=sum(r["stats"]["checked_files"] for r in results),
        sha256=results[0]["sha256"],
        eviction=replica,
        changed_stamp_corruption_rejected=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reuse", required=True, type=Path)
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=128)
    args = parser.parse_args()
    report = run(**vars(args))
    (args.root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
