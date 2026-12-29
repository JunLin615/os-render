"""Independent publication and scheduling audit without importing the renderer."""

import argparse
import collections
import hashlib
import json
import sqlite3
import time
from pathlib import Path


def verify(root, n, gpu):
    if n % 8 != 0 or n <= 0:
        raise ValueError("check requires a multiple of eight unique jobs")
    units = n // 8
    start = time.perf_counter()
    queue = root / "queue"
    db = sqlite3.connect((queue / "queue.db").resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    records = db.execute(
        "SELECT j.*,r.cache_hit,r.seconds FROM jobs j left join runs r using(token) order by created"
    ).fetchall()
    done = 0
    counts = collections.Counter()
    ids = {r["job"] for r in records}
    assert len(records) == len(ids) == n and ids == {
        d.name for d in (queue / "results").iterdir()
    }
    assert db.execute("select count(*) from runs").fetchone()[0] == len(records)
    verified = 0
    for row in records:
        assert (
            row["status"] == "done"
            and row["attempt"] == 1
            and row["signature"] == row["job"]
        )
        folder = queue / "results" / row["job"]
        marker = (folder / "publication.json").read_bytes()
        assert hashlib.sha256(marker).hexdigest() == row["manifest"]
        pub = json.loads(marker)
        assert all(row[k] == pub[k] for k in ("job", "attempt", "build", "signature"))
        files = pub["files"]
        assert {
            p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
        } == set(files) | {"publication.json"}
        for name, sha in files.items():
            data = (folder / name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == sha
            verified += len(data)
        raw = (folder / "request.json").read_bytes()
        assert (
            hashlib.sha256(row["build"].encode("ascii") + raw).hexdigest()
            == row["signature"]
        )
        q = json.loads(raw)
        if q["op"] == "query":
            report = json.loads((folder / "query.json").read_bytes())
            assert len(report["results"]) == 24 and all(
                r["status"] == "ok"
                and r["hits"][0]["triangle"] >= 0
                and abs(sum(r["hits"][0]["weights"]) - 1) < 1e-9
                for r in report["results"]
            )
            counts["query"] += 1
        else:
            meta = json.loads((folder / "frame.json").read_bytes())
            assert (
                meta["size"] == q["size"]
                and meta["fallback"] is None
                and meta["scene_id"] == q["scene"]["scene_id"]
            )
            counts[meta["backend"]] += 1
            if "object_index" in meta:
                import zlib

                t = meta["object_index"]
                dat = (folder / t["file"]).read_bytes()
                assert hashlib.sha256(dat).hexdigest() == t["sha256"]
                offsets = t["offsets"]
                names = [
                    o["id"]
                    for a, b in zip(offsets, offsets[1:])
                    for o in json.loads(zlib.decompress(dat[a:b]))
                ]
                assert len(names) == len(set(names)) == t["count"] == 10000
                assert all(v == "part-" + str(i) for i, v in enumerate(names))
        done += 1
    expected = (
        {
            "query": units * 3,
            "cpu": units * 2,
            "cuda-primary": units * 2,
            "cuda-studio": units,
        }
        if gpu
        else {"query": units * 3, "cpu": units * 5}
    )
    assert dict(counts) == expected, counts
    assert done == n
    samples = [json.loads(x) for x in (root / "samples.jsonl").read_text().splitlines()]
    assert max(sum(j["lane"] == "gpu" for j in r["running"]) for r in samples) <= 1
    results = dict(
        done=done,
        execution_window=max(r["updated"] for r in records) - records[0]["created"],
        bytes_checked=verified,
        counts=counts,
        workers=len({w["pid"] for r in samples for w in r["running"] if w["pid"]}),
        peak_reservation_mb=max(r["reserved_mb"] for r in samples),
        cache_hits=sum(r["cache_hit"] for r in records),
        peak_card_mib=max(r.get("memory", 0) for r in samples),
        audit_seconds=time.perf_counter() - start,
    )
    print(results, flush=True)
    (root / "independent.json").write_text(json.dumps(results, indent=2))
    db.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run verification without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    verify(args.root, args.jobs, args.gpu)
