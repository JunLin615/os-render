"""Measure and independently verify projected/visible counts for every instance."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from os_render import Session

from .stress import memory


def run(root, reuse, *, side=1000, moves=1):
    root.mkdir(parents=True, exist_ok=False)
    n = side**2
    data = json.loads((reuse / "handle.json").read_text())
    assert data["parts"] == n and side >= 4
    session = Session()
    config = dict(
        size=[side * 2, side * 2],
        camera=dict(
            eye=[side - 1, side - 1, 4 * side],
            target=[side - 1, side - 1, 0],
            up=[0, 1, 0],
            span=2 * side,
        ),
        memory_mb=12288,
        max_pixels=4000000,
        timeout=300,
        object_table="auto",
        outputs=["visibility"],
    )
    started = time.perf_counter()
    result = session.request(dict(op="load", scene=data["scene"]))
    assert result["prepared"] == "mmap"
    summary = dict(parts=n, load=time.perf_counter() - started, frames=[])
    for i in range(moves + 1):
        path = root / str(i)
        # Move one part above its immediate neighbour. Its old location is empty.
        j = side * (side // 2) + i
        patch = (
            {}
            if i == 0
            else {
                "patch": {
                    f"part-{j}": {"translate": [2 * (i + 1), 2 * (side // 2), 10 + i]}
                }
            }
        )
        start = time.perf_counter()
        report = session.request(dict(config, **patch, out=str(path)))
        done = time.perf_counter()
        meta = json.loads((path / "frame.json").read_bytes())
        if "visibility_index" in meta:
            from os_render import frame_visibility

            counts = frame_visibility(path, meta)
        else:
            stats = meta["visibility"]
            counts = np.asarray(
                [
                    (s["pixels"], s["projected"])
                    for k in range(n)
                    for s in [stats[f"part-{k}"]]
                ],
                dtype="<u4",
            )
            del stats
        read = time.perf_counter()
        assert counts.shape == (n, 2)
        truth = np.full((n, 2), 4, dtype="<u4")
        if i:
            # Each formerly covered neighbour is moved on the next step.
            truth[j + 1, 0] = 0
        np.testing.assert_array_equal(counts, truth)
        item = dict(
            frame=i,
            render=done - start,
            read=read - done,
            bytes=sum(p.stat().st_size for p in path.iterdir()),
            json_bytes=(path / "frame.json").stat().st_size,
            visibility=report["visibility"],
            memory=memory(),
            sha256=hashlib.sha256(counts).hexdigest(),
        )
        summary["frames"].append(item)
        print(item, flush=True)
        del meta, counts
    session.close()
    (root / "report.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reuse", type=Path)
    p.add_argument("--side", type=int, default=1000)
    p.add_argument("--moves", type=int, default=1)
    run(**vars(p.parse_args()))
