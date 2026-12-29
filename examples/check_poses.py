"""Verify the standalone pose planner against independent renders and a real persistent queue."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from os_render import Session, frame_objects, store
from os_render.durable import Queue


def invoke(data, success=True):
    p = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            str(Path(__file__).with_name("pose_batches.py")),
        ],
        input=json.dumps(data),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert p.returncode == (0 if success else 2), p.stdout + p.stderr
    reply = json.loads(p.stdout)
    assert (reply["status"] == "ok") == success
    return reply


def run(root, device):
    root.mkdir(exist_ok=False, parents=True)
    reset = {
        "carrier": dict(translate=[0, 0, 0]),
        "button": dict(translate=[-3, 1, 2], matrix=np.eye(4).tolist()),
        "block": dict(translate=[4, 0, 1]),
    }
    scene = store.publish(
        dict(
            objects=[
                dict(id="base", box=[18, 12, 1]),
                dict(id="carrier", group=True, **reset["carrier"]),
                dict(id="button", box=[2, 2, 3], parent="carrier", **reset["button"]),
                dict(id="block", box=[3, 3, 2], **reset["block"]),
            ]
        ),
        root / "library",
    )["scene"]
    items = []
    rng = np.random.default_rng(9012)
    for i in range(72):
        change = {}
        if i % 4 == 1:
            change["carrier"] = dict(translate=[1, 1.5, np.sin(i)])
        if i % 5:
            change["button"] = dict(
                translate=rng.uniform([-7, -3, 2], [6, 3, 4]).tolist()
            )
        if i % 3 == 1:
            c, s = np.cos(i), np.sin(i)
            change.setdefault("button", {})["matrix"] = [
                [c, -s, 0, 0],
                [s, c, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        if i % 7 == 1:
            change["block"] = dict(translate=[0, 2, 2])
        base = dict(
            scene=scene,
            device=device,
            size=[120, 90],
            seed=i,
            memory_mb=1024,
            outputs=["object", "depth", "normal", "rgb"],
            timeout=90,
        )
        if i % 4:
            base["camera"] = dict(view="top" if i % 2 else "iso")
        if change:
            base["patch"] = change
        items.append(base)
    control = dict(
        op="apply_many",
        agent="pose-client",
        broker=dict(workers=2, memory_mb=3072),
        timeout=300,
        requests=items,
        group_size=12,
    )
    invoke(dict(control, keys=["x"] * len(items)), False)
    invoke(dict(control, reset={"base": {"hidden": True}}), False)
    invoke(dict(control, group_size=0), False)
    other = dict(items[0], scene=dict(scene, scene_id="a" * 64))
    invoke(dict(control, requests=[items[0], other], reset=reset), False)
    separate = invoke(control)
    assert len(separate["control"]["requests"]) > 6
    grouped = invoke(dict(control, reset=reset))
    assert len(grouped["control"]["requests"]) == 6
    q = Queue(root / "queue")
    expected = []
    for i, request in enumerate(items):
        folder = root / "reference" / str(i)
        with Session() as s:
            frame = s.request(dict(request, out=str(folder)))
            assert frame["backend"] == ("cuda-primary" if device == "cuda" else "cpu")
        expected.append(folder)

    counts = Counter()
    for strategy, plan in [("reset", grouped), ("split", separate)]:
        body = plan["control"].copy()
        assert body.pop("op") == "apply_many"
        response = q.apply_many(**body)
        assert response["counts"] == {"done": len(body["requests"])}
        dirs = [Path(q.wait(job["job"], timeout=1)["out"]) for job in response["jobs"]]
        for i, (j, f) in enumerate(plan["positions"]):
            d = dirs[j] if f is None else dirs[j] / str(f)
            assert list(frame_objects(d)) == list(frame_objects(expected[i]))
            with (
                np.load(d / "data.npz") as actual,
                np.load(expected[i] / "data.npz") as ref,
            ):
                assert set(actual.files) == set(ref.files)
                for key in ref.files:
                    np.testing.assert_array_equal(
                        actual[key], ref[key], err_msg=f"{strategy}, frame {i}, {key}"
                    )
                    counts[key] += 1
            assert (d / "rgb.png").read_bytes() == (
                expected[i] / "rgb.png"
            ).read_bytes()
            counts["rgb.png"] += 1
    report = dict(
        frames=len(items),
        device=device,
        tables=2 * len(items),
        channels=counts,
        grouped_jobs=len(grouped["control"]["requests"]),
        split_jobs=len(separate["control"]["requests"]),
    )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    run(**vars(p.parse_args()))
