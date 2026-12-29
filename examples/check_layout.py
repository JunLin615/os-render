"""Black-box property checks against the standard-library-only layout planner."""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path


def run(client, cases):
    rng = random.Random(20803)
    checks = []
    for i in range(cases):
        w, h = rng.randint(1, 299), rng.randint(1, 199)
        k = rng.randint(1, 8)
        dx, dy = rng.randint((w + 14) // 15, w + 1), rng.randint((h + 14) // 15, h + 1)
        m = rng.choice([1, 2, 3, 4, 12, 64])
        W, H = w * k, h * k
        x = rng.randrange(W)
        y = rng.randrange(H)
        r, b = rng.randint(x + 1, W), rng.randint(y + 1, H)
        if i % 5 == 0:
            x, y, r, b = 0, 0, W, H
        if i % 5 == 1:
            r, b = x + 1, y + 1
        req = dict(
            op="plan",
            request=dict(scene="no-input-needed.json", size=[w, h], scale=k),
            tile=[dx, dy],
            group_size=m,
            region=[x, y, r, b],
        )
        # Derive the occupied horizontal group interval and vertical tile interval
        # directly from the first and last selected full-resolution pixel.
        sx, sy = dx * k, dy * k
        left = x // (sx * m)
        right = (r - 1) // (sx * m) + 1
        top = y // sy
        bottom = (b - 1) // sy + 1
        width = min(W, right * m * sx) - left * m * sx
        height = min(H, bottom * sy) - top * sy
        columns = (width + sx - 1) // sx
        checks.append(
            (
                req,
                dict(
                    size=[W, H],
                    region=[x, y, r, b],
                    outputs=["depth", "object"],
                    groups=(right - left) * (bottom - top),
                    tiles=columns * (bottom - top),
                    rendered_pixels=width * height,
                    array_upper_bytes=16 * width * height,
                ),
            )
        )
        if i % 16 == 0:
            bad = rng.choice(
                [
                    dict(tile=[False, dy]),
                    dict(group_size=65),
                    dict(region=[x, y, W + 1, H]),
                    dict(region=[r, b, x, y]),
                    dict(max_output_mb=0),
                    dict(request=dict(req["request"], scale=0)),
                    dict(request=dict(req["request"], camera=dict(perspective=True))),
                    dict(request=dict(req["request"], outputs=["hits"])),
                ]
            )
            checks.append(({**req, **bad}, None))
    payload = bytes.fromhex("efbbbf") + b"".join(
        json.dumps(q).encode("ascii") + b"\n" for q, _ in checks
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", str(client), "--serve"],
        input=payload,
        capture_output=True,
        check=True,
        timeout=120,
    )
    for (q, expected), line in zip(checks, result.stdout.splitlines(), strict=True):
        record = json.loads(line)
        if expected is None:
            assert record["status"] == "error" and record["code"] == "INVALID_REQUEST"
        else:
            assert record == dict(status="ok", result=expected), (q, expected, record)
    return dict(
        seed=20803,
        valid=cases,
        invalid=len(checks) - cases,
        bytes_in=len(payload),
        bytes_out=len(result.stdout),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("client", type=Path)
    p.add_argument("--cases", type=int, default=2048)
    print(json.dumps(run(**vars(p.parse_args()))))
