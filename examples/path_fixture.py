"""Read one real OS Mech delivery member without extracting the archive."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from os_render.paths import handle


def project_delivery(archive, out):
    member = "examples/double_gauss/double_gauss_rays.json"
    with ZipFile(archive) as z:
        raw = z.read(member)
    payload = json.loads(raw)
    if payload["units"] != "mm":
        raise ValueError("expected mm")
    rays = payload["segments"]
    endpoints = np.array([[r["start_mm"], r["end_mm"]] for r in rays], dtype=float)
    # All rays have the same physical wavelength. Hue here encodes field angle.
    by_field = {-5: [.055, .61, 1.], 0: [.09, 1., .53], 5: [1., .27, .055]}
    source = dict(
        archive=Path(archive).name,
        member=member,
        sha256=sha256(raw).hexdigest(),
        frame=payload["frame"],
        optics=payload["source"],
        launched=payload["launched"],
        optical_clips=payload["optical_clips"],
        color_by_field_deg={str(k): v for k, v in by_field.items()},
        note="Only supplied z=40..68 mm segments. Display hue denotes field, not wavelength.",
    )
    query = dict(
        op="paths",
        out=str(out),
        segments_mm=endpoints,
        wavelength_nm=payload["source"]["vacuum_wavelength_nm"],
        colors=[by_field[r["field_deg"]] for r in rays],
        camera=dict(eye=[0, 40, 54], target=[0, 0, 54], up=[1, 0, 0], span=18),
        size=[1280, 768],
        records=rays,
        source=source,
    )
    frame = handle(None, query)
    count = np.load(out / "count.npy", mmap_mode="r")
    y, x = np.nonzero(count == 1)
    middle = len(x) // 2
    pixel = [int(x[middle]), int(y[middle])]
    hit = handle(None, dict(op="paths", out=out, pixel=pixel))
    assert hit["status"] == "ok"
    assert rays[hit["segment"]] == hit["record"]
    return dict(frame=frame, pixel=pixel, segment=hit["segment"], record=hit["record"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/double-gauss-paths"))
    args = parser.parse_args()
    print(json.dumps(project_delivery(args.archive, args.out)))
