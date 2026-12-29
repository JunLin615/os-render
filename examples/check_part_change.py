"""Check a true position change separately from the material-only array example."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from os_render import Session, compare


def read(folder):
    return json.loads((folder / "frame.json").read_bytes())


def measure(root, n, columns, reference=None):
    root.mkdir(parents=True, exist_ok=False)
    index = 302
    name = f"part{index}"
    scene = dict(
        assets=dict(part=dict(box=[2, 2, 1])),
        objects=[
            dict(
                id=f"part{i}",
                asset="part",
                translate=[i % columns * 3, i // columns * 3, 0],
            )
            for i in range(n)
        ],
    )
    origin = scene["objects"][index]["translate"]
    moved = np.array(origin) + [0.625, -0.375, 0.75]
    before, after, restored = [root / key for key in ("before", "after", "restored")]
    w, h = 800, 500
    with Session() as s:
        first = s.request(
            dict(scene=scene, out=before, size=[w, h], camera=dict(view="top"))
        )
        cam = first["camera"]
        if reference:
            assert read(reference)["camera"] == cam
            assert (reference / "rgb.png").read_bytes() == (
                before / "rgb.png"
            ).read_bytes()

        def change(place, out):
            return s.request(
                dict(
                    size=[w, h],
                    camera=cam,
                    out=out,
                    patch={name: dict(translate=place)},
                )
            )

        motion = change(moved.tolist(), after)
        replay = change(origin, restored)
    frames = [read(x) for x in (before, after, restored)]
    assert (
        frames[0]["geometry_id"] == frames[2]["geometry_id"] != frames[1]["geometry_id"]
    )
    ids = [e["id"] for e in scene["objects"]]
    assert all(
        [x["id"] for x in row["objects"]] == ids and row["camera"] == cam
        for row in frames
    )
    assert (
        not cam["perspective"]
        and cam["up"] == [0, 1, 0]
        and cam["eye"][:2] == cam["target"][:2]
    )
    y, x = np.ogrid[:h, :w]

    def projected(position):
        xp = cam["target"][0] + (x + 0.5 - w / 2) * cam["span"] / h
        yp = cam["target"][1] - (y + 0.5 - h / 2) * cam["span"] / h
        return (np.abs(xp - position[0]) < 1) & (np.abs(yp - position[1]) < 1)

    old, new = projected(origin), projected(moved)
    union = old | new
    changed = old ^ new
    with (
        np.load(before / "data.npz") as a,
        np.load(after / "data.npz") as b,
        np.load(restored / "data.npz") as c,
    ):
        assert set(a.files) == set(b.files) == set(c.files)
        for channel in a.files:
            np.testing.assert_array_equal(a[channel][~union], b[channel][~union])
            np.testing.assert_array_equal(a[channel], c[channel])
        np.testing.assert_array_equal(a["object"] == index, old)
        np.testing.assert_array_equal(b["object"] == index, new)
        np.testing.assert_array_equal(a["object"] != b["object"], changed)
        for table, mask, pos in [(a, old, origin), (b, new, moved)]:
            np.testing.assert_allclose(
                table["depth"][mask], cam["eye"][2] - pos[2] - 0.5, rtol=0, atol=1e-9
            )
            np.testing.assert_allclose(
                table["world"][:, :, 2][mask], pos[2] + 0.5, rtol=0, atol=1e-9
            )
        overlap = old & new
        assert overlap.any() and changed.any()
        delta = a["depth"][overlap] - b["depth"][overlap]
        np.testing.assert_allclose(delta, 0.75, rtol=0, atol=1e-9)
        channels = sorted(a.files)
    assert (before / "rgb.png").read_bytes() == (restored / "rgb.png").read_bytes()
    d = compare(before, after)
    with Image.open(d.pop("diff")) as image:
        np.testing.assert_array_equal(np.asarray(image, dtype=bool), union)
    assert d["pixels"] == d["changes"]["depth"] == int(union.sum())
    assert d["changes"]["object"] == int(changed.sum())
    assert all(
        [row["id"] for row in touched] == [name] for touched in d["affected"].values()
    )
    # Full CPU hits use one projection for small scenes. Larger scenes
    # retain 1024-row chunks, so the changed chunk includes its neighbours.
    if n >= 2048:
        assert motion["reused"] >= n - 1024, motion["reused"]
    proof = dict(
        objects=n,
        changed=name,
        from_mm=origin,
        to_mm=moved.tolist(),
        reused=motion["reused"],
        reused_after_reset=replay["reused"],
        depth_shift_mm=0.75,
        overlap_pixels=int(overlap.sum()),
        unchanged_pixels=int((~union).sum()),
        channels=channels,
        restored=True,
        comparison=d,
        matched_material_baseline=bool(reference),
    )
    (root / "report.json").write_text(json.dumps(proof, indent=2))
    return proof


def run(root, reference=None):
    root.mkdir(parents=True, exist_ok=False)
    baseline = measure(root / "array", 640, 32, reference)
    partitioned = measure(root / "large", 4096, 64)
    report = dict(array=baseline, large=partitioned)
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reference", type=Path)
    run(**vars(p.parse_args()))
