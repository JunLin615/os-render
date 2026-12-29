"""Independent full-frame and round-trip checks for the tiled observation client."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from os_render import Session

from .tiled_observation import BPP, ImageMap, _digest, dispatch, render


def rejected(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return 1
    raise AssertionError("invalid request was accepted")


def compare_small(root, device):
    opts = dict(
        root=root,
        request=dict(
            scene=dict(
                objects=[
                    dict(id="plate", box=[12.75, 7.4, 1], translate=[0.1, -0.28, -1.5]),
                    dict(
                        id="slide", box=[5.3, 4.7, 1.23], translate=[0.071, 0.413, 0.13]
                    ),
                ]
            ),
            camera=dict(eye=[0, 0, 14], target=[0, 0, 0], up=[0, 1, 0], span=9.7),
            size=[143, 99],
            scale=3,
            outputs=list(BPP),
            device=device,
        ),
        tile=[41, 39],
        group_size=2,
    )
    region = [232, 100, 260, 141]
    sparse = render(**opts, region=region)
    whole = render(**opts)
    assert sparse["groups"] == whole["duplicates"] == 4 and whole["accepted"] == 2
    assert dispatch("plan", **opts)["tiles"] == whole["tiles"] == 12
    view = ImageMap(whole["index"])
    fragment = ImageMap(sparse["index"])
    assert fragment.data["geometry_id"] == view.data["geometry_id"]
    frame = root / "full"
    req = opts["request"].copy()
    req.pop("scale")
    with Session() as session:
        r = session.request(
            dict(req, out=str(frame), storage="npy", size=whole["size"])
        )
    assert r["backend"] == whole["backend"]
    arrays = view.read()
    subset = fragment.read()
    exported = Path(dispatch("read", index=whole["index"], region=region)["manifest"])
    checksums = json.loads(exported.read_bytes())["sha256"]
    metrics = {}
    for key, x in arrays.items():
        ref = np.load(frame / (key + ".npy"), mmap_mode="r")
        assert x.dtype == ref.dtype
        if x.dtype.kind == "f":
            np.testing.assert_allclose(
                x, ref, rtol=0, atol=5e-5 if device == "cuda" else 1e-10, equal_nan=True
            )
            metrics[key] = float(np.nanmax(np.abs(x - ref)))
        else:
            np.testing.assert_array_equal(x, ref)
            metrics[key] = 0
        np.testing.assert_array_equal(x[100:141, 232:260], subset[key])
        path = exported.parent / (key + ".npy")
        assert _digest(path) == checksums[path.name]
        np.testing.assert_array_equal(np.load(path), subset[key])
    pixels = [[245, 116], [246, 116], [245, 117], [246, 117], [245, 116]]
    picks = fragment.pick(pixels)
    assert all(p["status"] == "ok" and p["id"] == "slide" for p in picks)
    points = [p["mesh_point_mm"] for p in picks]
    projected = np.array(fragment.project(points))
    np.testing.assert_allclose(projected[:, :2], pixels, atol=1e-9, rtol=0)
    for op, q, key in [
        ("project", dict(points=points), "pixels"),
        ("pick", dict(pixels=pixels), "results"),
    ]:
        result = dispatch(op, index=sparse["index"], **q)
        expected = projected.tolist() if op == "project" else picks
        assert json.loads(Path(result["manifest"]).read_bytes())[key] == expected
    invalid = 0
    for q in [
        dict(region=[0, 0, 9999, 1]),
        dict(group_size=True),
        dict(max_output_mb=1),
        dict(tile=[0, 1]),
        dict(request=dict(req, scale=3, camera=dict(perspective=True))),
        dict(request=dict(req, scale=3, outputs=["hits"])),
        dict(request=dict(req, scale=3, mode="studio")),
    ]:
        invalid += rejected(dispatch, "plan", **{**opts, **q})
    invalid += rejected(fragment.pick, [[260, 103]])
    invalid += rejected(fragment.read, region=[230, 100, 231, 101])
    invalid += rejected(view.read, max_output_mb=1)
    invalid += rejected(view.project, [[1, 1, -np.inf]])
    # Work on a detached copy. Unrelated channels remain retrievable.
    scratch = root / "damaged"
    original = Path(view.index)
    clone = scratch / "maps" / original.name
    clone.parent.mkdir(parents=True)
    shutil.copyfile(original, clone)
    entry = view.data["entries"][0]
    directory = scratch / "queue" / "results" / entry["job"] / str(entry["frame"])
    directory.mkdir(parents=True)
    for key in ("object.npy", "depth.npy", "frame.json"):
        shutil.copyfile(view._file(entry, key), directory / key)
    (directory / "object.npy").write_bytes(b"broken")
    detached = ImageMap(clone)
    invalid += rejected(detached.read, [0, 0, 1, 1], ["object"])
    np.testing.assert_array_equal(
        detached.read([0, 0, 1, 1], ["depth"])["depth"], arrays["depth"][:1, :1]
    )
    (directory / "frame.json").write_bytes(b"broken")
    invalid += rejected(detached.project, points)
    clone.write_bytes(original.read_bytes() + b" ")
    invalid += rejected(ImageMap, clone)
    return dict(
        backend=r["backend"],
        size=whole["size"],
        groups=whole["groups"],
        tiles=whole["tiles"],
        sparse_groups_reused=whole["duplicates"],
        max_error=metrics,
        picks=len(pixels),
        expected_rejections=invalid,
    )


def compare_section(root, scene):
    outputs = ["rgb", "object", "depth", "normal", "triangle", "world", "weights"]
    req = dict(
        scene=str(scene),
        size=[1440, 800],
        outputs=outputs,
        device="cpu",
        memory_mb=6144,
        timeout=240,
    )
    with Session() as session:
        session.request(
            dict(req, storage="npy", out=str(root / "base"), max_pixels=4_000_000)
        )
    result = render(
        root,
        dict(req, scale=3),
        tile=[480, 400],
        group_size=1,
        broker=dict(memory_mb=24576, workers=4),
    )
    image = ImageMap(result["index"])
    manifest = Path(image.export()["manifest"])
    window = manifest.parent
    for name, sha in json.loads(manifest.read_bytes())["sha256"].items():
        assert _digest(window / name) == sha
    delta = np.zeros((800, 1440), bool)
    metrics = {}
    for key in outputs:
        base = np.load(root / "base" / (key + ".npy"), mmap_mode="r")
        tile = np.load(window / (key + ".npy"), mmap_mode="r")
        central = tile[1::3, 1::3]
        if key == "rgb":
            Image.fromarray(tile).save(root / "section.png")
            np.testing.assert_array_equal(base, central)
        elif key in ("object", "triangle"):
            delta |= base != central
            if key == "object":
                count = int(np.count_nonzero(tile >= 0))
                visible = len(np.unique(tile[tile >= 0]))
        elif key == "weights":
            delta |= ~np.isclose(base, central, atol=1e-9, rtol=0, equal_nan=True).all(
                axis=2
            )
        else:
            np.testing.assert_allclose(base, central, rtol=0, atol=1e-9, equal_nan=True)
            metrics[key] = float(np.nanmax(np.abs(base - central)))
    pixels = np.argwhere(delta)[:, ::-1].tolist()
    if pixels:
        picks = image.pick([[3 * x + 1, 3 * y + 1] for x, y in pixels])
        with Session() as s:
            base = s.request(
                dict(
                    op="pick",
                    scene=str(scene),
                    out=str(root / "base"),
                    pixels=pixels,
                    context_bytes=10_000_000,
                )
            )
        for before, after in zip(base["results"], picks, strict=True):
            assert (
                before["status"] == after["status"] == "ambiguous"
                and before["reason"] == after["reason"] == "tie"
            )
            assert {x["id"] for x in before["candidates"][:2]} == {
                x["id"] for x in after["candidates"][:2]
            }
        (root / "ties.json").write_text(
            json.dumps(dict(pixels=pixels, tile=picks, base=base), indent=2)
        )
    return dict(
        size=result["size"],
        tiles=result["tiles"],
        channels=len(outputs),
        visible=visible,
        foreground=count,
        checked_centers=1440 * 800,
        changed_rgb=0,
        ambiguous_centers=len(pixels),
        max_error=metrics,
        image_sha256=_digest(root / "section.png"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    choice.add_argument("--section", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    report = (
        compare_section(args.root, args.section)
        if args.section
        else compare_small(args.root, args.device)
    )
    (args.root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
