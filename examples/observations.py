"""Exercise the neutral local observation archive. No OS Mech installation needed."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from os_render import Session, pick, store


def correspond(packet, result, atol=1e-8):
    source = next(x for x in packet["instances"] if x["id"] == result["instance"])
    t = result["triangle"]
    assert source["triangle_faces"][t] == result["face"]
    w = np.asarray(result["weights"])
    assert abs(w.sum() - 1) < atol and w.min() >= -atol
    point = w @ np.asarray(source["vertices_mm"])[source["triangles"][t]]
    np.testing.assert_allclose(point, result["mesh_point_mm"], rtol=0, atol=atol)


def fixture(folder, out, device):
    index = json.loads((folder / "index.json").read_text(encoding="utf8"))
    assert index["coordinates"] == "world" and index["units"] == "mm"
    report = dict(
        commit=index["commit"], device=device, cases=[], counts=Counter(), times={}
    )
    start = time.perf_counter()
    for case in index["cases"]:
        label = case["id"]
        packet = json.loads((folder / case["packet"]).read_text(encoding="utf8"))
        assert packet["observation_id"] == case["observation_id"]
        items = packet["instances"]
        s = Session()
        plan = s.request(dict(op="validate", scene=packet))
        assert plan["objects"] == len(items) == case["instances"]
        assert (
            plan["triangles"]
            == sum(len(o["triangles"]) for o in items)
            == case["triangles"]
        )
        world = np.concatenate([i["vertices_mm"] for i in items])
        np.testing.assert_allclose(
            [world.min(0), world.max(0)], case["mesh_bounds_mm"], atol=1e-10, rtol=0
        )
        base = out / label
        row = dict(
            id=label,
            triangles=plan["triangles"],
            observation_id=packet["observation_id"],
        )
        for expected in case.get("picks", []):
            correspond(packet, expected)
            report["counts"]["cad_fixture_" + expected["status"]] += 1
        handle = store.publish(packet, out / "store")["scene"]
        assert store.verify(handle)["objects"] == len(items)
        row.update(scene_id=handle["scene_id"])
        if case.get("rays"):
            rays = [
                dict(origin=x["origin_mm"], direction=x["direction"])
                for x in case["rays"]
            ]
            control = dict(op="query", rays=rays, context_bytes=200000)
            direct = s.request(control)
            cached = s.request(dict(control, scene=handle))
            assert direct["source"] == cached["source"]
            assert direct["source"]["observation_id"] == packet["observation_id"]
            assert direct["results"] == cached["results"]
            for actual, expected in zip(direct["results"], case["rays"], strict=True):
                truth = expected["mesh"]
                report["counts"]["query_" + actual["status"]] += 1
                assert actual["status"] == truth["status"], (label, actual, truth)
                if actual["status"] == "ok":
                    hit = actual["hits"][0]
                    correspond(packet, hit)
                    for k in ("instance", "triangle"):
                        assert hit[k] == truth[k]
                    for k in ("weights", "mesh_point_mm", "distance_mm"):
                        np.testing.assert_allclose(hit[k], truth[k], atol=1e-8, rtol=0)
        size = [320, 228]
        outputs = [
            "object",
            "triangle",
            "weights",
            "face",
            "world",
            "normal",
            "depth",
            "rgb",
        ]
        first = s.request(
            dict(
                scene=packet,
                size=size,
                out=str(base / "full"),
                outputs=outputs + ["hits"],
            )
        )
        prepared = Session().request(dict(op="prepare", scene=handle, spatial=True))
        assert prepared["triangles"] == plan["triangles"]
        shadow = Session()
        second = shadow.request(
            dict(
                scene=handle,
                size=size,
                out=str(base / "compact"),
                camera=first["camera"],
                outputs=outputs,
            )
        )
        assert first["camera"] == second["camera"]
        assert second["prepared"] == "mmap"
        report["counts"]["prepared_mmap"] += 1
        with np.load(base / "full/data.npz") as f:
            actual = dict(f)
        with np.load(base / "compact/data.npz") as f:
            for name in outputs:
                np.testing.assert_array_equal(actual[name], f[name])
        for frame in ("full", "compact"):
            meta = json.loads((base / frame / "frame.json").read_text())
            for key in (
                "pose_id",
                "observation_id",
                "assembly_id",
                "design_id",
                "positions",
            ):
                assert meta["source"][key] == packet[key]
        report["counts"]["cpu_identical"] += 1
        mask = (actual["object"] >= 0) & (actual["weights"].min(2) > 1e-5)
        assert mask.any(), label
        yx = np.argwhere(mask)
        row["picks"] = []
        for y, x in yx[np.linspace(0, len(yx) - 1, 5, dtype=int)].tolist():
            reference = pick(base / "full", x, y)
            compact = shadow.request(
                dict(op="pick", pixel=[x, y], out=str(base / "compact"))
            )
            assert compact["status"] == reference["status"], (
                label,
                x,
                y,
                reference,
                compact,
            )
            if label == "coincident-control":
                assert compact["status"] == "ambiguous"
            report["counts"]["pixel_" + compact["status"]] += 1
            row["picks"].append(dict(pixel=[x, y], status=compact["status"]))
            if compact["status"] == "ok":
                correspond(packet, compact)
                for k in (
                    "instance",
                    "triangle",
                    "face",
                    "instance_path",
                    "observation_id",
                    "pose_id",
                    "assembly_id",
                    "design_id",
                ):
                    assert compact[k] == reference[k], (label, k)
                for k in ("mesh_point_mm", "weights", "depth"):
                    np.testing.assert_allclose(
                        compact[k], reference[k], atol=1e-8, rtol=0
                    )
                projected = s.request(
                    dict(
                        op="project",
                        points=[compact["mesh_point_mm"]],
                        camera=first["camera"],
                        size=size,
                    )
                )
                np.testing.assert_allclose(
                    projected["pixels"][0], [x, y, compact["depth"]], atol=1e-8, rtol=0
                )
                row["picks"][-1].update(
                    instance=compact["instance"],
                    triangle=compact["triangle"],
                    face=compact["face"],
                )
        if device == "cuda":
            native = shadow.device_frame(
                dict(size=size, camera=first["camera"], outputs=outputs)
            )
            gpu = {k: np.asarray(v) for k, v in native["arrays"].items()}
            same = (actual["triangle"] == gpu["triangle"]) & (
                actual["object"] == gpu["object"]
            )
            row.update(pixels=int(same.size), different_ids=int((~same).sum()))
            if label != "coincident-control":
                # Includes tangent rays and boundaries, never treat IDs as a CAD measurement.
                report["counts"]["gpu_id_mismatches"] += row["different_ids"]
                report["counts"]["gpu_pixels"] += row["pixels"]
                assert same.mean() > 0.995, (label, same.mean())
            good = same & mask
            if good.any():
                row["max_world_error_mm"] = float(
                    abs(actual["world"][good] - gpu["world"][good]).max()
                )
                np.testing.assert_allclose(
                    gpu["world"][good], actual["world"][good], rtol=0, atol=0.002
                )
                np.testing.assert_array_equal(gpu["face"][good], actual["face"][good])
        report["cases"].append(row)
        print(label, plan["triangles"], row.get("different_ids"), flush=True)
    report["times"]["seconds"] = round(time.perf_counter() - start, 5)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["counts"]), report["times"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="extracted archive containing index.json"
    )
    parser.add_argument("--out", type=Path, default=Path("out/observations"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    config = parser.parse_args()
    fixture(config.folder, config.out, config.device)
