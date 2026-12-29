"""Manual acceptance. Run from repository root, with optional OS Mech main path."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh as tm

from os_render import Session, compare, pick

out = Path("out")
out.mkdir(exist_ok=True)
s = Session()
report = {}


def draw(name, scene=None, **kw):
    if scene is not None:
        kw.update(scene=scene)
    r = s.request(dict(out=str(out / name), **kw))
    report[name] = r
    return r


def mech(root):
    import tempfile

    packets = Path(tempfile.mkdtemp(dir=out, prefix="cad-"))

    def run(*args):
        return subprocess.run(
            [root / ".venv/Scripts/os-mech.exe", *args],
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )

    for name, pose in [("plate", None), ("slider", 10), ("moved", 15)]:
        design = root / "examples" / ("slider.json" if pose else "plate.json")
        packet = packets / (name + ".json")
        args = ["--position", f"slide={pose}"] if pose else []
        r = run("observe", design, "--out", packet, *args)
        assert not r.returncode, (r.stderr, r.stdout)
        camera = (
            dict(eye=[35, -65, 75], target=[0, 0, 3], span=58)
            if not pose
            else dict(eye=[25, -45, 36], target=[7, 0, 0], span=16)
        )
        draw(name, str(packet), camera=camera, mode="outline", size=[800, 520])
        data = np.load(out / name / "data.npz")
        if pose:
            table = json.loads((out / name / "frame.json").read_text())["objects"]
            idx = next(j for j, m in enumerate(table) if m["instance"] == "slide")
            match = (data["object"] == idx) & (data["normal"][:, :, 2] > 0.99)
            assert np.allclose(data["world"][match, 2], 2)
        else:
            match = (abs(data["normal"][:, :, 2]) < 0.01) & (
                abs(np.linalg.norm(data["world"][:, :, :2], axis=2) - 11) < 0.05
            )
        y, x = np.unravel_index(
            np.where(match, data["weights"].min(2), -1).argmax(), match.shape
        )
        hit = pick(out / name, int(x), int(y))
        assert hit["status"] == "ok", hit
        cmd = [
            "pick",
            design,
            packet,
            "--triangle",
            str(hit["triangle"]),
            "--weights",
            *map(str, hit["weights"]),
        ]
        if pose:
            cmd.extend(["--instance", "slide"])
        r = run(*cmd, *args)
        assert r.returncode == 0, (r.stderr, r.stdout)
        cad = json.loads(r.stdout)
        assert cad["status"] == "ok"
        if not pose:
            assert abs(np.linalg.norm(cad["point_mm"][:2]) - 11) < 1e-6
        report[name].update(
            packet=str(packet), pixel=[int(x), int(y)], pick=hit, cad=cad
        )
        if pose == 10:
            stale = run(*cmd, "--position", "slide=15")
            assert (
                stale.returncode and "pose" in (stale.stderr + stale.stdout).lower()
            ), stale
            report["stale"] = stale.stderr + stale.stdout


def parts():
    ring = tm.creation.annulus(r_min=12, r_max=16, height=5, sections=112)
    notch = tm.creation.box([36, 3, 3]).apply_translation([0, 0, 2.5])
    ring = ring.difference(notch, engine="manifold")
    shell = tm.creation.icosphere(subdivisions=2).apply_scale([21, 14, 11])
    shell = shell.difference(
        tm.creation.icosphere().apply_scale([19, 12, 9]), engine="manifold"
    )
    shell = shell.difference(
        tm.creation.box([60, 60, 24]).apply_translation([0, 0, 16]), engine="manifold"
    )
    shell = shell.difference(
        tm.creation.cylinder(radius=4, height=60).apply_transform(
            tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
        ),
        engine="manifold",
    )
    for name, m in [("ring", ring), ("shell", shell)]:
        scene = dict(
            objects=[
                dict(
                    id=name,
                    vertices=m.vertices.tolist(),
                    triangles=m.faces.tolist(),
                    material=dict(
                        kind="metal", color=[0.32, 0.49, 0.63], roughness=0.36
                    ),
                )
            ]
        )
        draw(name, scene, size=[560, 400], mode="studio", spp=24, threads=4)
    scene = dict(
        assets=dict(part=dict(box=[2, 2, 1])),
        objects=[
            dict(id=f"part{i}", asset="part", translate=[i % 32 * 3, i // 32 * 3, 0])
            for i in range(640)
        ],
    )
    previous = draw("array", scene, camera=dict(view="top"), size=[800, 500])
    current = draw(
        "changed",
        patch={"part302": {"material": dict(color=[1, 0.1, 0.01])}},
        camera=previous["camera"],
        size=[800, 500],
    )
    diff = compare(out / "array", out / "changed")
    assert current["reused"] == 640 and 0 < diff["pixels"] < 400
    report["diff"] = diff


if __name__ == "__main__":
    if len(sys.argv) > 1:
        mech(Path(sys.argv[1]).resolve())
    parts()
    if (out / "product.json").exists():
        draw("section", str(out / "section.json"), size=[1440, 800], max_pixels=1200000)
        draw(
            "product",
            str(out / "product.json"),
            mode="studio",
            preset="precision",
            size=[1280, 800],
            max_pixels=1200000,
            seed=42,
            spp=96,
            passes=3,
            threads=6,
            memory_mb=2304,
        )
    (out / "flight.json").write_text(json.dumps(report, indent=2))
    print({k: v.get("seconds") for k, v in report.items() if isinstance(v, dict)})
