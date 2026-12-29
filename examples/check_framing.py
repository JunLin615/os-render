"""Audit examples.orbit's fixed-light request against Studio's compiled softboxes.

Run with the matching wheel and CPU Studio. This diagnostic reads the native
scene solely to check the independent planner. It never imports the planner.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from os_render import Session


def measured_panels(session, camera, rig, folder):
    result = session.request(
        dict(
            mode="studio",
            device="cpu",
            camera=camera,
            studio_rig=rig,
            threads=1,
            preset="precision",
            size=[64, 36],
            spp=1,
            outputs=["rgb"],
            out=str(folder),
        )
    )
    assert result["backend"] == "cpu-studio"
    import mitsuba as mi

    # Mitsuba rectangles use local coordinates [-1, 1]^2 at z=0.
    params = mi.traverse(session.compiled["scene"])
    square = np.array([[-1, -1, 0, 1], [1, -1, 0, 1], [1, 1, 0, 1], [-1, 1, 0, 1]])
    panels = []
    for i in range(3):
        matrix = np.array(params[f"light{i}.to_world"].matrix, dtype=np.float64)
        corners = (square @ matrix.T)[:, :3]
        panels.append(np.asarray(rig["target"]) + rig["span"] * corners)
    return np.stack(panels)


def intersects(panel, camera, size):
    """Clip the actual quadrilateral to the five planes of the infinite frustum."""

    def unit(x):
        return x / np.linalg.norm(x)

    vector = np.subtract(camera["target"], camera["eye"])
    z = unit(vector)
    x = unit(np.cross(z, camera["up"]))
    y = np.cross(x, z)
    h = 0.5 * camera["span"] / np.linalg.norm(vector)
    w = h * size[0] / size[1]
    poly = (panel - camera["eye"]) @ np.stack([x, y, z], axis=1)
    for normal in ([0, 0, 1], [1, 0, w], [-1, 0, w], [0, 1, h], [0, -1, h]):
        result = []
        a = poly[-1]
        da = np.dot(normal, a)
        for b in poly:
            db = np.dot(normal, b)
            if (da >= 0) != (db >= 0):
                result.append(a + (b - a) * (da / (da - db)))
            if db >= 0:
                result.append(b)
            a, da = b, db
        if not result:
            return False
        poly = result
    return True


def check(request, root):
    source = request.read_bytes()
    q = json.loads(source)
    cameras = q["views"]
    if not all(c["perspective"] for c in cameras):
        raise ValueError("expected a perspective orbit")
    first = cameras[0]
    original = {k: first[k] for k in ("eye", "target", "up", "span")}
    scene = request.parent / q["scene"]
    root.mkdir(parents=True, exist_ok=False)
    report = dict(
        request_sha256=hashlib.sha256(source).hexdigest(),
        stage_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
        frames=len(cameras),
        panels_checked=3 * len(cameras),
    )
    with Session() as session:
        session.request(dict(op="load", scene=str(scene.resolve(strict=True))))
        for name, rig in (("first_view", original), ("planned", q["studio_rig"])):
            panels = measured_panels(session, first, rig, root / name)
            hits = [
                [i, j]
                for i, camera in enumerate(cameras)
                for j, panel in enumerate(panels)
                if intersects(panel, camera, q["size"])
            ]
            report[name] = dict(
                frustum_intersections=hits, affected_views=len({i for i, j in hits})
            )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {name: report[name]["affected_views"] for name in ("first_view", "planned")}
        )
    )
    if report["planned"]["affected_views"]:
        raise ValueError("a compiled light enters at least one frustum")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("root", type=Path)
    check(**vars(parser.parse_args()))
