"""Add a separate illustrative housing to the three-source fixture."""

import json
import sys
from pathlib import Path

from os_render.optics import adapt, revolve


def assembly(scene, section):
    result = adapt(scene, rays=section, radius=0.047)
    dark = [0.062, 0.087, 0.12]
    steel = [0.375, 0.47, 0.55]
    brass = [0.91, 0.485, 0.129]

    def ring(name, start, end, bore, rim, color=dark, rough=0.27):
        bevel = min(0.18, (end - start) * 0.26, (rim - bore) * 0.26)
        a, b, c, d = start, end, bore, rim
        v, f = revolve(
            [
                (a, c),
                (b, c),
                (b, d - bevel),
                (b - bevel, d),
                (a + bevel, d),
                (a, d - bevel),
            ],
            half=section,
        )
        result["objects"].append(
            dict(
                id="housing/" + name,
                vertices=v.tolist(),
                triangles=f.tolist(),
                source="illustrative only",
                material=dict(kind="metal", color=color, roughness=rough),
            )
        )

    ring("body", -3, 39, 6.38, 7.6)
    ring("aperture", 16, 16.6, 3.7, 6.37, brass)
    ring("stop-mount", 16.61, 18, 5, 6.37)
    for i, x in enumerate([-3.4, 33]):
        ring(f"collar{i}", x, x + 6.4, 7.61, 9.05)
        ring(f"trim{i}", x + 0.44, x + 1.02, 9.06, 9.23, brass, 0.18)
        for j in range(6):
            pos = x + 1.55 + 0.71 * j
            ring(f"groove{i}/{j}", pos, pos + 0.49, 9.06, 9.28)
    ring("retainer", -3.25, 0.47, 5.58, 6.37, steel)
    ring("back", 36.01, 39.25, 5.56, 6.37, steel)
    ring("seat1", 2.61, 4.1, 5.54, 6.37)
    ring("seat2", 32.1, 33.79, 5.54, 6.37)
    ring("sleeve", 3.1, 13.1, 7.61, 8.18, steel)
    ring("scale", 13.2, 19.2, 7.61, 8.32)
    ring("index", 19.23, 19.91, 7.61, 8.32, brass)
    ring("grip", 20, 32.91, 7.61, 8.33)
    for j in range(12):
        x = 20.8 + 0.95 * j
        ring(f"ridge{j}", x, x + 0.73, 8.34, 8.81)
    result["camera"] = dict(
        eye=[6, -135, 16] if section else [-57, -83, 44],
        target=[18, 0, 0],
        up=[0, 0, 1],
        span=42 if section else 35,
        perspective=not section,
    )
    return result


if __name__ == "__main__":
    packet = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for label in ("section", "product"):
        scene = assembly(packet, label == "section")
        (out / (label + ".json")).write_text(
            json.dumps(scene, allow_nan=False), encoding="utf8"
        )
        print(
            label,
            len(scene["objects"]),
            sum(len(o["triangles"]) for o in scene["objects"]),
        )
