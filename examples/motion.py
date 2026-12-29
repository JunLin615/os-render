"""An indexed spindle in exploded view. Geometry is illustrative."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from os_render import Session


def build():
    scene = dict(
        objects=[
            dict(
                id="base",
                box=[38, 28, 3],
                translate=[0, 0, -2],
                material=dict(color=[0.08, 0.16, 0.25]),
            ),
            dict(
                id="hub",
                height=6,
                radius=11,
                translate=[0, 0, 2.5],
                material=dict(color=[0.23, 0.41, 0.6]),
            ),
            dict(id="joint", group=True),
            dict(
                id="wheel",
                parent="joint",
                height=2,
                radius=10,
                material=dict(color=[0.76, 0.43, 0.12]),
            ),
            dict(
                id="arm",
                parent="joint",
                box=[16, 3, 2],
                translate=[6, 0, 2],
                material=dict(color=[0.15, 0.22, 0.29]),
            ),
            dict(
                id="pin",
                parent="joint",
                height=4,
                radius=1.4,
                translate=[12, 0, 4],
                material=dict(color=[1, 0.33, 0.05]),
            ),
        ]
    )
    timeline = []
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 36, endpoint=False)):
        c, s = np.cos(a), np.sin(a)
        mat = [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 7 + 5 * (1 - c)], [0, 0, 0, 1]]
        timeline.append(
            dict(
                time=i / 12,
                camera=dict(eye=[65 * s, -65 * c, 48], target=[0, 0, 6], span=42),
                patch=dict(joint=dict(matrix=mat)),
            )
        )
    return dict(
        scene=scene,
        timeline=timeline,
        out="out/motion",
        size=[360, 280],
        mode="outline",
    )


if __name__ == "__main__":
    q = build()
    frames = Session().request(q)["frames"]
    images = [Image.open(Path(f["out"]) / "rgb.png") for f in frames]
    images[0].save(
        "out/spindle.gif", save_all=True, append_images=images[1:], duration=80, loop=0
    )
    Path("out/motion.json").write_text(json.dumps(q))
