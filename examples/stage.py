"""Stage a product on a separately identified neutral photographic plane."""

import argparse
import json
from pathlib import Path

import numpy as np


def stage(scene):
    bottom = min(
        float(np.min(np.asarray(item["vertices"])[:, 2])) for item in scene["objects"]
    )
    # This is illustrative set geometry, never a mechanical observation packet.
    if "observation_id" in scene:
        raise ValueError("stage only neutral product scenes")
    scene["objects"].append(
        dict(
            id="display/stage",
            source="presentation geometry",
            vertices=[
                [x, y, bottom - 0.015]
                for x, y in [(-520, -520), (520, -520), (520, 520), (-520, 520)]
            ],
            triangles=[[0, 1, 2], [0, 2, 3]],
            material=dict(color=[0.36, 0.385, 0.42]),
        )
    )
    scene["camera"] = dict(
        eye=[-45, -103, 32],
        target=[17.5, 0, 0],
        up=[0, 0, 1],
        span=34,
        perspective=True,
    )
    return scene


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("product", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(stage(json.loads(args.product.read_text(encoding="utf-8")))),
        encoding="utf-8",
    )
