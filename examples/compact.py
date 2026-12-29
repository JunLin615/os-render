"""Verify a CUDA preview pixel against CAD without storing full hit buffers."""

import json
import os
import subprocess
import sys
from pathlib import Path

from os_render import Session


def verify(root):
    plate = json.loads(Path("out/flight.json").read_text())["plate"]
    s = Session()
    out = Path("out/compact-cad")
    result = s.request(
        dict(
            scene=plate["packet"],
            out=str(out),
            mode="solid",
            device="cuda",
            outputs=["rgb"],
            size=[800, 520],
            camera=plate["camera"],
        )
    )
    picked = s.request(dict(op="pick", out=str(out), pixel=plate["pixel"]))
    assert result["backend"] == "cuda-primary" and picked["status"] == "ok"
    assert picked["triangle"] == plate["cad"]["triangle"]
    cmd = [
        root / ".venv/Scripts/os-mech.exe",
        "pick",
        root / "examples/plate.json",
        plate["packet"],
        "--triangle",
        str(picked["triangle"]),
        "--weights",
        *map(str, picked["weights"]),
    ]
    cad = json.loads(
        subprocess.check_output(cmd, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    )
    assert cad["status"] == "ok" and cad["face"] == plate["cad"]["face"]
    proof = dict(frame=result, pixel=plate["pixel"], pick=picked, cad=cad)
    (out / "verification.json").write_text(json.dumps(proof, indent=2))
    print(cad["status"], cad["triangle"], cad["face"], cad["distance_mm"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
