"""Adapt the public beam_expander example to a short, three-field demonstration."""

import json
import sys
from copy import deepcopy
from pathlib import Path

p = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
src, l1, l2 = p["components"]
l2["nominal_pose"]["position_mm"][0] = 36
p["components"] = [l1, l2]
p["observations"][0]["pose"]["position_mm"][0] = 53
p["targets"] = []
for i, wave in enumerate([465, 532, 635]):
    beam = deepcopy(src)
    beam["instance_id"] = f"B{i}"
    beam["nominal_pose"]["position_mm"] = [-17, 0, (i - 1) * 2.9]
    beam["source_model"].update(wavelength_nm=wave, waist_radius_mm=1.33)
    p["components"].append(beam)
Path(sys.argv[2]).write_text(json.dumps(p, indent=2), encoding="utf-8")
