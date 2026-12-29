import json
import subprocess
import time
from pathlib import Path

d = Path("out/blind")
d.mkdir(parents=True, exist_ok=True)
a, b = "out/blind/start", "out/blind/end"
scene = dict(
    objects=[
        dict(id="rail", box=[100, 20, 4]),
        dict(
            id="slide",
            box=[20, 26, 6],
            translate=[-20, 0, 5],
            material=dict(color=[0.1, 0.3, 0.8]),
        ),
        dict(
            id="sensor",
            parent="slide",
            radius=4,
            height=8,
            translate=[0, 0, 7],
            material=dict(color=[0.9, 0.2, 0.1]),
        ),
    ]
)
t = time.perf_counter()
p = subprocess.Popen([".venv/Scripts/os-render.exe", "serve"], stdin=-1, stdout=-1)
log = []


def req(**q):
    s = json.dumps(q).encode() + b"\n"
    now = time.perf_counter()
    p.stdin.write(s)
    p.stdin.flush()
    r = p.stdout.readline()
    log.append((q, json.loads(r), len(s), len(r), round(time.perf_counter() - now, 4)))
    print(log[-1][2:], r[:350])
    return json.loads(r)


size = [360, 240]
req(
    op="render",
    scene=scene,
    camera=dict(
        eye=[0, 0, 100], target=[0, 0, 0], up=[0, 1, 0], span=80, perspective=False
    ),
    size=size,
    out=a,
)
cam = json.loads(Path(a, "frame.json").read_text())["camera"]
req(op="pick", out=a, pixel=[120, 120])
req(op="pick", out=a, pixel=[126, 122])
for key in ["slid", "slide"]:
    req(
        op="render",
        patch={key: dict(translate=[20, 0, 5])},
        camera=cam,
        size=size,
        out=b,
    )
req(op="pick", out=b, pixel=[246, 122])
req(op="pick", out=b, pixel=[120, 120])
req(op="compare", before=a, after=b)
print("elapsed", time.perf_counter() - t)
(d / "log.json").write_text(json.dumps(log))
print("bytes", sum(x[2] for x in log), sum(x[3] for x in log))
subprocess.run(
    [
        "pwsh.exe",
        "-NoProfile",
        "-Command",
        f"Get-Process -Name python,os-render | Where-Object {{  $_.Id -eq {p.pid} -or $_.Parent.Id -eq {p.pid} -or $_.Parent.Parent.Id -eq {p.pid}  }} | Select-Object Id,Name,PeakWorkingSet64",
    ]
)
p.stdin.close()
p.wait()
