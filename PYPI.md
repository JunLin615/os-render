# OS Render

Render a scene, pick a pixel and recover the corresponding geometry.
OS Render runs locally without a display. It supports engineering images,
depth and object buffers, OS Mech observations and persistent render queues.
The core runs on the CPU. The optional Studio extra adds path tracing and
support for compatible CUDA devices.

## Start with the CPU

Use a fresh virtual environment. CPython 3.12 x64 is the reference configuration.

```sh
python -m pip install os-render
os-render doctor --device cpu
os-render capabilities scene
```

In an empty working directory, render a box and pick its centre.

```python
from os_render import Session

scene = {"objects": [{"id": "box", "box": [4, 3, 2]}]}
with Session() as session:
    frame = session.request({
        "op": "render", "scene": scene, "size": [320, 240], "out": "box-frame"
    })
    hit = session.request({"op": "pick", "out": "box-frame", "pixel": [160, 120]})
    print(frame["backend"], hit["id"])
```

For path tracing, use `python -m pip install "os-render[studio]"`.
Run `os-render doctor --device cuda` to check a GPU before requesting it.
Windows x64 and Linux x64 have CPU core coverage. Linux Studio and CUDA
remain unverified for this release.

Use trusted local requests and assets. Give each job a separate output directory.
Shared scene storage and the durable queue require a local filesystem with
hard links. For inline scenes, use `os-render serve`.

[中文文档](https://github.com/JunLin615/os-render#readme) ·
[Studio](https://github.com/JunLin615/os-render/blob/main/STUDIO.md) ·
[Queue](https://github.com/JunLin615/os-render/blob/main/DURABLE.md) ·
[Releases](https://github.com/JunLin615/os-render/releases)

OS Render is MIT licensed. Dependencies retain their own licenses.
