import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from os_render import Session
from os_render.observe import handle
from os_render.scene import compile_scene, project


class Observation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.session = Session()
        self.session.request(
            {
                "op": "load",
                "scene": {
                    "objects": [
                        {"id": "case", "box": [6, 5, 4]},
                        {"id": "core", "box": [2, 2, 2]},
                    ]
                },
            }
        )
        self.meshes = compile_scene(self.session.scene, self.session.cache)

    def send(self, op, **kwargs):
        return handle(
            self.session,
            self.meshes,
            {"op": op, "out": str(self.path), "size": [80, 60], **kwargs},
        )

    def test_planning(self):
        result = self.send(
            "observe", target="core", probes=6, max_images=1, context_bytes=256
        )
        self.assertLessEqual(len(json.dumps(result)), 256)
        report = json.loads(Path(result["manifest"]).read_text())
        self.assertEqual(report["candidates"][0]["blockers"][0]["id"], "case")
        self.assertEqual(len(report["views"]), 1)
        self.assertEqual(report["views"][0]["action"], "cut")
        self.assertGreater(report["estimated_coverage"], 0)
        self.assertEqual(report["area_mm2"], 24)
        self.assertEqual(len(self.session.scene["objects"]), 2)

    def test_query(self):
        batch = self.send(
            "query",
            rays=[
                {"origin": [0.25, 0.1, 5], "direction": [0, 0, -2]},
                {"origin": [0, 0, 5], "direction": [0, 0, 1]},
                {"origin": [0, 0, 5], "direction": [0, 0, -1]},
            ],
            layers=2,
        )
        hit, miss, tie = batch["results"]
        self.assertEqual(hit["status"], "ok")
        self.assertEqual(hit["count"], 4)
        self.assertEqual(miss["status"], "miss")
        self.assertEqual(tie["status"], "ambiguous")
        for i, item in enumerate(hit["hits"]):
            mesh = self.meshes[i]
            self.assertEqual(item["distance_mm"], 3 + i)
            vertices = mesh["vertices"][mesh["triangles"][item["triangle"]]]
            np.testing.assert_allclose(
                item["weights"] @ vertices, item["mesh_point_mm"]
            )

    def test_dataset(self):
        result = self.send("dataset", views=[{"view": "top"}, {"perspective": True}])
        self.assertEqual(result["instances"], {"1": "case", "2": "core"})
        p = [0.2, -1, 0.4]
        for f in result["frames"]:
            expected = project(f["camera"], 80, 60, [p])[0, :2]
            h = np.array(f["projection"]) @ [*p, 1]
            np.testing.assert_allclose(h[:2] / h[-1], expected)
            path = self.path / f["folder"]
            with (
                Image.open(path / "instances.png") as image,
                np.load(path / "data.npz") as data,
            ):
                np.testing.assert_array_equal(np.asarray(image), data["object"] + 1)
                self.assertEqual(list(f["boxes"]), ["1"])

    def test_limits(self):
        with self.assertRaises(TimeoutError):
            self.send("query", timeout=0)
        with self.assertRaises(ValueError):
            self.send("dataset", outputs=["rgb"])
        with self.assertRaises(ValueError):
            self.send("observe", id="missing")
