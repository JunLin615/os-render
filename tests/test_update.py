"""Geometry transfer counts, deferred changes and exact comparisons after motion."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import Session, store


def grid():
    return dict(
        assets={"cube": dict(box=[1.4, 1.3, 0.8])},
        objects=[
            dict(id=str(i), asset="cube", translate=[2 * (i % 12), 2 * (i // 12), 0.0])
            for i in range(144)
        ],
    )


class Update(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_update(self):
        with tempfile.TemporaryDirectory() as d:
            s = Session()
            plain = grid()
            shared = store.publish(plain, Path(d) / "store")["scene"]
            Session().request(dict(op="prepare", scene=shared))
            s.request(dict(op="load", scene=shared))
            options = dict(
                size=[289, 210],
                outputs=[
                    "object",
                    "triangle",
                    "weights",
                    "normal",
                    "depth",
                    "world",
                    "linear",
                ],
            )
            first = s.device_frame(options)
            self.assertEqual(first["gpu_update"]["strategy"], "build")
            old = np.array(first["arrays"]["world"], copy=True)
            options["camera"] = first["camera"]

            def change(i, **fields):
                plain["objects"][i].update(fields)
                s.request(dict(op="patch", patch={str(i): fields}))

            def compare(kind, n):
                actual = s.device_frame(options)
                expected = Session().device_frame(dict(options, scene=plain))
                self.assertEqual(actual["gpu_update"]["strategy"], kind)
                self.assertEqual(actual["gpu_update"]["vertices"], n)
                for k, raw in actual["arrays"].items():
                    arr = np.asarray(raw)
                    truth = np.asarray(expected["arrays"][k])
                    if k in ("object", "triangle"):
                        np.testing.assert_array_equal(arr, truth)
                    else:
                        np.testing.assert_allclose(
                            arr, truth, rtol=0, atol=1e-8, equal_nan=True
                        )
                return actual

            change(65, translate=[10.4, 9.8, 0])
            after = compare("vertex_patch", 8)
            self.assertEqual(after["reused"], 143)
            self.assertGreater(
                np.sum(
                    np.asarray(first["arrays"]["object"])
                    != np.asarray(after["arrays"]["object"])
                ),
                0,
            )
            np.testing.assert_array_equal(old, np.asarray(first["arrays"]["world"]))
            change(32, translate=[15.6, 4.0, 0])
            change(35, translate=[21.7, 3.8, 0])
            change(60, material={"color": [0.9, 0.2, 0.1]})
            compare("vertex_patch", 16)
            compare("reuse", 0)
            change(0, translate=[-100.0, 0.0, 0.0])
            options.pop("camera")
            compare("build", 144 * 8)
            with self.assertRaises(KeyError):
                s.request(dict(op="patch", patch={"65": dict(asset="missing")}))
            s.request(dict(op="load", scene=grid()))

    def test_parent(self):
        q = grid()
        q["objects"].append(dict(id="g", group=True))
        q["objects"][32]["parent"] = "g"
        s = Session()
        s.request(dict(op="load", scene=q))
        old = s._meshes.packed()
        s.request(dict(op="patch", patch={"g": dict(translate=[0.1, 0, 0])}))
        new = s._meshes.packed()
        self.assertIs(old.indices, new.indices)
        self.assertIsNot(old.vertices, new.vertices)
        self.assertEqual(s._meshes.moved, (32,))
        np.testing.assert_array_equal(
            np.where((old.vertices != new.vertices).any(1))[0], np.arange(256, 264)
        )
