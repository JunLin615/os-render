"""Independent recompile checks for projection reuse and sparse BVH refitting."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import Session, store


class Editing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.number = 0
        self.grid = [
            dict(
                id=f"part-{i}", asset="a", translate=[2 * (i % 48), 2 * (i // 48), 0.5]
            )
            for i in range(2285)
        ]
        self.grid[3].update(parent="arm")
        self.grid[6].update(parent="arm")
        self.grid.insert(47, dict(id="arm", group=True, parent="root"))
        self.grid.append(dict(id="root", group=True))
        self.scene = dict(assets={"a": {"box": [1.7, 1.5, 1]}}, objects=self.grid)
        self.view = dict(eye=[48, 48, 240], target=[48, 48, 0], up=[0, 1, 0], span=103)
        self.s = Session()
        self.addCleanup(self.s._clear)

    def verify(self, q):
        fresh = Session()
        self.number += 1
        root = self.root / str(self.number)
        before = self.s.request(dict(q, out=str(root / "new")))
        fresh.request(dict(q, scene=self.scene, out=str(root / "expected")))
        dirs = [root / d for d in ("new", "expected")]
        states = [json.loads((d / "frame.json").read_text()) for d in dirs]
        for key in ["objects", "geometry_id", "visibility", "camera"]:
            self.assertEqual(states[0][key], states[1][key])
        for name in ["data.npz", "hits.npz"]:
            if name == "hits.npz" and "hits" not in q["outputs"]:
                continue
            with np.load(dirs[0] / name) as a, np.load(dirs[1] / name) as b:
                self.assertEqual(sorted(a.files), sorted(b.files))
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
        return before

    def test_series(self):
        mapping = {o["id"]: o for o in self.grid}
        handle = store.publish(self.scene, self.root / "store")["scene"]
        Session().request(dict(op="prepare", scene=handle, spatial=True))
        initial = self.s.request(dict(op="load", scene=handle))
        self.assertEqual(initial["prepared"], "mmap")
        q = dict(
            size=[189, 187],
            camera=self.view,
            outputs=[
                "rgb",
                "object",
                "triangle",
                "weights",
                "world",
                "depth",
                "normal",
            ],
        )
        self.verify(q)
        rays = [
            dict(origin=[x + 0.18, y + 0.11, 9], direction=[0, 0, -1])
            for x in (6, 9, 12, 30, 56, 60, 98)
            for y in (0, 2, 8, 94)
        ]
        query = dict(op="query", rays=rays, layers=4, context_bytes=300000)
        self.assertEqual(self.s.request(query)["spatial"]["cache"], "mmap")

        def apply(name, **change):
            mapping[name].update(change)
            self.s.request(dict(op="patch", patch={name: change}))

        apply("root", translate=[3.1, 2.0, 1.0])
        apply("part-2284", translate=[30, 8, 1.8])
        apply("arm", translate=[0.4, 0, 0.5])
        self.assertGreaterEqual(self.verify(q)["reused"], 1024)
        moved = self.s.request(query)
        self.assertEqual(moved["spatial"]["cache"], "refit")
        self.assertEqual(moved["spatial"]["updated_objects"], 3)

        def reference():
            return Session().request(dict(query, scene=self.scene))["results"]

        self.assertEqual(moved["results"], reference())
        self.assertEqual(self.s.request(query)["spatial"]["cache"], "memory")
        # Uncover a previous surface. The last Morton leaf is partial.
        apply("part-2284", translate=[98, 94, 1.8])
        self.assertGreater(self.verify(q)["reused"], 2000)
        self.assertEqual(self.s.request(query)["results"], reference())
        q["outputs"].extend(["hits", "visibility"])
        self.verify(q)
        apply("part-4", translate=[56, 2, 2.5])
        apply("part-33", material=dict(alpha=0.52))
        self.assertGreater(self.verify(q)["reused"], 0)
        self.assertEqual(self.s.request(query)["results"], reference())
        apply("part-3", hidden=True)
        self.assertEqual(self.verify(q)["reused"], 0)
        self.assertEqual(self.s.request(query)["results"], reference())
        apply("arm", translate=[1, 2, 1])
        self.verify(q)
        self.assertEqual(self.s.request(query)["results"], reference())
        with self.assertRaises(ValueError):
            self.s.request(dict(op="patch", patch={"root": dict(matrix=[[2]])}))
        self.verify(q)

    def test_culling(self):
        from os_render.scene import compile_scene, fit
        from os_render.screen import _visible, coverage, fragments

        meshes = compile_scene(self.scene, {})

        def check():
            pass

        packed = meshes.packed()
        merged = dict(vertices=packed.vertices, triangles=packed.indices)
        rng = np.random.default_rng(31)
        for i in range(20):
            eye = [*rng.uniform(-36, 115, 2), 160]
            center = [*rng.uniform(-5, 100, 2), 0]
            camera = fit(
                meshes,
                99,
                71,
                dict(
                    eye=eye,
                    target=center,
                    perspective=bool(i % 2),
                    span=rng.uniform(3, 37),
                ),
            )
            self.assertFalse(_visible(packed, camera, 99, 71).all())
            p, t, b, z, obj, _ = coverage(meshes, camera, 99, 71, {}, {}, check)
            pix, flat, weights, depth = fragments(merged, camera, 99, 71, check, 200000)
            ix = np.lexsort((flat, depth, pix))
            for a, expected in [
                (p, pix),
                (t + packed.first[obj], flat),
                (b, weights),
                (z, depth),
            ]:
                np.testing.assert_array_equal(a, expected[ix])
        with self.assertRaisesRegex(ValueError, "behind eye"):
            cam = fit(meshes, 100, 100, dict(eye=[0, 0, 0.9], target=[0, 0, 0], span=4))
            coverage(meshes, cam, 100, 100, {}, {}, check)

    def test_binary_labels(self):
        self.scene["objects"][0]["class_id"] = 65535
        q = dict(
            scene=self.scene,
            op="dataset",
            size=[240, 220],
            views=[self.view],
            outputs=["object"],
            storage="npy",
            mask_format="npy32",
            out=str(self.root / "binary"),
        )
        d = self.s.request(q)
        path = self.root / "binary"
        self.assertLess(len(json.dumps(d)), 4096)
        mask = np.load(path / "0" / d["mask"])
        boxes = np.load(path / "0" / d["frames"][0]["boxes"])
        self.assertEqual(mask.dtype, np.uint32)
        self.assertEqual(np.load(path / d["classes"])[1], 65535)
        self.assertEqual(np.load(path / d["local_to_world"]).shape, (2286, 4, 4))
        np.testing.assert_array_equal(mask, np.load(path / "0" / "object.npy") + 1)
        for label, x0, y0, x1, y1 in boxes[::151]:
            y, x = np.nonzero(mask == label)
            self.assertEqual((min(x), min(y), max(x) + 1, max(y) + 1), (x0, y0, x1, y1))
