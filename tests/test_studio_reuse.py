"""Real static Studio reuse, camera independence and revision boundaries."""

import copy
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from os_render import Session, store, studio

CAM = dict(eye=[0.0, 0.0, 12.0], target=[0.0, 0.0, 0.0], up=[0, 1, 0], span=8.0)
OTHER = dict(CAM, eye=[5.0, 2.0, 12.0])
SIDE = dict(
    CAM, eye=[-6.0, 4.0, 11.0], target=[-0.5, 0.25, 0.0], span=9.5, perspective=True
)
SCENE = dict(
    objects=[
        dict(
            id="left",
            box=[2, 2, 1],
            translate=[-1.4, 0, 0],
            material=dict(color=[0.8, 0.3, 0.1]),
        ),
        dict(
            id="right",
            box=[2, 2, 1],
            translate=[1.4, 0, 0],
            material=dict(kind="metal", color=[0.5, 0.8, 0.3]),
        ),
        dict(
            id="lamp",
            box=[0.3, 0.3, 0.3],
            translate=[0, 2, 1],
            material=dict(emission=2.0, color=[1.0, 0.9, 0.8]),
        ),
    ]
)


class RigValidation(unittest.TestCase):
    def test_preflight(self):
        q = dict(
            op="estimate",
            scene=SCENE,
            size=[64, 48],
            mode="studio",
            outputs=["rgb"],
            studio_rig=CAM,
        )
        with Session() as s:
            s.request(q)
            for bad in [
                None,
                [],
                {},
                dict(CAM, span=0),
                dict(CAM, span=True),
                dict(CAM, span=1e309),
                dict(CAM, target=CAM["eye"]),
                dict(CAM, up=[0, 0, 2]),
                dict(CAM, eye=[1.0, float("nan"), 2.0]),
                dict(CAM, up=[False, 1, 0]),
                dict(CAM, eye="eye"),
                dict(CAM, light=1),
            ]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    s.request(dict(q, studio_rig=bad))
            with self.assertRaises(ValueError):
                s.request(dict(q, mode="solid"))


@unittest.skipUnless(importlib.util.find_spec("mitsuba"), "requires studio")
class StudioReuse(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.s = Session()
        self.addCleanup(self.s.close)
        self.s.request(dict(op="load", scene=SCENE))
        self.options = dict(
            mode="studio",
            size=[64, 48],
            camera=CAM,
            device="cpu",
            outputs=["linear"],
            seed=812,
            spp=3,
            threads=1,
            max_depth=5,
            memory_mb=1536,
        )
        self.count = 0

    def draw(self, session=None, **kwargs):
        self.count += 1
        directory = self.root / str(self.count)
        q = dict(self.options, out=str(directory))
        q.update(kwargs)
        row = (session or self.s).request(q)
        with np.load(directory / "data.npz") as data:
            return row, data["linear"].copy()

    def reference(self, image, scene=SCENE, **opts):
        with Session() as s:
            s.request(dict(op="load", scene=scene))
            cold, baseline = self.draw(s, **opts)
            self.assertEqual(cold["studio_plan"]["scene_cache"], "cold")
            np.testing.assert_allclose(image, baseline, rtol=1e-5, atol=1e-5)

    def check(self, row, state, reused, built):
        plan = row["studio_plan"]
        self.assertEqual(plan["scene_cache"], state)
        self.assertEqual(row["compiled_reused"], state == "compiled")
        self.assertEqual(plan["shape_groups_built"], built)
        self.assertEqual(plan["shape_groups_reused"], reused)
        self.assertEqual(plan["shape_groups"], reused + built)

    def test_camera_and_world(self):
        with patch.object(studio, "_mesh", wraps=studio._mesh) as build:
            first, base = self.draw()
            self.check(first, "cold", 0, 3)
            same, fixed = self.draw(studio_rig=CAM)
            self.check(same, "compiled", 3, 0)
            np.testing.assert_array_equal(base, fixed)
            for camera in (OTHER, SIDE, dict(SIDE, perspective=False)):
                warm, img = self.draw(camera=camera, studio_rig=CAM)
                self.check(warm, "compiled", 3, 0)
                self.assertEqual(warm["studio_plan"]["lighting"], "fixed")
                self.assertGreater(float(np.max(np.abs(img - base))), 0.01)
            self.assertEqual(build.call_count, 3)
        self.reference(img, camera=dict(SIDE, perspective=False), studio_rig=CAM)
        moving, img = self.draw(camera=OTHER)
        self.check(moving, "geometry", 3, 0)
        self.reference(img, camera=OTHER)
        for q in [
            dict(camera=OTHER, preset="science"),
            dict(camera=OTHER, max_depth=6),
        ]:
            row, img = self.draw(**q)
            self.check(row, "geometry", 3, 0)
            self.reference(img, **q)
        again, _ = self.draw(camera=OTHER, max_depth=6)
        self.check(again, "compiled", 3, 0)

    def test_normalization_and_smoothing(self):
        self.draw()
        for q in (
            dict(camera=SIDE),
            dict(camera=CAM),
            dict(smooth_angle=25),
            dict(smooth_angle=20),
            dict(studio_rig=dict(CAM, span=9.0)),
            dict(studio_rig=dict(CAM, span=9.0, target=[0.2, 0, 0])),
        ):
            row, img = self.draw(**q)
            self.check(row, "cold", 0, 3)
            self.reference(img, **q)

    def test_material_pose_and_topology(self):
        current = copy.deepcopy(SCENE)
        self.draw()
        for i, change in [
            (0, dict(translate=[-1.6, 0, 0.2])),
            (0, dict(box=[1.5, 1.75, 0.8])),
            (1, dict(material=dict(kind="metal", color=[0.65, 0.1, 0.2]))),
            (2, dict(material=dict(emission=6.0, color=[0.4, 0.65, 1.0]))),
        ]:
            ident = current["objects"][i]["id"]
            current["objects"][i].update(change)
            self.s.request(dict(op="patch", patch={ident: change}))
            row, img = self.draw()
            self.check(row, "partial", 2, 1)
            self.reference(img, scene=current)
        # Separate material groups becoming one cannot borrow a partial mesh.
        mat = current["objects"][1]["material"]
        self.s.request(dict(op="patch", patch={"left": dict(material=mat)}))
        current["objects"][0]["material"] = mat
        row, img = self.draw()
        self.check(row, "partial", 1, 1)
        self.reference(img, scene=current)
        self.s.request(dict(op="unload"))
        self.assertFalse(self.s.compiled)
        self.s.request(dict(op="load", scene=SCENE))
        self.check(self.draw()[0], "cold", 0, 3)

    def test_failed_native_rebuild(self):
        self.draw()
        with patch.object(studio, "_mesh", side_effect=RuntimeError("build failed")):
            with self.assertRaisesRegex(RuntimeError, "build failed"):
                self.draw(camera=SIDE)
        row, img = self.draw(camera=OTHER)
        self.check(row, "cold", 0, 3)
        self.reference(img, camera=OTHER)

    def test_receipts_preserve_light_frame(self):
        q = dict(checkpoint_dir=str(self.root / "checkpoints"), passes=3)
        first, _ = self.draw(**q)
        second, image = self.draw(studio_rig=OTHER, **q)
        again, copy_image = self.draw(studio_rig=OTHER, **q)
        a, b, c = [r["studio_plan"] for r in (first, second, again)]
        self.assertNotEqual(a["checkpoint_id"], b["checkpoint_id"])
        self.assertEqual(b["checkpoint_id"], c["checkpoint_id"])
        self.assertEqual(b["resumed_tile_passes"], 0)
        self.assertEqual(c["resumed_tile_passes"], 3)
        self.assertEqual(c["scene_cache"], "checkpoint")
        np.testing.assert_array_equal(copy_image, image)

    @unittest.skipUnless(os.environ.get("OS_RENDER_GPU_TEST") == "1", "opt-in real GPU")
    def test_native_device_boundaries(self):
        self.draw()
        opts = dict(device="cuda", vram_mb=2048)
        first, _ = self.draw(**opts)
        self.assertEqual(first["backend"], "cuda-studio")
        self.check(first, "cold", 0, 3)
        warm, img = self.draw(camera=OTHER, **opts)
        self.check(warm, "geometry", 3, 0)
        self.reference(img, camera=OTHER, **opts)
        locked, fixed = self.draw(camera=SIDE, studio_rig=OTHER, **opts)
        self.check(locked, "compiled", 3, 0)
        self.assertEqual(locked["vram_increment_mb"], 320)
        self.assertGreater(warm["vram_increment_mb"], locked["vram_increment_mb"])
        self.reference(fixed, camera=SIDE, studio_rig=OTHER, **opts)
        self.s.request(
            dict(op="patch", patch={"right": {"translate": [1.6, -0.7, 0.3]}})
        )
        row, img = self.draw(camera=SIDE, studio_rig=OTHER, **opts)
        self.check(row, "partial", 2, 1)
        self.assertEqual(row["vram_increment_mb"], first["vram_increment_mb"])
        moved = copy.deepcopy(SCENE)
        moved["objects"][1]["translate"] = [1.6, -0.7, 0.3]
        self.reference(img, scene=moved, camera=SIDE, studio_rig=OTHER, **opts)
        with self.assertRaises(MemoryError):
            self.draw(camera=SIDE, studio_rig=OTHER, device="cuda", vram_mb=321)
        self.assertFalse(self.s.compiled)
        self.check(self.draw()[0], "cold", 0, 3)

    def test_catalog_edits(self):
        objects = [
            dict(id=f"r{i}", asset="part", translate=[2 * (i % 64), 2 * (i // 64), 0])
            for i in range(4097)
        ]
        scene = dict(assets=dict(part=dict(box=[1.5, 1.5, 1.2])), objects=objects)
        handle = store.publish(scene, self.root / "library")["scene"]
        with Session() as prepare:
            prepare.request(dict(op="prepare", scene=handle))
        info = self.s.request(dict(op="load", scene=handle))
        self.assertEqual(info["records"], "indexed")
        opts = dict(camera=dict(CAM, target=[0, 127, 0], eye=[0, 127, 12]))
        first, baseline = self.draw(**opts)
        self.check(first, "cold", 0, 2)
        for i, z in ((4096, 1.7), (4032, 2.3), (4096, 0.0)):
            edit = dict(translate=[0, 2 * (i // 64), z])
            objects[i].update(edit)
            result = self.s.request(dict(op="patch", patch={objects[i]["id"]: edit}))
            self.assertEqual(result["records"], "indexed")
            row, img = self.draw(**opts)
            self.check(row, "partial", 1, 1)
            self.assertGreater(float(np.max(np.abs(baseline - img))), 0.01)
            self.reference(img, scene=scene, **opts)
        # A material edit exits the compact layout and cannot borrow default BSDFs.
        edit = dict(material=dict(color=[0.9, 0.01, 0.2]))
        self.s.request(dict(op="patch", patch={"r4096": edit}))
        objects[4096].update(edit)
        row, img = self.draw(**opts)
        self.reference(img, scene=scene, **opts)

    def test_partition_motion(self):
        # Exercise multiple row blocks and an emitter crossing their boundary
        # without making the minimal regression build a large assembly.
        objects = [
            dict(
                id=f"r{i}",
                box=[0.2, 0.2, 0.3],
                translate=[(i % 16 - 8) * 0.3, (i // 16 - 8) * 0.3, 0.0],
            )
            for i in range(257)
        ]
        with patch("os_render.scene.STUDIO_ROWS", 128):
            scene = dict(objects=objects)
            self.s.request(dict(op="load", scene=scene))
            row, _ = self.draw()
            self.check(row, "cold", 0, 3)
            self.assertEqual(row["studio_plan"]["geometry_blocks_scanned"], 3)
            for moved in ([128], [0, 255], [256]):
                changes = {}
                for i in moved:
                    changes[f"r{i}"] = dict(translate=[i / 256.0, 2.7, 0.3])
                    objects[i].update(changes[f"r{i}"])
                self.s.request(dict(op="patch", patch=changes))
                row, img = self.draw()
                self.check(row, "partial", 3 - len(moved), len(moved))
                self.assertEqual(
                    row["studio_plan"]["geometry_blocks_scanned"], len(moved)
                )
                self.reference(img, scene=scene)
            change = dict(material=dict(emission=1.0, color=[0.5, 0.8, 0.2]))
            for i in (2, 130, 256):
                objects[i].update(change)
            self.s.request(
                dict(op="patch", patch={f"r{i}": change for i in (2, 130, 256)})
            )
            row, img = self.draw()
            self.check(row, "cold", 0, 3)
            self.reference(img, scene=scene)
            self.s.request(
                dict(op="patch", patch={"r2": dict(translate=[-0.2, 0.4, 1.0])})
            )
            objects[2].update(translate=[-0.2, 0.4, 1.0])
            row, img = self.draw()
            self.check(row, "partial", 2, 1)
            self.reference(img, scene=scene)
