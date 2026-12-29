"""Indexed object identity and batched recasts on compact and archived frames."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from os_render import Session, compare, frame_objects, pick, store
from os_render.durable import Queue


def grid(n=4096):
    return dict(
        assets={"cube": dict(box=[1.65, 1.6, 1])},
        objects=[
            dict(
                id=f"部件-{i}",
                asset="cube",
                translate=[2 * (i % 64), 2 * (i // 64), 0],
                instance_path=["台架", str(i)],
            )
            for i in range(n)
        ],
    )


class Selection(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.s = Session()
        self.addCleanup(lambda: self.s.close())
        self.scene = grid()
        self.h = store.publish(self.scene, self.root / "store")["scene"]
        self.cfg = dict(
            size=[256, 256],
            object_table="auto",
            storage="npy",
            camera=dict(view="top", target=[63, 63, 0], span=128),
            outputs=["object", "depth"],
        )

    def test_index(self):
        dst = self.root / "frame"
        r = self.s.request(dict(self.cfg, scene=self.h, out=dst))
        self.assertEqual(r["object_table"], "indexed")
        self.assertIn("objects.bin", r["files"])
        self.assertLess((dst / "frame.json").stat().st_size, 4096)
        objects = frame_objects(dst)
        self.assertEqual(len(objects), 4096)
        self.assertEqual(objects[np.int64(1024)]["id"], "部件-1024")
        self.assertEqual(objects[-1]["instance_path"], ["台架", "4095"])
        self.assertEqual(objects[1023:1026], list(objects)[1023:1026])
        with self.assertRaises(IndexError):
            _ = objects[-4097]
        other = self.root / "after"
        self.s.request(
            dict(
                self.cfg,
                camera=r["camera"],
                out=other,
                patch={"部件-1545": {"translate": [130, 6, 1]}},
            )
        )
        self.assertEqual(
            (other / "objects.bin").read_bytes(), (dst / "objects.bin").read_bytes()
        )
        self.assertEqual(
            compare(dst, other)["affected"]["before"][0]["id"], "部件-1545"
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            self.s.request(dict(op="pick", out=dst, pixels=[[11, 5]]))
        binfile = dst / "objects.bin"
        payload = bytearray(binfile.read_bytes())
        payload[9] ^= 1
        binfile.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "checksum"):
            frame_objects(dst)
        with self.assertRaisesRegex(ValueError, "checksum"):
            compare(other, dst)

    def test_recast(self):
        first = self.root / "frame"
        self.s.request(dict(op="prepare", scene=self.h, spatial=True))
        self.s = Session()
        self.s.request(dict(self.cfg, scene=self.h, out=first))
        pixels = [[i % 64 * 4 + 1, i // 64 * 4 + 2] for i in range(4096)]
        q = dict(
            op="pick",
            out=first,
            pixels=pixels,
            report_dir=self.root / "batch",
            context_bytes=550,
        )
        summary = self.s.request(q)
        self.assertTrue(summary["truncated"])
        self.assertEqual(summary["spatial"]["cache"], "mmap")
        self.assertEqual(summary["counts"], {"ok": 4096})
        records = json.loads(Path(summary["manifest"]).read_bytes())
        self.assertEqual(pixels, records["pixels"])
        self.assertEqual(
            self.s.request({"op": "pick", "out": first, "pixels": pixels[:2]})[
                "spatial"
            ]["cache"],
            "memory",
        )
        for i, r in enumerate(records["results"]):
            self.assertEqual(r["id"], f"部件-{(63 - i // 64) * 64 + i % 64}")
            self.assertAlmostEqual(r["mesh_point_mm"][2], 0.5)
        for i in (0, 1024, 4095):
            one = self.s.request(dict(op="pick", out=first, pixel=pixels[i]))
            self.assertEqual(one, records["results"][i])
        self.assertEqual(self.s.request({"op": "unload"})["status"], "unloaded")
        self.assertIsNone(self.s.scene_id)
        with self.assertRaisesRegex(ValueError, "supply scene"):
            self.s.request(dict(op="pick", out=first, pixel=pixels[0]))
        self.assertEqual(
            self.s.request(dict(op="pick", scene=self.h, out=first, pixel=pixels[0])),
            records["results"][0],
        )

    def test_archives_and_caps(self):
        source = dict(
            objects=[
                dict(
                    id=f"f{i}",
                    box=[1, 1, 1],
                    translate=[0, 0, -2 * i],
                    material={"alpha": 0.5},
                )
                for i in range(8)
            ]
        )
        for archived in [True, False]:
            dst = self.root / str(archived)
            self.s.request(
                dict(
                    scene=source,
                    size=[72, 64],
                    camera=dict(view="top", span=2, perspective=True),
                    object_table="indexed",
                    outputs=["hits"] if archived else ["depth"],
                    out=dst,
                )
            )
            pixels = [[33, 37], [0, 0], [29, 38], [33, 37]]
            req = dict(
                op="pick",
                out=dst,
                pixels=pixels,
                context_bytes=200000,
                max_candidates=128,
            )
            reply = self.s.request(req)
            for pos, actual in zip(pixels, reply["results"]):
                one = self.s.request(dict(op="pick", out=dst, pixel=pos))
                self.assertEqual(actual, one)
                if archived:
                    self.assertEqual(actual, pick(dst, *pos))
            shorter = self.s.request(dict(req, max_candidates=3))["results"][0]
            self.assertEqual(shorter["status"], "ambiguous")
            self.assertTrue(shorter["truncated"])
            self.assertGreater(shorter["candidate_count"], 3)
            self.assertEqual(len(shorter["candidates"]), 3)
            for invalid in [
                dict(pixels=[]),
                dict(pixels=[[0, 0]] * 4097),
                dict(pixel=[1, 1]),
                dict(pixels=[[True, 1]]),
                dict(pixels=[[60, -1]]),
                dict(context_bytes=128),
                dict(report_dir=dst),
                dict(max_candidates=1),
            ]:
                with self.assertRaises(ValueError):
                    self.s.request(dict(req, **invalid))

    def test_queue_reordered(self):
        q = Queue(self.root / "queue")
        a = q.apply(dict(self.cfg, scene=self.h))["out"]
        self.scene["objects"].reverse()
        b = self.root / "reordered"
        self.s.request(dict(self.cfg, scene=self.scene, object_table="inline", out=b))
        self.assertEqual(compare(a, b)["pixels"], 0)
        self.assertEqual(frame_objects(a)[0], frame_objects(b)[-1])
        with self.assertRaisesRegex(ValueError, "object_table"):
            q.submit(dict(self.cfg, scene=self.h, object_table="unknown"))
