"""Batch retries may reuse a root. Never consume unpublished or stale children."""

import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

from os_render import EXAMPLE, Session, compare, frame_objects, frame_visibility


class BatchMarkers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.opts = dict(
            scene=EXAMPLE,
            size=[32, 24],
            outputs=["object", "depth", "visibility"],
            object_table="shared",
            timeline=[{}, {}],
            snapshot_storage="delta",
        )

    def check_refusal(self, folder, message):
        with self.assertRaisesRegex(ValueError, message):
            frame_objects(folder)
        with self.assertRaisesRegex(ValueError, message):
            frame_visibility(folder)
        with self.assertRaisesRegex(ValueError, message):
            compare(folder, folder)
        with self.assertRaisesRegex(ValueError, message):
            Session().request(
                dict(op="pick", out=folder, pixel=[14, 12], scene=EXAMPLE)
            )
        with self.assertRaisesRegex(ValueError, message):
            Session().request(dict(op="load", scene=folder / "scene.json"))

    def test_interrupt_and_retry(self):
        flag = dict(context_bytes=500)
        for i, (a, b, c) in enumerate([({}, {}, {}), (flag, {}, flag), ({}, flag, {})]):
            root = self.path / str(i)
            req = dict(self.opts, out=root)
            old = Session().request(dict(req, **a))
            self.assertEqual(old.get("truncated", False), bool(a))
            self.assertTrue(frame_objects(root / "1"))
            with self.assertRaises(ValueError):
                Session().request(
                    dict(
                        req,
                        timeline=[
                            dict(patch=dict(block=dict(translate=[1, 0, 0]))),
                            dict(size=[0, 5]),
                        ],
                        **b,
                    )
                )
            self.assertEqual(
                json.loads((root / "render.json").read_bytes())["status"], "incomplete"
            )
            self.check_refusal(root / "0", "incomplete")
            self.check_refusal(root / "1", "incomplete")
            Session().request(dict(req, timeline=[{}], **c))
            self.assertFalse((root / ".incomplete-render").exists())
            self.assertEqual(
                len(json.loads((root / "render.json").read_bytes())["frames"]), 1
            )
            self.assertEqual(frame_objects(root / "0")[0]["id"], "block")
            self.assertTrue(frame_visibility(root / "0").any())
            self.check_refusal(root / "1", "stale")
            Session().request(
                dict(
                    scene=EXAMPLE,
                    views=[dict(view="top")],
                    size=[24, 24],
                    outputs=["object"],
                    out=root,
                )
            )
            self.assertTrue(frame_objects(root / "0"))
            with self.assertRaisesRegex(ValueError, "stale"):
                Session().request(dict(op="load", scene=root / "0" / "scene.json"))
            Session().request(
                dict(scene=EXAMPLE, out=root, size=[24, 24], outputs=["object"])
            )
            self.assertTrue(frame_objects(root))
            self.check_refusal(root / "0", "stale")

    def test_budget_change_single(self):
        req = dict(scene=EXAMPLE, size=[32, 24], out=self.path, outputs=["object"])
        Session().request(dict(req, context_bytes=256))
        with self.assertRaises(ValueError):
            Session().request(dict(req, size=[0, 1]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            frame_objects(self.path)
        Session().request(dict(req, size=[16, 16]))
        self.assertEqual(
            json.loads((self.path / "render.json").read_bytes())["size"], [16, 16]
        )
        self.assertTrue(frame_objects(self.path))

    def test_from_child_directory(self):
        for layout, archive in (("shared", "delta"), ("inline", "full")):
            root = self.path / layout
            q = dict(self.opts, object_table=layout, snapshot_storage=archive, out=root)
            Session().request(q)
            with chdir(root / "1"):
                self.assertEqual(frame_objects(".")[0]["id"], "block")
                self.assertTrue(frame_visibility(".").any())
                reply = Session().request(
                    dict(op="pick", scene="scene.json", out=".", pixel=[14, 12])
                )
                self.assertEqual(reply["id"], "block")
                self.assertEqual(compare(".", ".", out=root / "diff")["pixels"], 0)
            Session().request(dict(q, timeline=[{}]))
            with chdir(root / "1"):
                self.check_refusal(Path("."), "stale")

    def test_dataset_receipt(self):
        req = dict(
            op="dataset",
            scene=EXAMPLE,
            size=[32, 24],
            out=self.path,
            object_table="shared",
            outputs=["object"],
        )
        Session().request(dict(req, count=3))
        self.assertTrue(frame_objects(self.path / "2"))
        Session().request(dict(req, count=1))
        with self.assertRaisesRegex(ValueError, "stale"):
            frame_objects(self.path / "2")
        (self.path / ".incomplete-dataset").touch()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            frame_objects(self.path / "0")
