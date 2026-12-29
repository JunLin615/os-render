"""Compare bounded projections to multi-hit evidence and analytic occlusions."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from os_render import Session, frame_objects, frame_visibility


class Visibility(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scene = dict(
            assets={"box": {"box": [1.6, 1.6, 1]}},
            objects=[
                dict(
                    id=f"part{i}",
                    asset="box",
                    translate=[i % 32 * 2, i // 32 % 32 * 2, i // 1024 * 2],
                )
                for i in range(2113)
            ],
        )
        self.view = dict(eye=[31, 31, 100], target=[31, 31, 0], up=[0, 1, 0], span=64)
        self.q = dict(
            size=[128, 128],
            camera=self.view,
            object_table="auto",
            outputs=["visibility"],
        )

    def test_reuse(self):
        with Session() as session:
            session.request(dict(op="load", scene=self.scene))
            for frame, patches in enumerate(
                [{}, {"part2048": [-30, 10, 4]}, {"part1024": [2, 0, 9]}, {}]
            ):
                opts = dict(self.q, out=self.root / str(frame))
                if patches:
                    edits = {k: dict(translate=v) for k, v in patches.items()}
                    for k, v in patches.items():
                        self.scene["objects"][int(k[4:])]["translate"] = v
                    opts["patch"] = edits
                actual = session.request(opts)
                self.assertEqual(actual["visibility"], "visibility.npy")
                if frame == 3:
                    self.assertEqual(actual["reused"], 2113)
                elif frame:
                    self.assertEqual(
                        actual["reused"], 2113 - (65 if frame == 1 else 1024)
                    )
                table = frame_visibility(opts["out"])
                self.assertFalse(table.flags.writeable)
                self.assertIsInstance(table, np.memmap)
                self.assertEqual(len(frame_objects(opts["out"])), len(table))
                self.assertEqual(table[2048, 1], 0 if frame else 16)
                self.assertEqual(table[1024, 0], 0 if not frame else 16)
                self.assertEqual(table[2049, 0], 0 if frame >= 2 else 16)
                self.assertEqual(table[1025, 0], 0)
                if frame == 3:
                    del table
                    continue
                reference = self.root / ("check" + str(frame))
                Session().request(
                    dict(
                        self.q,
                        scene=self.scene,
                        out=reference,
                        outputs=["visibility", "hits"],
                    )
                )
                np.testing.assert_array_equal(table, frame_visibility(reference))
                del table

    @patch("os_render.screen._MAX_BLOCK", 257)
    def test_stream_and_labels(self):
        self.scene["objects"] = self.scene["objects"][:300]
        self.scene["objects"][1]["translate"] = [0, 0, 0]
        self.scene["objects"][8].update(box=[10, 8, 3])
        self.scene["objects"][8].pop("asset")
        camera = dict(eye=[15, -15, 30], target=[8, 8, 0], perspective=True, span=20)
        outputs = [
            "rgb",
            "depth",
            "object",
            "normal",
            "weights",
            "triangle",
            "visibility",
        ]
        with Session() as s:
            group = s.request(
                dict(
                    self.q,
                    scene=self.scene,
                    views=[camera, camera],
                    out=self.root,
                    object_table="shared",
                    outputs=outputs,
                )
            )
            self.assertEqual(group["frames"][1]["reused"], 300)
            ref = self.root / "ref"
            s.request(
                dict(
                    self.q,
                    camera=camera,
                    out=ref,
                    object_table="inline",
                    outputs=outputs + ["hits"],
                )
            )
        for i in (0, 1):
            path = self.root / str(i)
            np.testing.assert_array_equal(frame_visibility(path), frame_visibility(ref))
            with np.load(path / "data.npz") as a, np.load(ref / "data.npz") as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
        file = self.root / "1" / "visibility.npy"
        payload = file.read_bytes()
        file.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "checksum"):
            frame_visibility(file.parent)

    def test_hidden_coincident_and_empty(self):
        for i, row in enumerate(self.scene["objects"]):
            row.update(translate=[0, 0, 0], material=dict(alpha=0.25))
        with Session() as s:
            s.request(dict(self.q, scene=self.scene, out=self.root / "a"))
            a = frame_visibility(self.root / "a")
            self.assertEqual(a[0].tolist(), [16, 16])
            self.assertEqual(a[1:, 0].sum(), 0)
            self.assertTrue((a[:, 1] == 16).all())
            del a
            s.request(dict(self.q, out=self.root / "b", camera=dict(self.view, span=2)))
            self.assertFalse(frame_visibility(self.root / "b").any())
            s.request(dict(self.q, out=self.root / "c", clip=[1, 0, 0, -1]))
            self.assertFalse(frame_visibility(self.root / "c").any())
            s.request(dict(self.q, out=self.root / "d", outputs=["object"]))
            with self.assertRaisesRegex(ValueError, "no visibility"):
                frame_visibility(self.root / "d")
            m = json.loads((self.root / "a" / "frame.json").read_text())
            m["visibility_index"]["count"] += 1
            with self.assertRaisesRegex(ValueError, "invalid visibility"):
                frame_visibility(self.root / "a", m)

    def test_branch_projection_isolation(self):
        from os_render import store
        from os_render.jobs import Pool

        handle = store.publish(self.scene, self.root / "store")["scene"]
        with Session() as s:
            s.request(dict(op="prepare", scene=handle))
        with Pool(workers=1, cache_slots=1) as pool:
            for i, move in enumerate([None, 2048, 2049, 1024, None, 0, None]):
                path = self.root / str(i)
                q = dict(self.q, scene=handle, out=str(path))
                if move is not None:
                    q["patch"] = {f"part{move}": {"translate": [8, 2, 13]}}
                reply = pool.wait(pool.submit(q), 30)
                self.assertEqual(reply["status"], "done", reply)
                self.assertEqual(reply["cache_hit"], i > 0)
                if i:
                    self.assertGreater(reply["result"]["reused"], 0)
                other = self.root / f"ref{i}"
                Session().request(dict(q, out=other, outputs=["hits", "visibility"]))
                np.testing.assert_array_equal(
                    frame_visibility(path), frame_visibility(other)
                )

    @patch("os_render.screen._MAX_BLOCK", 1733)
    def test_multi_block_motion(self):
        rng = np.random.default_rng(9947)
        q = dict(
            self.q,
            size=[100, 85],
            camera=dict(
                eye=[-30, 17, 85],
                target=[31, 31, 0],
                up=[0, 1, 0],
                span=56,
                perspective=True,
            ),
        )
        with Session() as s:
            s.request(dict(op="load", scene=self.scene))
            for i in range(5):
                for _ in range(i):
                    patch = {}
                    for key in rng.choice(2113, 4, replace=False):
                        edit = dict(
                            translate=rng.uniform([-8, -10, -7], [70, 75, 12]).tolist()
                        )
                        self.scene["objects"][key].update(edit)
                        patch[f"part{key}"] = edit
                    s.request(dict(op="patch", patch=patch))
                a = self.root / f"a{i}"
                b = self.root / f"b{i}"
                s.request(dict(q, out=a))
                Session().request(
                    dict(q, out=b, scene=self.scene, outputs=["visibility", "hits"])
                )
                np.testing.assert_array_equal(frame_visibility(a), frame_visibility(b))

    def test_stream_when_projection_cache_overflows(self):
        objects = [
            dict(
                id=f"p{i}",
                asset="box",
                translate=[i % 32 * 2, i // 32 % 32 * 2, 2 * (i // 1024)],
            )
            for i in range(8192)
        ]
        objects.append(dict(id="front", asset="box", translate=[-40, 0, 18]))
        scene = dict(self.scene, objects=objects)
        opts = dict(self.q, memory_mb=256)
        with Session() as s:
            s.request(dict(opts, scene=scene, out=self.root / "base"))
            repeat = s.request(dict(opts, out=self.root / "identical"))
            self.assertEqual(repeat["reused"], len(objects))
            s.request(
                dict(
                    opts,
                    out=self.root / "growth",
                    patch={"front": dict(translate=[0, 0, 18])},
                )
            )
            self.assertEqual(
                frame_visibility(self.root / "growth")[-1].tolist(), [16, 16]
            )
            repeat = s.request(dict(opts, out=self.root / "again"))
            self.assertEqual(repeat["reused"], 0)
            np.testing.assert_array_equal(
                frame_visibility(self.root / "growth"),
                frame_visibility(self.root / "again"),
            )
