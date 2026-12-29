"""Exact replay of shared timeline snapshots and interrupted publication."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from os_render import Session, frame_objects, store
from os_render.durable import Queue, _Broker
from os_render.scene import load


def array(count):
    return dict(
        assets={"cube": dict(box=[0.8, 0.8, 1])},
        objects=[
            dict(id=f"rack-{i}", asset="cube", translate=[i % 16, i // 16, 0])
            for i in range(count)
        ],
    )


class Timeline(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.h = store.publish(array(512), self.root / "source")["scene"]
        self.q = dict(
            scene=self.h,
            outputs=["depth", "object"],
            snapshot_storage="delta",
            camera=dict(
                eye=[7.5, 15.5, 80], target=[7.5, 15.5, 0], up=[0, 1, 0], span=32
            ),
            size=[128, 256],
            timeline=[
                {},
                dict(patch={"rack-22": dict(translate=[6, 1, 2])}),
                dict(patch={"rack-22": dict(matrix=np.diag([1, 1, 2, 1]).tolist())}),
                dict(patch={"rack-22": dict(translate=[6, 1, 3])}),
                {},
            ],
        )

    def test_handles_and_relocation(self):
        a = self.root / "direct"
        b = self.root / "batch"
        s = Session()
        s.request(dict(op="prepare", scene=self.h))
        replies = s.request(dict(self.q, out=a, object_table="auto"))["frames"]
        shutil.copytree(a, b)
        ref = self.root / "full"
        Session().request(dict(self.q, snapshot_storage="full", out=ref))
        self.assertLess((b / "timeline.bin").stat().st_size, 1000)
        for i in (3, 0, 2, 4, 1):
            d = b / str(i)
            source = d / "scene.json"
            self.assertLess(source.stat().st_size, 180)
            self.assertEqual(load(source), load(ref / str(i) / "scene.json"))
            self.assertEqual(replies[i]["size"], self.q["size"])
            self.assertEqual(frame_objects(d)[22]["id"], "rack-22")
            with Session() as clean:
                pick = clean.request(
                    dict(op="pick", scene=source, out=d, pixel=[50, 242])
                )
                self.assertEqual(pick["status"], "ok")
                self.assertEqual(pick["id"], "rack-22")
                self.assertAlmostEqual(pick["mesh_point_mm"][2], [0.5, 2.5, 3, 4, 4][i])
                self.assertEqual(clean._base_id, self.h["scene_id"])
                if i == 0:
                    self.assertEqual(clean._prepared, "mmap")
        self.assertTrue(
            store.verify(
                store.publish(b / "3" / "scene.json", self.root / "again")["scene"]
            )["verified"]
        )
        with self.assertRaisesRegex(ValueError, "stale geometry"):
            s.request(
                dict(
                    op="pick",
                    scene=b / "0" / "scene.json",
                    out=b / "3",
                    pixel=[50, 242],
                )
            )
        (b / "2" / "scene.json").write_bytes((b / "1" / "scene.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "frame number"):
            load(b / "2" / "scene.json")
        (b / "timeline.bin").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load(b / "0" / "scene.json")

    def test_inline_and_geometry_edit(self):
        changes = [
            dict(patch={"a": dict(box=[1, 1, 1])}),
            dict(patch={"a": dict(asset="cube", translate=[3, 0, 0])}),
            dict(patch={"a": dict(sphere=1)}),
        ]
        scene = dict(assets=array(1)["assets"], objects=[dict(id="a", asset="cube")])
        request = dict(
            self.q,
            scene=scene,
            patch={"a": dict(translate=[0, 1, 1])},
            timeline=changes,
        )
        for storage in ("full", "delta"):
            Session().request(
                dict(request, out=self.root / storage, snapshot_storage=storage)
            )
        for i in range(3):
            self.assertEqual(
                load(self.root / "full" / str(i) / "scene.json"),
                load(self.root / "delta" / str(i) / "scene.json"),
            )

    def test_invariants(self):
        scene = array(256)
        scene["objects"].extend(
            [dict(id="h", hidden=True), dict(id="g", group=True, hidden=True)]
        )
        h = store.publish(scene, self.root / "source")["scene"]
        info = store.verify(h)
        self.assertEqual(
            (
                info["nodes"],
                info["renderable_objects"],
                info["hidden_objects"],
                info["group_nodes"],
            ),
            (258, 256, 1, 1),
        )
        for n in (255, 256):
            out = self.root / str(n)
            response = Session().request(
                dict(
                    scene=array(n),
                    out=out,
                    object_table="auto",
                    outputs=["object"],
                    size=[20, 20],
                )
            )
            self.assertEqual(
                response["object_table"], "indexed" if n == 256 else "inline"
            )
        for change in (
            dict(snapshot_storage="bad"),
            dict(timeline=[dict(snapshot_storage="full")]),
            dict(timeline=[dict(scene=scene)]),
        ):
            with self.assertRaises(ValueError):
                Session().request({**self.q, "out": self.root / "bad", **change})
        with self.assertRaisesRegex(ValueError, "requires a timeline"):
            Queue(self.root / "spool").submit(
                dict(scene=h, outputs=["rgb"], snapshot_storage="delta")
            )

    def test_seal_damage_and_recovery(self):
        queue = Queue(self.root / "spool")
        job = queue.submit(self.q)["job"]
        original = _Broker.complete

        def damage(broker, row, result):
            p = queue.root / "staging" / row["token"] / "2" / "data.npz"
            p.write_bytes(b"post-receipt damage")
            return original(broker, row, result)

        with patch.object(_Broker, "complete", damage):
            queue.run(workers=1, drain=True)
        failed = queue.status(job)
        self.assertEqual(failed["status"], "failed", failed)
        self.assertIn("integrity", str(failed).lower())
        self.assertFalse((queue.root / "results" / job).exists())
        queue.retry(job)
        queue.run(workers=1, drain=True)
        reply = queue.wait(job, timeout=2)
        self.assertEqual(reply["status"], "done", reply)
        self.assertNotIn("_frame_proofs", reply["result"])
        frames = reply["result"]["frames"]
        self.assertEqual(
            [r["frame_checkpoint"] for r in frames],
            ["restored", "restored", "rebuilt", "restored", "restored"],
        )
        self.assertTrue(all(r["object_table"] == "indexed" for r in frames))
        self.assertEqual(
            load(Path(reply["out"]) / "3" / "scene.json")["objects"][22]["translate"],
            [6, 1, 3],
        )
        self.assertNotIn("_frame_proofs", json.dumps(reply))

    def test_context_budget(self):
        spool = Queue(self.root / "队列")
        request = dict(self.q, context_bytes=512)
        task = spool.submit(request)
        spool.run(workers=1, drain=True)
        out = spool.wait(task["job"], timeout=3)
        self.assertEqual(out["status"], "done", out)
        compact = out["result"]
        self.assertTrue(compact["truncated"])
        self.assertLessEqual(len(json.dumps(compact)), 512)
        self.assertEqual(compact["count"], 5)
        self.assertEqual(compact["checkpoints"], {"rendered": 5})
        full = json.loads(Path(compact["manifest"]).read_bytes())
        self.assertEqual(len(full["frames"]), 5)
        self.assertNotIn("staging", json.dumps(full))
        path = self.root / "output"
        single = dict(
            scene=self.h, out=path, size=[32, 32], context_bytes=200, outputs=["object"]
        )
        result = Session().request(single)
        self.assertLessEqual(len(json.dumps(result)), 200)
        self.assertEqual(
            json.loads((path / "render.json").read_text())["size"], [32, 32]
        )
        with self.assertRaises(ValueError):
            Session().request(dict(single, size=[0, 0]))
        self.assertTrue((path / ".incomplete-render").exists())
        Session().request(dict(single, context_bytes=5000))
        self.assertFalse((path / ".incomplete-render").exists())
        with self.assertRaisesRegex(ValueError, "context budget"):
            spool.submit(dict(self.q, context_bytes=True))

    def test_shared_labels(self):
        request = dict(self.q, object_table="shared")
        common = {
            k: v
            for k, v in request.items()
            if k not in ("timeline", "snapshot_storage")
        }
        with self.assertRaisesRegex(ValueError, "shared object_table"):
            Session().request(dict(common, out=self.root / "single"))
        with self.assertRaisesRegex(ValueError, "fixed labels"):
            Queue(self.root / "spool").submit(
                dict(request, timeline=[dict(patch={"rack-1": dict(hidden=True)})])
            )
        for index, q in enumerate(
            (
                request,
                dict(common, views=[self.q["camera"], dict(view="side")]),
                dict(common, op="dataset", count=2, seed=7),
            )
        ):
            out = self.root / str(index)
            Session().request(dict(q, out=out))
            self.assertTrue((out / "objects.bin").is_file())
            self.assertFalse((out / "0" / "objects.bin").exists())
            self.assertEqual(frame_objects(out / "0")[22]["id"], "rack-22")
            self.assertEqual(
                frame_objects(out / "1").digest, frame_objects(out / "0").digest
            )
            if index == 0:
                result = Session().request(
                    dict(op="compare", before=str(out / "0"), after=str(out / "1"))
                )
                self.assertGreater(result["pixels"], 0)
            (out / "objects.index").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                frame_objects(out / "0")

    def test_damaged_shared_root(self):
        queue = Queue(self.root / "shared")
        request = dict(self.q, object_table="shared", context_bytes=768)
        job = queue.submit(request)["job"]
        original = _Broker.complete

        def damage(broker, row, result):
            dst = queue.root / "staging" / row["token"] / "objects.bin"
            dst.write_bytes(b"stale")
            return original(broker, row, result)

        with patch.object(_Broker, "complete", damage):
            queue.run(workers=1, drain=True)
        self.assertEqual(queue.status(job)["status"], "failed")
        queue.retry(job)
        queue.run(workers=1, drain=True)
        reply = queue.wait(job, timeout=2)
        self.assertEqual(reply["result"]["checkpoints"], {"restored": 5})
        self.assertEqual(frame_objects(Path(reply["out"]) / "4")[22]["id"], "rack-22")
