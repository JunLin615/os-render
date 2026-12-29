"""Exercise disk budgeting against real packs, private edits and busy writers."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from os_render import Session, store
from os_render._publication import lock


class CacheLifecycle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "store"
        self.cache = self.root / "prepared"
        self.handle = store.publish(
            {
                "assets": {"part": {"box": [1, 1, 1]}},
                "objects": [
                    dict(id=str(i), asset="part", translate=[i * 2, 0, 0])
                    for i in range(4096)
                ],
            },
            self.root,
        )["scene"]

    def prepare(self, tag=None):
        def run():
            with Session() as session:
                return session.request(dict(op="prepare", scene=self.handle))

        if tag is None:
            return run()
        with patch("os_render.prepared.codec_id", return_value=tag * 64):
            return run()

    def test_incompatible_only(self):
        empty = store.prune(self.root)
        self.assertEqual(empty["recognized_bytes"], 0)
        before = self.prepare("a")
        current = self.prepare()
        self.assertEqual(before["geometry_id"], current["geometry_id"])
        self.assertNotEqual(before["cache_key"], current["cache_key"])
        self.assertGreater(before["record_bytes"], 0)
        size = before["bytes"] + before["record_bytes"]
        self.assertEqual(store.prune(self.root)["protected_bytes"], 2 * size)
        q = dict(op="store_prune", store=self.root, min_age_seconds=0, budget_mb=3)
        dry = Session().request(q)
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["selected_bytes"], size)
        self.assertEqual(dry["removed_bytes"], 0)
        self.assertEqual(dry["projected_bytes"], size)
        self.assertEqual(
            Session().request(dict(q, keep=[before["cache_key"]]))["selected_bytes"], 0
        )
        path = self.cache / (before["cache_key"] + ".pack")
        with lock(path.with_suffix(".lock")):
            self.assertEqual(
                Session().request(dict(q, dry_run=False))["busy_or_changed"], 1
            )
            self.assertTrue(path.exists())
        result = Session().request(dict(q, dry_run=False))
        self.assertTrue(result["within_budget"])
        self.assertEqual(result["removed_bytes"], size)
        self.assertFalse(path.exists())
        self.assertFalse(path.with_suffix(".rows").exists())
        self.assertFalse(self.prepare()["created"])
        self.assertTrue(store.verify(self.handle)["verified"])
        self.assertEqual(Session().request(dict(q, dry_run=False))["removed_bytes"], 0)

    def test_oldest_first_and_unknown(self):
        a, b = self.prepare("a"), self.prepare("b")
        old = self.cache / (a["cache_key"] + ".pack")
        new = self.cache / (b["cache_key"] + ".pack")
        for path in (old, old.with_suffix(".rows")):
            os.utime(path, (1_000_000_000, 1_000_000_000))
        foreign = self.cache / ("f" * 64 + ".pack")
        foreign.write_bytes(b"test")
        foreign.with_suffix(".lock").touch()
        note = self.cache / ".partial-orphan"
        note.write_bytes(b"own")
        result = store.prune(self.root, min_age_seconds=0, budget_mb=3, dry_run=False)
        self.assertEqual(result["ignored_packs"], 1)
        self.assertEqual(result["selected_packs"], 1)
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.assertEqual(note.read_bytes(), b"own")
        self.assertTrue(foreign.exists())
        os.link(new, self.base / "alias")
        self.assertEqual(
            store.prune(self.root, min_age_seconds=0, dry_run=False)["removed_bytes"], 0
        )
        self.assertTrue(new.exists())

    def test_validates(self):
        for kwargs in (
            {"keep": ["**"]},
            {"dry_run": 0},
            {"min_age_seconds": -1},
            {"budget_mb": False},
        ):
            with self.assertRaises(ValueError):
                store.prune(self.root, **kwargs)
        with self.assertRaises(ValueError):
            Session().request(
                dict(op="store_prune", store=self.root, dry_run=False, skip=True)
            )
        with self.assertRaises(ValueError):
            store.prune(self.base, dry_run=False)
        self.assertTrue(store.verify(self.handle)["verified"])
