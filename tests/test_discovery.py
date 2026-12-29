"""Exercise machine examples as supplied by capabilities, without source fixtures."""

import json
import os
import tempfile
import unittest
from contextlib import chdir
from importlib.util import find_spec
from pathlib import Path

from os_render import Session, capabilities
from os_render.durable import Queue, execute


class Discovery(unittest.TestCase):
    def test_topics(self):
        table = capabilities()
        self.assertLess(len(json.dumps(table)), 4096)
        with self.assertRaisesRegex(ValueError, "use capabilities"):
            capabilities("unknown")
        for topic in table["topics"]:
            if topic == "studio" and not find_spec("mitsuba"):
                continue
            if topic == "gpu" and os.getenv("OS_RENDER_GPU_TEST") != "1":
                continue
            with (
                self.subTest(topic=topic),
                tempfile.TemporaryDirectory() as folder,
                chdir(folder),
                Session() as s,
            ):
                recipe = s.request(dict(op="capabilities", topic=topic))
                api = s.request
                if recipe["entry"][0] == "queue":
                    queue = Queue(Path("queue"))
                    api = lambda q: execute(queue, q)
                replies = [api(q) for q in recipe["requests"]]
                for result in replies:
                    self.assertNotIn(
                        result.get("status"),
                        ["error", "failed", "timeout", "cancelled"],
                    )
                    json.dumps(result, allow_nan=False)
                if topic == "scene":
                    self.assertEqual(replies[2]["status"], "ok")
                    self.assertEqual(replies[2]["id"], "post")
                if topic == "store":
                    for q in recipe["follow_up"]:
                        api(dict(q, scene=replies[0]["scene"]))
                if topic == "compare":
                    self.assertGreater(replies[-1]["pixels"], 0)
                if topic == "timeline":
                    self.assertEqual(replies[2]["id"], "post")
                    self.assertGreater(replies[-1]["pixels"], 0)
                if topic == "queue":
                    self.assertTrue(replies[1]["duplicate"])
                if topic == "gpu":
                    self.assertEqual(replies[-1]["backend"], "cuda-primary")
                if topic == "observe":
                    self.assertGreater(replies[1]["visible"], 0)
                    self.assertEqual(replies[2]["backend"], "cpu-float64")
                if topic == "dataset":
                    self.assertTrue(Path(replies[0]["manifest"]).exists())
