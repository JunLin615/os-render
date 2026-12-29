"""Native initialization, including Windows temp names and recovery after failure."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from os_render import _native, runtime


class Initialization(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(_native, "_loaded", None))
        self.enterContext(patch.object(_native, "_mode", None))
        self.enterContext(
            patch.object(_native, "sys", SimpleNamespace(platform="win32", modules={}))
        )
        tempfile.gettempdir()  # Configure Python scratch before simulating invalid paths.
        self.enterContext(patch.dict(os.environ, TMP="原 路径", TEMP="另一 路径"))
        os.environ.pop("OS_RENDER_JIT_DIR", None)

    def test_first_import_serialized_and_restored(self):
        value = object()

        def fake(name):
            self.assertEqual(name, "drjit")
            self.assertEqual(os.environ["TMP"], "alias")
            self.assertEqual(os.environ["TEMP"], "另一 路径")
            return value

        with (
            patch.object(
                _native, "_select", return_value=("alias", "short_name")
            ) as choose,
            patch.object(_native, "import_module", side_effect=fake) as imp,
            ThreadPoolExecutor(max_workers=8) as pool,
        ):
            self.assertTrue(
                all(
                    v is value
                    for v in pool.map(lambda _: _native.drjit_backend(), range(64))
                )
            )
        imp.assert_called_once_with("drjit")
        choose.assert_called_once_with()
        self.assertEqual(_native.temp_mode(), "short_name")
        self.assertEqual(os.environ["TMP"], "原 路径")

    def test_failed_import_restores_both_states(self):
        with (
            patch.object(_native, "_select", return_value=("alias", "short_name")),
            patch.object(_native, "import_module", side_effect=ImportError("missing")),
        ):
            for present in (True, False):
                if not present:
                    del os.environ["TMP"]
                with self.assertRaises(ImportError):
                    _native.drjit_backend()
                self.assertIsNone(_native.temp_mode())
                self.assertEqual(os.environ.get("TMP"), "原 路径" if present else None)

    def test_explicit_override_validation(self):
        for bad in ("relative", ".."):
            with (
                patch.dict(os.environ, OS_RENDER_JIT_DIR=bad),
                patch.object(_native, "import_module") as imp,
            ):
                with self.assertRaises(_native.NativeTempError) as caught:
                    _native.drjit_backend()
                imp.assert_not_called()
                diag = runtime.diagnostic(caught.exception)
                self.assertEqual(diag["code"], "NATIVE_TEMP_PATH")
                self.assertIn("OS_RENDER_JIT_DIR", diag["action"])

    def test_no_short_path_uses_alternate_or_refuses(self):
        with (
            patch.object(_native, "_windows_temp", return_value="C:/临时"),
            patch.object(
                _native,
                "_usable",
                side_effect=lambda x: "scratch" if x == "good" else None,
            ),
        ):
            with patch.dict(os.environ, TEMP="good", TMPDIR=""):
                self.assertEqual(_native._select(), ("scratch", "TEMP"))
            with patch.dict(os.environ, TEMP="", TMPDIR="good"):
                self.assertEqual(_native._select(), ("scratch", "TMPDIR"))
            with patch.dict(os.environ, TEMP="", TMPDIR=""):
                with self.assertRaises(_native.NativeTempError):
                    _native._select()
            with patch.dict(os.environ, OS_RENDER_JIT_DIR="good"):
                self.assertEqual(_native._select(), ("scratch", "explicit"))

    def test_wrong_directory_not_a_short_alias(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "临时"
            source.mkdir()
            with patch.object(_native, "_short_name", return_value=str(Path(d))):
                self.assertIsNone(_native._usable(source))
            self.assertFalse(_native._compatible("a" * 260))

    def test_preloaded_module_avoids_environment_changes(self):
        old = object()
        with (
            patch.object(_native.sys, "modules", {"drjit": old}),
            patch.object(_native, "_select") as choose,
            patch.object(_native, "import_module", return_value=old),
        ):
            self.assertIs(_native.drjit_backend(), old)
            self.assertEqual(_native.temp_mode(), "preloaded")
            choose.assert_not_called()


@unittest.skipUnless(
    sys.platform == "win32" and find_spec("mitsuba"), "requires Windows Studio"
)
class NativeChild(unittest.TestCase):
    def test_non_ascii_scratch(self):
        # Import the package under test, even from an unpacked offline installation.
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "临时 目录"
            folder.mkdir()
            env = dict(os.environ, TMP=str(folder), TEMP=str(folder))
            env.pop("OS_RENDER_JIT_DIR", None)
            cmd = [
                sys.executable,
                "-B",
                "-c",
                """
import os,sys,json
sys.path.insert(0,sys.argv[1])
from os_render import Session
before=os.environ.get('TMP')
report=Session().request(dict(op='doctor',device=sys.argv[2]))
assert os.environ.get('TMP') == before
print(json.dumps(report))
""",
                str(Path(_native.__file__).resolve().parents[1]),
                "cuda" if os.environ.get("OS_RENDER_GPU_TEST") == "1" else "cpu",
            ]
            child = subprocess.run(
                cmd, env=env, cwd=d, capture_output=True, timeout=120
            )
            self.assertEqual(child.returncode, 0, child.stderr[-600:])
            report = json.loads(child.stdout)
            self.assertTrue(report["checks"]["core"]["verified"])
            if report["status"] != "ready":
                self.assertEqual(
                    report["checks"]["studio_cpu"]["code"], "NATIVE_TEMP_PATH", report
                )
                self.assertIsNone(_native._usable(folder))
            else:
                self.assertIn(report["native_temp"], ["short_name", "TEMP", "TMPDIR"])
                self.assertTrue(report["checks"]["studio_cpu"]["verified"])
                if cmd[-1] == "cuda":
                    self.assertTrue(report["checks"]["studio_cuda"]["verified"])
                    self.assertTrue(report["checks"]["cuda"]["verified"])
