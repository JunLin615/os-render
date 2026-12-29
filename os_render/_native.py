"""Lazy native runtime loading. Keep GPU imports out of the pool parent."""

import os
import sys
from importlib import import_module
from pathlib import Path
from threading import RLock

_lock = RLock()
_loaded = None
_mode = None


class NativeTempError(RuntimeError):
    """No compatible Windows temp path for the optional native runtime."""


def _windows_temp():
    # The native runtime uses GetTempPath on Windows, which may choose TMP
    # even when Python's tempfile module would prefer TMPDIR.
    import ctypes

    get_path = ctypes.WinDLL("kernel32").GetTempPathW
    get_path.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p]
    get_path.restype = ctypes.c_uint32
    buf = ctypes.create_unicode_buffer(32768)
    n = get_path(len(buf), buf)
    return buf.value if 0 < n < len(buf) else None


def _short_name(path):
    import ctypes

    get_short = ctypes.WinDLL("kernel32").GetShortPathNameW
    get_short.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    get_short.restype = ctypes.c_uint32
    buf = ctypes.create_unicode_buffer(32768)
    n = get_short(str(path), buf, len(buf))
    return buf.value if 0 < n < len(buf) else None


def _compatible(path):
    # Keep room for the native drjit subdirectory and cache filenames on
    # Windows builds using MAX_PATH buffers. No need to encode the path.
    return path and path.isascii() and len(path) + len(r"\drjit\optix7cache.db") < 260


def _usable(value):
    if not value:
        return None
    try:
        path = Path(value)
        if not path.is_absolute() or not path.is_dir() or not os.access(path, os.W_OK):
            return None
        if _compatible(str(path)):
            return str(path)
        short = _short_name(path)
        if _compatible(short) and path.samefile(short):
            return short
    except (ValueError, OSError):
        pass
    return None


def _select():
    override = os.environ.get("OS_RENDER_JIT_DIR")
    if override:
        selected = _usable(override)
        if selected:
            return selected, "explicit"
    else:
        default = _windows_temp()
        selected = _usable(default)
        if selected:
            if str(Path(default)) == selected:
                return None, "default"
            return selected, "short_name"
        # 8.3 aliases may be disabled on the system volume. Honor alternate
        # user-provided temporary locations without guessing a project root.
        for key in ("TEMP", "TMPDIR"):
            selected = _usable(os.environ.get(key))
            if selected:
                return selected, key
    raise NativeTempError(
        "Windows native backend needs a usable temporary path. Set OS_RENDER_JIT_DIR "
        "to an existing writable absolute ASCII directory in the worker environment."
    )


def drjit_backend():
    """Return Dr.Jit without leaving a changed temporary directory in the host."""
    global _loaded, _mode
    with _lock:
        if _loaded is not None:
            return _loaded
        if sys.platform == "win32" and "drjit" not in sys.modules:
            selected, mode = _select()
        else:
            selected, mode = None, "preloaded" if "drjit" in sys.modules else "default"
        if selected is None:
            module = import_module("drjit")
        else:
            # Dr.Jit 1.6 can terminate the interpreter on initial import with
            # a non-ASCII Win32 temporary path. The alias refers to the same
            # directory. Only the library initialization needs this setting.
            before = os.environ.get("TMP")
            os.environ["TMP"] = selected
            try:
                module = import_module("drjit")
            finally:
                if os.environ.get("TMP") == selected:
                    if before is None:
                        os.environ.pop("TMP", None)
                    else:
                        os.environ["TMP"] = before
        _loaded = module
        _mode = mode
        return module


def temp_mode():
    """Diagnostic only. Avoid returning user-specific filesystem paths."""
    return _mode
