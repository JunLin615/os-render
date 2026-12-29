"""Local per-device admission for independent CUDA frames, across installations.

Keep the gate independent of task roots, command type and the process's temp
directory. A kernel handle is released even if the owning worker exits abruptly.
The queue still owns deduplication, residency, priorities and recovery.
"""

import ctypes
import os
import threading
import time
from contextlib import ExitStack, contextmanager
from functools import lru_cache, wraps
from hashlib import sha256

_local = threading.local()


@lru_cache(maxsize=16)
def _key(pid, mask, order):
    # Resolve the first *visible* CUDA device, exactly as in the render worker.
    # UUIDs, ordinals and an inherited mask can all denote the same card.
    try:
        if os.name == "nt":
            driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
        else:
            driver = ctypes.CDLL("libcuda.so.1")
        device = ctypes.c_int()
        uuid = (ctypes.c_ubyte * 16)()
        if not driver.cuInit(0) and not driver.cuDeviceGet(ctypes.byref(device), 0):
            resolve = (
                getattr(driver, "cuDeviceGetUuid_v2", None) or driver.cuDeviceGetUuid
            )
            if not resolve(ctypes.byref(uuid), device) and any(uuid):
                return sha256(bytes(uuid)).hexdigest()[:32]
    except (OSError, AttributeError):
        pass
    # Lack of a driver must not break automatic CPU fallback or split an
    # unidentified card into competing queues based on their local paths.
    return "default"


def device_key():
    return _key(
        os.getpid(), os.getenv("CUDA_VISIBLE_DEVICES"), os.getenv("CUDA_DEVICE_ORDER")
    )


@lru_cache(maxsize=1)
def _kernel():
    from ctypes import wintypes as w

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateMutexW.argtypes = (ctypes.c_void_p, w.BOOL, w.LPCWSTR)
    api.CreateMutexW.restype = w.HANDLE
    api.WaitForSingleObject.argtypes = (w.HANDLE, w.DWORD)
    api.WaitForSingleObject.restype = w.DWORD
    api.ReleaseMutex.argtypes = (w.HANDLE,)
    api.CloseHandle.argtypes = (w.HANDLE,)
    return api


@contextmanager
def _windows(name, check):
    api = _kernel()
    handle = api.CreateMutexW(None, False, "Local\\OSRender.CUDA.1." + name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        state = api.WaitForSingleObject(handle, 0)
        contended = state == 258
        while state == 258:
            check()
            state = api.WaitForSingleObject(handle, 25)
        if state not in (0, 128):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield contended, state == 128
        finally:
            api.ReleaseMutex(handle)
    finally:
        api.CloseHandle(handle)


@contextmanager
def _unix(name, check):
    import fcntl
    import stat

    # A per-user stable inode. Never unlink it while another process may wait.
    uid = os.getuid()
    path = f"/tmp/os-render-cuda-1-{uid}-{name}.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        meta = os.fstat(fd)
        if not stat.S_ISREG(meta.st_mode) or meta.st_uid != uid:
            raise OSError("incompatible GPU admission file")
        contended = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                contended = True
                check()
                time.sleep(0.01)
        yield contended, False
    finally:
        os.close(fd)


@contextmanager
def _hold(key, check):
    start = time.perf_counter()
    check()
    lock = _windows if os.name == "nt" else _unix
    with lock(key, check) as (contended, abandoned):
        check()
        yield dict(
            scope="device" if key != "default" else "fallback",
            contended=contended,
            abandoned=abandoned,
            wait_ms=round(1000 * (time.perf_counter() - start), 4),
        )


def scoped(run):
    """Hold only if GPU work actually starts. Scan reduction shares its frame's gate."""

    @wraps(run)
    def call(*args, **kwargs):
        if getattr(_local, "active", None) is not None:
            return run(*args, **kwargs)
        with ExitStack() as stack:
            _local.active = stack
            _local.admission = None
            try:
                return run(*args, **kwargs)
            finally:
                del _local.admission, _local.active

    return call


def acquire(check):
    if _local.admission is None:
        _local.admission = _local.active.enter_context(_hold(device_key(), check))
    return _local.admission
