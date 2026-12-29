"""Lifecycle and optional hard address/commit caps for our own spawned workers."""

import multiprocessing as mp
import os
import sys
import threading


def init_child(limit_mb):
    parent = mp.parent_process()
    if parent is not None:
        # Covers the interval between spawn and attachment to the Windows job.
        # On Linux, also arrange a kernel wakeup even inside a long native call.
        if sys.platform.startswith("linux"):
            import ctypes
            import signal

            libc = ctypes.CDLL(None)
            libc.prctl(1, int(signal.SIGKILL), 0, 0, 0)  # PR_SET_PDEATHSIG

        def guard():
            parent.join()
            os._exit(77)

        threading.Thread(target=guard, name="os-render-parent", daemon=True).start()
    if limit_mb is not None and os.name == "posix":
        import resource

        old_soft, old_hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = limit_mb * 1_000_000
        if old_hard != resource.RLIM_INFINITY:
            cap = min(cap, old_hard)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


class WorkerGuard:
    """Parent-owned handle. Never assign a user or unrelated process to this job."""

    def __init__(self, proc, limit_mb):
        self.handle = None
        self.policy = "parent-watch"
        if os.name != "nt":
            if limit_mb is not None:
                if os.name != "posix":
                    raise RuntimeError("worker cap unsupported")
                self.policy = "rlimit-as"
            return
        import ctypes as c
        from ctypes import wintypes as wt

        class Basic(c.Structure):
            _fields_ = [
                ("user", c.c_int64),
                ("job", c.c_int64),
                ("flags", wt.DWORD),
                ("min", c.c_size_t),
                ("max", c.c_size_t),
                ("active", wt.DWORD),
                ("affinity", c.c_size_t),
                ("priority", wt.DWORD),
                ("scheduling", wt.DWORD),
            ]

        class Extended(c.Structure):
            _fields_ = [
                ("basic", Basic),
                ("io", c.c_uint64 * 6),
                ("process_memory", c.c_size_t),
                ("job_memory", c.c_size_t),
                ("peak_process", c.c_size_t),
                ("peak_job", c.c_size_t),
            ]

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [c.c_void_p, wt.LPCWSTR]
        kernel.CreateJobObjectW.restype = wt.HANDLE
        kernel.SetInformationJobObject.argtypes = [
            wt.HANDLE,
            c.c_int,
            c.c_void_p,
            wt.DWORD,
        ]
        kernel.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
        kernel.CloseHandle.argtypes = [wt.HANDLE]
        self.kernel = kernel
        self.handle = kernel.CreateJobObjectW(None, None)
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if limit_mb is not None:
            limits.basic.flags |= 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
            limits.process_memory = limit_mb * 1_000_000
        if not (
            self.handle
            and kernel.SetInformationJobObject(
                self.handle, 9, c.byref(limits), c.sizeof(limits)
            )
            and kernel.AssignProcessToJobObject(self.handle, proc.sentinel)
        ):
            error = c.get_last_error()
            self.close()
            if limit_mb is not None:
                raise c.WinError(error)
            return
        self.policy = "windows-job" if limit_mb is None else "windows-job-commit"

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None
