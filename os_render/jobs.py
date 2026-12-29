"""Local, trusted JSON jobs. Spawned workers have independent renderer state."""

import json
import math
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import store
from .limits import WorkerGuard, init_child
from .runtime import gpu_bindings

_ACTIVE = ("queued", "running")


def _error(exc):
    from .runtime import diagnostic

    fields = diagnostic(exc)
    fields.pop("status")
    return fields


def _poses(q):
    # A shared handle is never updated in place. Admit only transform patches
    # with fixed topology and a single source for the whole request.
    frames = q.get("timeline", ())
    if not isinstance(frames, (list, tuple)):
        return False
    for step in (q, *frames):
        if not isinstance(step, dict) or (step is not q and "scene" in step):
            return False
        edits = step.get("patch", {})
        if not isinstance(edits, dict) or not all(
            isinstance(v, dict) and not (v.keys() - {"translate", "matrix"})
            for v in edits.values()
        ):
            return False
    return True


def _branch(base, q):
    """Apply one anonymous request in a disposable scene revision.

    The worker owns the CUDA context exclusively. Return its current allocation
    to the immutable parent with dirty positions for the next reader, even if
    several CPU-only poses were rendered between GPU frames.
    """
    from . import Session
    from .screen import COUNTS, invalidate

    base._load(q["scene"])
    meshes = base._compile()
    touched = {
        name: {}
        for step in (q, *q.get("timeline", ()))
        for name in step.get("patch", {})
    }
    affected = meshes.motion(base.scene, touched) if touched else ()
    child = Session()
    child.scene = base.scene
    child.store_root = base.store_root
    child.scene_id = child._base_id = base.scene_id
    child._loaded, child._meshes, child._prepared = base.scene, meshes, base._prepared
    child.revision = base.revision
    child.cache = base.cache.copy()
    if affected is not None:
        if q.get("op", "render") in ("render", "dataset"):
            child._signature = base._identity(meshes)
        child._branch_base = base
        child._spatial = base._spatial
        child.gpu, base.gpu = base.gpu, {}
        if COUNTS in base.fragments and q.get("outputs") == ["visibility"]:
            child.fragments, base.fragments = base.fragments, {}
        if hasattr(base, "_last_gpu"):
            child._last_gpu, child._devices = base._last_gpu, base._devices
    result = child.request(q)
    if affected is not None:
        if hasattr(child, "_last_gpu"):
            base._last_gpu, base._devices = child._last_gpu, child._devices
        projection = child.fragments.get(COUNTS)
        if projection is not None and projection.indices is meshes.packed().indices:
            if affected:
                invalidate(child.fragments, affected)
            base.fragments = child.fragments
        if child.gpu and child.gpu.get("indices") is meshes.packed().indices:
            cache = child.gpu
            cache["owner"] = meshes
            pending = set(cache.get("moved", ()))
            pending.update(affected)
            cache["moved"] = tuple(sorted(pending))
            base.gpu = cache
    return result


def _cache_key(request, name, slots):
    if (
        slots
        and name is None
        and store.is_handle(request.get("scene"))
        and _poses(request)
        and request.get("op", "render")
        in {
            "render",
            "observe",
            "scan",
            "query",
            "dataset",
            "validate",
            "estimate",
            "best",
        }
    ):
        return store.identity(request["scene"])
    return None


def _worker(pipe, limit_mb, cache_slots, gpu_token):
    init_child(limit_mb)
    binding_error = gpu_token is not None and (
        "mitsuba" in sys.modules or "drjit" in sys.modules
    )
    if gpu_token is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_token
    from . import Session

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sessions = {}
    hot = OrderedDict()
    try:
        while True:
            item = pipe.recv()
            if item is None:
                return
            name, request = item
            key = None
            hit = False
            try:
                if binding_error:
                    raise RuntimeError(
                        "import GPU libraries only inside the main guard when using gpu_indices"
                    )
                if request.get("op") == "release":
                    sessions.pop(name, None)
                    result = {"released": name}
                else:
                    if name is None:
                        key = _cache_key(request, name, cache_slots)
                        if key is not None:
                            hit = key in hot
                            s = hot.pop(key, None)
                            if s is None:
                                while len(hot) >= cache_slots:
                                    hot.popitem(last=False)
                                s = Session()
                        else:
                            s = Session()
                    else:
                        if name not in sessions:
                            sessions[name] = Session()
                        s = sessions[name]
                    if key is not None and (
                        "patch" in request or "timeline" in request
                    ):
                        result = _branch(s, request)
                    else:
                        result = s.request(request)
                    if key is not None:
                        hot[key] = s
                reply = dict(status="done", result=result)
                json.dumps(reply, allow_nan=False)
            except Exception as exc:
                state = (
                    "cancelled"
                    if isinstance(exc, InterruptedError)
                    else "timeout"
                    if isinstance(exc, TimeoutError)
                    else "failed"
                )
                reply = dict(status=state, **_error(exc))
            if key is not None:
                # Return the actual post-request LRU, including failure/eviction.
                # The parent uses it for placement only, never as scene data.
                reply.update(_resident=tuple(hot), cache_hit=hit)
            pipe.send(reply)
            item = request = reply = result = s = None
    except EOFError:
        return
    finally:
        pipe.close()


def _exchange(pipe, name, request):
    pipe.send((name, request))
    return pipe.recv()


def _positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("expected positive finite budget")
    return value


def _paths(q):
    op = q.get("op", "render")
    paths = []
    for key in (
        "out",
        "report_dir",
        "before",
        "after",
        "scene",
        "store",
        "checkpoint_dir",
        "segments_mm",
        "colors",
        "intensity",
        "wavelength_nm",
        "depth_frame",
    ):
        value = q.get(key)
        if isinstance(value, str):
            write = (
                key in ("checkpoint_dir", "report_dir")
                or (key == "after" and "out" not in q)
                or (
                    key == "out"
                    and op != "pick"
                    and not (op == "paths" and "pixel" in q)
                )
            )
            paths.append((Path(value).resolve(), write))
    for step in q.get("timeline", []):
        paths.extend(_paths(step))
    scene = q.get("scene")
    if store.is_handle(scene):
        paths.append((store.identity(scene)[0], False))
    if isinstance(scene, dict):
        for mesh in [*scene.get("objects", []), *scene.get("assets", {}).values()]:
            for file in mesh.get("mesh_npy", {}).values():
                paths.append((Path(file).resolve(), False))
            if "texture" in mesh.get("material", {}):
                paths.append((Path(mesh["material"]["texture"]).resolve(), False))
    return paths


def _conflicts(a, b):
    return any(
        (aw or bw) and (x.is_relative_to(y) or y.is_relative_to(x))
        for x, aw in a
        for y, bw in b
    )


def worker_bindings(
    *, workers=2, memory_mb=2048, worker_limit_mb=None, cache_slots=1, gpu_indices=None
):
    """Validate scheduling options before any durable admission or process start."""
    if not all(type(n) is int and n > 0 for n in (workers, memory_mb)):
        raise ValueError("limits must be positive integers")
    if worker_limit_mb is not None and (
        type(worker_limit_mb) != int or not 0 < worker_limit_mb <= 1_000_000
    ):
        raise ValueError("invalid worker_limit_mb")
    if type(cache_slots) != int or not 0 <= cache_slots <= 16:
        raise ValueError("cache_slots must be 0..16")
    return gpu_bindings(gpu_indices)


class Pool:
    """Bounded scheduler. Named sessions are FIFO and pinned to one worker."""

    def __init__(
        self,
        workers=2,
        memory_mb=2048,
        capacity=64,
        sessions=8,
        history=128,
        worker_limit_mb=None,
        cache_slots=1,
        gpu_indices=None,
    ):
        bindings = worker_bindings(
            workers=workers,
            memory_mb=memory_mb,
            worker_limit_mb=worker_limit_mb,
            cache_slots=cache_slots,
            gpu_indices=gpu_indices,
        )
        self.worker_limit_mb = worker_limit_mb
        self.cache_slots = cache_slots
        limits = capacity, sessions, history
        if not all(type(n) is int and n > 0 for n in limits):
            raise ValueError("limits must be positive integers")
        self.memory_mb, self.capacity = memory_mb, capacity
        self.sessions, self.history = sessions, history
        self._jobs = {}
        self._completed = OrderedDict()
        self.gpu_count = len(bindings)
        total = workers + self.gpu_count
        self.worker_threads = max(1, min(8, (os.cpu_count() or 2) // total))
        self._sequence = 0
        self._pins = {}
        self._cv = threading.Condition()
        self._ready = threading.Event()
        self._closing = False
        self._slots = [dict(device="cpu", index=i) for i in range(workers)]
        for offset, (index, token) in enumerate(bindings):
            self._slots.append(
                dict(
                    device="gpu",
                    index=workers + offset,
                    gpu_index=index,
                    gpu_token=token,
                )
            )
        self._io = ThreadPoolExecutor(max_workers=total)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, request, *, session=None, priority=0, timeout=None, job=None):
        q = json.loads(json.dumps(request, allow_nan=False))
        if not isinstance(q, dict) or not isinstance(priority, int):
            raise ValueError("require request object and integer priority")
        if job is None:
            job = uuid.uuid4().hex
        if not isinstance(job, str) or not job:
            raise ValueError("invalid job")
        if session is not None and (not isinstance(session, str) or not session):
            raise ValueError("invalid session")
        if q.get("op") == "release" and session is None:
            raise ValueError("release requires session")
        timeout = _positive(q.get("timeout", 120) if timeout is None else timeout)
        budget = _positive(q.get("memory_mb", min(1024, self.memory_mb)))
        if budget > self.memory_mb:
            raise MemoryError("job exceeds pool memory budget")
        q["memory_mb"] = budget
        if q.get("mode") == "studio":
            q.setdefault("threads", self.worker_threads)
        if q.get("op", "render") in ("render", "observe", "dataset", "scan"):
            w, h = q.get("size", [640, 480])
            if type(w) is not int or type(h) is not int or min(w, h) <= 0:
                raise ValueError("invalid resolution")
            from .runtime import pixel_limit

            if w * h > pixel_limit(q):
                raise ValueError("pixel budget exceeded")
        if q.get("device") == "gpu":
            q["device"] = "cuda"
        if q.get("op") == "query":
            if q.get("device", "cpu") not in ("cpu", "auto"):
                raise ValueError(
                    "query requires float64 CPU geometry, use device=cpu or auto"
                )
            q["device"] = "cpu"
        gpu = q.get(
            "device", "auto" if q.get("op") in ("doctor", "warmup") else "cpu"
        ) in ("auto", "cuda")
        for step in q.get("timeline", []):
            if "timeline" in step:
                raise ValueError("nested timelines unsupported in pool")
            if _positive(step.get("memory_mb", budget)) > budget:
                raise MemoryError("step exceeds job budget")
            if step.get("device", "cpu") in ("auto", "cuda", "gpu"):
                gpu = True
        paths = _paths(q)
        affinity = _cache_key(q, session, self.cache_slots)
        with self._cv:
            if self._closing:
                raise RuntimeError("pool closing")
            if job in self._jobs:
                raise ValueError("duplicate job")
            active = self._active()
            if len(active) >= self.capacity:
                raise RuntimeError("queue full")
            if any(_conflicts(paths, j["paths"]) for j in active):
                raise FileExistsError("output overlaps an active job")
            if session is not None:
                names = set(self._pins) | {j["session"] for j in active if j["session"]}
                if session not in names and len(names) >= self.sessions:
                    raise RuntimeError("session limit, release an idle session")
            self._jobs[job] = dict(
                job=job,
                status="queued",
                request=q,
                paths=paths,
                affinity=affinity,
                priority=priority,
                session=session,
                timeout=timeout,
                memory_mb=budget,
                device="gpu" if gpu else "cpu",
                submitted=time.perf_counter(),
            )
            self._cv.notify_all()
        return job

    def _active(self):
        return [j for j in self._jobs.values() if j["status"] in _ACTIVE]

    @staticmethod
    def _public(record):
        return {
            k: v
            for k, v in record.items()
            if k
            not in ("request", "paths", "affinity", "submitted", "started", "future")
        }

    def status(self, job):
        with self._cv:
            return self._public(self._jobs[job])

    def wait(self, job, timeout=None):
        with self._cv:
            record = self._jobs[job]
            ready = self._cv.wait_for(lambda: record["status"] not in _ACTIVE, timeout)
            if not ready:
                raise TimeoutError("wait expired, job still active")
            return self._public(record)

    def cancel(self, job):
        with self._cv:
            j = self._jobs[job]
            if j["status"] == "queued":
                self._finish(j, status="cancelled")
            elif j["status"] == "running":
                self._stop(self._slots[j["worker"]], "cancelled")
            return self.status(job)

    def forget(self, job):
        """Release a terminal record after its consumer has saved the reply."""
        with self._cv:
            if self._jobs[job]["status"] in _ACTIVE:
                raise ValueError("cannot forget an active job")
            del self._jobs[job]
            self._completed.pop(job, None)
            return dict(forgotten=job)

    def stats(self):
        with self._cv:
            active = self._active()
            return dict(
                queued=sum(j["status"] == "queued" for j in active),
                reserved_mb=sum(
                    j["memory_mb"] for j in active if j["status"] == "running"
                ),
                memory_mb=self.memory_mb,
                worker_limit_mb=self.worker_limit_mb,
                cache_slots=self.cache_slots,
                sessions=dict(self._pins),
                workers=[
                    dict(
                        index=s["index"],
                        device=s["device"],
                        gpu_index=s.get("gpu_index"),
                        pid=s["proc"].pid if "proc" in s else None,
                        guard=s["guard"].policy if "guard" in s else None,
                        job=s.get("job"),
                        resident=len(s.get("resident", ())),
                        cache_hits=s.get("hits", 0),
                        cache_misses=s.get("misses", 0),
                    )
                    for s in self._slots
                ],
            )

    def _finish(self, j, **reply):
        j.update(
            reply,
            seconds=round(time.perf_counter() - j.get("started", j["submitted"]), 5),
        )
        for key in ("request", "paths", "future", "affinity"):
            j.pop(key, None)
        self._completed[j["job"]] = None
        self._ready.set()
        self._cv.notify_all()

    def _stop(self, slot, state, **detail):
        slot.pop("resident", None)
        proc = slot.pop("proc", None)
        if proc:
            # A broken reply pipe can wake the I/O thread before the OS
            # publishes the process exit code. Preserve it when available.
            if state == "crashed" and proc.is_alive():
                proc.join(timeout=0.1)
            forced = proc.is_alive()
            if forced:
                proc.kill()
            proc.join()
            if state == "crashed":
                detail.update(exitcode=proc.exitcode, supervisor_terminated=forced)
            proc.close()
            slot.pop("pipe").close()
        if "guard" in slot:
            slot.pop("guard").close()
        lost = [k for k, v in self._pins.items() if v == slot["index"]]
        for key in lost:
            del self._pins[key]
        job = slot.pop("job", None)
        if job is not None:
            if state == "crashed":
                stateless = self._jobs[job]["session"] is None
                detail.update(
                    code="WORKER_LOST",
                    error="WorkerLost",
                    message="worker exited or lost its reply channel",
                    retryable=stateless,
                    action="retry in a fresh worker"
                    if stateless
                    else "reload the scene and replay state in a new session",
                )
            self._finish(self._jobs[job], status=state, lost_sessions=lost, **detail)
        for j in self._active():
            if j["session"] in lost:
                self._finish(
                    j,
                    status="failed",
                    error="SessionLost",
                    message="reload scene",
                    code="SESSION_LOST",
                    retryable=False,
                    action="reload the scene before applying changes",
                )

    def _launch(self, slot, j):
        if "proc" not in slot:
            ctx = mp.get_context("spawn")
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker,
                args=(
                    child,
                    self.worker_limit_mb,
                    self.cache_slots,
                    slot.get("gpu_token"),
                ),
                daemon=True,
            )
            try:
                proc.start()
            finally:
                child.close()
            slot.update(proc=proc, pipe=parent)
            slot["guard"] = WorkerGuard(proc, self.worker_limit_mb)
        name = j["session"]
        if name is not None:
            self._pins[name] = slot["index"]
        slot["job"] = j["job"]
        now = time.perf_counter()
        self._sequence += 1
        slot["used"] = self._sequence
        j.update(
            sequence=self._sequence,
            worker=slot["index"],
            gpu_index=slot.get("gpu_index"),
            pid=slot["proc"].pid,
            guard=slot["guard"].policy,
            started=now,
            status="running",
            queued_seconds=round(now - j["submitted"], 5),
        )
        j["future"] = self._io.submit(_exchange, slot["pipe"], name, j["request"])
        j["future"].add_done_callback(self._notify)

    def _notify(self, _):
        with self._cv:
            self._cv.notify_all()

    def _poll(self, slot):
        if "proc" not in slot:
            return
        if not slot["proc"].is_alive():
            self._stop(slot, "crashed", exitcode=slot["proc"].exitcode)
            return
        if "job" not in slot:
            return
        j = self._jobs[slot["job"]]
        if time.perf_counter() - j["started"] > j["timeout"] and not j["future"].done():
            self._stop(slot, "timeout")
        elif j["future"].done():
            try:
                reply = j["future"].result()
            except Exception as exc:
                self._stop(slot, "crashed", channel_error=type(exc).__name__)
                return
            if "_resident" in reply:
                slot["resident"] = reply.pop("_resident")
                counter = "hits" if reply["cache_hit"] else "misses"
                slot[counter] = slot.get(counter, 0) + 1
            del slot["job"]
            if j["request"].get("op") == "release":
                self._pins.pop(j["session"], None)
            self._finish(j, **reply)

    def _dispatch(self):
        seen = set()
        eligible = []
        available = self.memory_mb
        for j in self._active():
            if j["status"] == "running":
                available -= j["memory_mb"]
            elif j["session"] not in seen:
                eligible.append(j)
            if j["session"]:
                seen.add(j["session"])
        for j in sorted(eligible, key=lambda x: -x["priority"]):
            if j["memory_mb"] > available or j["status"] != "queued":
                continue
            pin = self._pins.get(j["session"])
            choices = self._slots
            if j["affinity"] is not None:

                def cost(slot):
                    hot = slot.get("resident", ())
                    # Prefer a hit, then spare capacity, then a warm worker.
                    # A busy worker never delays another runnable job.
                    return (
                        j["affinity"] not in hot,
                        len(hot) >= self.cache_slots,
                        "proc" not in slot,
                        slot.get("used", 0),
                    )

                choices = sorted(choices, key=cost)
            for slot in choices:
                if "job" in slot:
                    continue
                if pin is not None and slot["index"] != pin:
                    continue
                if slot["device"] != j["device"]:
                    if pin is None:
                        continue
                    if j["device"] == "gpu" and j["request"].get("op") != "release":
                        self._finish(
                            j,
                            status="failed",
                            error="DeviceMismatch",
                            message="use a new GPU session and reload scene",
                        )
                        break
                try:
                    self._launch(slot, j)
                    available -= j["memory_mb"]
                except Exception as exc:
                    self._stop(slot, "failed", **_error(exc))
                    self._finish(j, status="failed", **_error(exc))
                break

    def _run(self):
        with self._cv:
            while True:
                for slot in self._slots:
                    self._poll(slot)
                self._dispatch()
                while len(self._completed) > self.history:
                    key, _ = self._completed.popitem(last=False)
                    del self._jobs[key]
                if self._closing and not self._active():
                    break
                self._cv.wait(0.01 if self._active() else 0.25)
            for slot in self._slots:
                if "proc" in slot:
                    try:
                        slot["pipe"].send(None)
                        slot["proc"].join(1)
                    except OSError:
                        pass
                    self._stop(slot, "cancelled")

    def close(self, cancel=False):
        with self._cv:
            self._closing = True
            if cancel:
                for j in self._active():
                    self.cancel(j["job"])
            self._cv.notify_all()
        self._thread.join()
        self._io.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.close(cancel=kind is not None)


def serve():
    """One reply per control line. EOF drains submitted work."""
    with Pool(
        workers=int(os.environ.get("OS_RENDER_WORKERS", "2")),
        memory_mb=int(os.environ.get("OS_RENDER_MEMORY_MB", "2048")),
        worker_limit_mb=int(os.environ.get("OS_RENDER_WORKER_LIMIT_MB", "0")) or None,
        cache_slots=int(os.environ.get("OS_RENDER_CACHE_SLOTS", "1")),
        gpu_indices=[int(i) for i in os.environ["OS_RENDER_GPUS"].split(",")]
        if "OS_RENDER_GPUS" in os.environ
        else None,
    ) as pool:
        for line in sys.stdin:
            try:
                q = json.loads(line)
                op = q.pop("op")
                if op == "submit":
                    reply = dict(status="accepted", job=pool.submit(**q))
                elif op in ("wait", "status", "cancel", "stats", "forget"):
                    reply = getattr(pool, op)(**q)
                else:
                    raise ValueError(
                        "expected submit, wait, status, cancel, forget or stats"
                    )
                print(json.dumps(reply, allow_nan=False), flush=True)
            except Exception as exc:
                print(json.dumps(dict(status="error", **_error(exc))), flush=True)
