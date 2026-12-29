"""SQLite-backed single-host renderer queue. No listener, network or daemon required."""

import argparse
import json
import os
import sqlite3
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from ._publication import (
    LockBusy,
    build_id,
    digest,
    directory,
    encode,
    initialize,
    lock,
    seal,
    validate,
    verify_files,
)
from .jobs import Pool, worker_bindings
from .runtime import diagnostic

_ACTIVE = ("queued", "running", "cancelling", "publishing")
_CAPACITY = 1024
_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
 job TEXT PRIMARY KEY, signature TEXT NOT NULL, build TEXT NOT NULL,
 agent TEXT NOT NULL, priority INTEGER NOT NULL, lane TEXT NOT NULL, memory_mb INTEGER NOT NULL,
 status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, queued REAL NOT NULL,
 attempt INTEGER NOT NULL DEFAULT 0, retries INTEGER NOT NULL, pid INTEGER, token TEXT,
 result TEXT, error TEXT, manifest TEXT
);
CREATE TABLE IF NOT EXISTS inputs (signature TEXT PRIMARY KEY, request TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS queue_state ON jobs(status,queued);
CREATE TABLE IF NOT EXISTS bindings (key TEXT PRIMARY KEY, job TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
 seq INTEGER PRIMARY KEY, job TEXT NOT NULL, time REAL, attempt INTEGER, status TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS history ON events(job,seq);
CREATE TABLE IF NOT EXISTS agents (agent TEXT PRIMARY KEY, served INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS interests (job TEXT,agent TEXT,PRIMARY KEY(job,agent));
CREATE TABLE IF NOT EXISTS runs (
 token TEXT PRIMARY KEY, job TEXT NOT NULL, attempt INTEGER NOT NULL,
 claimed REAL NOT NULL, finished REAL, worker INTEGER, gpu_index INTEGER,
 cache_hit INTEGER, seconds REAL
);
CREATE INDEX IF NOT EXISTS job_runs ON runs(job,attempt);
"""


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError("require a nonempty name up to 256 characters")
    return value


class QueueFull(RuntimeError):
    """A whole batch needs more free slots than are currently available."""

    def __init__(self, needed):
        self.needed = needed
        super().__init__(f"queue capacity reached, need {needed} free slots")


def _vacancies(db):
    count = db.execute("SELECT count(*) FROM jobs WHERE status IN (?,?,?,?)", _ACTIVE)
    return _CAPACITY - count.fetchone()[0]


def _share(seconds):
    if type(seconds) not in (int, float) or not 0 <= seconds <= 86400:
        raise ValueError("share_seconds must be in 0..86400")
    return seconds


def _get(db, job):
    row = db.execute("SELECT * FROM jobs WHERE job=?", (job,)).fetchone()
    if row is None:
        raise KeyError("unknown job")
    return row


def _record(db, job, state, **changes):
    now = time.time()
    fields = ", ".join(f"{k}=?" for k in changes)
    suffix = ", " + fields if fields else ""
    db.execute(
        f"UPDATE jobs SET status=?, updated=?{suffix} WHERE job=?",
        (state, now, *changes.values(), job),
    )
    db.execute(
        "INSERT INTO events(job,time,attempt,status,detail) "
        "SELECT job,updated,attempt,status,error FROM jobs WHERE job=?",
        (job,),
    )


def _brief(row):
    res = {
        key: row[key]
        for key in (
            "job",
            "agent",
            "status",
            "attempt",
            "retries",
            "priority",
            "lane",
            "memory_mb",
            "created",
            "updated",
            "pid",
        )
    }
    if row["error"]:
        res["diagnostic"] = json.loads(row["error"])
    return res


class Queue:
    """One durable directory. Connections are independent across clients and threads."""

    def __init__(self, root):
        self.root = initialize(root)
        with lock(self.root / ".init.lock", wait=True), self._db() as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise OSError("local SQLite WAL required")
            db.executescript(_SCHEMA)
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                db.execute("INSERT OR IGNORE INTO interests SELECT job,agent FROM jobs")
                db.execute("PRAGMA user_version=1")

    @contextmanager
    def _db(self, write=False):
        db = sqlite3.connect(self.root / "queue.db", timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def _prepare(self, request, agent, priority, retries, key, reuse):
        _name(agent)
        if key is not None:
            _name(key)
        if type(priority) is not int or not -10 <= priority <= 10:
            raise ValueError("priority must be an integer from -10 to 10")
        if (
            type(retries) is not int
            or not 0 <= retries <= 10
            or type(reuse) is not bool
        ):
            raise ValueError("require integer retries from 0 to 10 and boolean reuse")
        q = validate(request)
        payload = encode(q)
        signature = digest(build_id() + payload)
        job = signature if reuse else digest(signature + uuid.uuid4().hex)
        return q, payload, signature, job, key

    def _enqueue(self, prepared, agent, priority, retries):
        # Never hold a writer transaction while hashing large completed files.
        checked = {}
        while True:
            pending = {}
            with self._db(True) as db:
                result = self._insert(
                    db, prepared, agent, priority, retries, checked, pending
                )
                if not pending:
                    return result
                db.rollback()
            self._verify_many(pending)
            checked.update(pending)

    def _verify_many(self, manifests):
        """Verify immutable output bytes outside any SQLite transaction."""

        def verify(item):
            job, manifest = item
            verify_files(self.root / "results" / job, manifest)

        if len(manifests) < 8:
            for item in manifests.items():
                verify(item)
            return
        with ThreadPoolExecutor(
            max_workers=min(4, os.cpu_count() or 1), thread_name_prefix="osr-check"
        ) as workers:
            for _ in workers.map(verify, manifests.items()):
                pass

    def _insert(self, db, prepared, agent, priority, retries, checked, pending):
        result = []
        added = 0
        for q, payload, signature, job, key in prepared:
            if key is not None:
                old = db.execute(
                    "SELECT job FROM bindings WHERE key=?", (key,)
                ).fetchone()
                if old:
                    job = old["job"]
                else:
                    db.execute("INSERT INTO bindings VALUES (?,?)", (key, job))
            row = db.execute(
                "SELECT signature,status,manifest FROM jobs WHERE job=?", (job,)
            ).fetchone()
            if row and row["signature"] != signature:
                raise ValueError(
                    "idempotency key already bound to another request or build"
                )
            if (
                row
                and row["status"] == "done"
                and (job not in checked or checked[job] != row["manifest"])
            ):
                pending[job] = row["manifest"]
            if not row:
                added += 1
                now = time.time()
                lane = "gpu" if q.get("device") in ("auto", "cuda") else "cpu"
                db.execute(
                    "INSERT OR IGNORE INTO inputs VALUES (?,?)",
                    (signature, payload),
                )
                db.execute(
                    """INSERT INTO jobs(job,signature,build,agent,priority,lane,
                            memory_mb,status,created,updated,queued,retries)
                            VALUES (?,?,?,?,?,?,?,'queued',?,?,?,?)""",
                    (
                        job,
                        signature,
                        build_id(),
                        agent,
                        priority,
                        lane,
                        q["memory_mb"],
                        now,
                        now,
                        now,
                        retries,
                    ),
                )
                _record(db, job, "queued")
            db.execute("INSERT OR IGNORE INTO interests VALUES (?,?)", (job, agent))
            result.append((job, bool(row)))
        # Count once inside the same IMMEDIATE transaction, including new
        # rows. Raising rolls back bindings, interests and events as a unit.
        if added and _vacancies(db) < 0:
            raise QueueFull(added)
        return result

    def submit(
        self, request, *, agent="local", priority=0, retries=1, key=None, reuse=True
    ):
        item = self._prepare(request, agent, priority, retries, key, reuse)
        [(job, duplicate)] = self._enqueue([item], agent, priority, retries)
        return dict(self.status(job), duplicate=duplicate)

    def submit_many(
        self, requests, *, agent="local", priority=0, retries=1, keys=None, reuse=True
    ):
        """Admit the entire batch in one transaction or none of it."""
        batch = self._batch(requests, agent, priority, retries, keys, reuse)
        entries = self._enqueue(batch, agent, priority, retries)
        return dict(
            jobs=[dict(job=job, duplicate=d) for job, d in entries],
            accepted=sum(not d for _, d in entries),
            duplicates=sum(d for _, d in entries),
        )

    def _batch(self, requests, agent, priority, retries, keys, reuse):
        if not isinstance(requests, list) or not 1 <= len(requests) <= 256:
            raise ValueError("expected 1..256 requests")
        if keys is None:
            keys = [None] * len(requests)
        if not isinstance(keys, list) or len(keys) != len(requests):
            raise ValueError("keys must match requests")
        batch = []
        total = 0
        for req, key in zip(requests, keys, strict=True):
            item = self._prepare(req, agent, priority, retries, key, reuse)
            total += len(item[1])
            if total > 16_777_216:
                raise ValueError("batch exceeds 16 MiB, use immutable handles")
            batch.append(item)
        return batch

    def status(self, job, verify=False):
        with self._db() as db:
            row = _get(db, job)
        return self._status(row, verify)

    def _status(self, row, verify):
        report = _brief(row)
        if row["status"] in ("running", "cancelling", "failed", "timeout", "cancelled"):
            for path in (self.root / "checkpoints" / row["job"]).glob(
                "*/progress.json"
            ):
                try:
                    item = json.loads(path.read_text(encoding="ascii"))
                    if item["updated"] > report.get("progress", {}).get("updated", 0):
                        report["progress"] = item
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        if row["status"] == "done":
            folder = self.root / "results" / row["job"]
            if verify:
                verify_files(folder, row["manifest"])
            report.update(
                out=str(folder),
                result=json.loads(row["result"]),
                request_file=str(folder / "request.json"),
                publication=str(folder / "publication.json"),
            )
        return report

    def status_many(self, jobs, *, verify=False):
        """A bounded response. Individual full reports remain available by ID."""
        if (
            not isinstance(jobs, list)
            or not 1 <= len(jobs) <= 1024
            or not all(isinstance(job, str) for job in jobs)
        ):
            raise ValueError("expected 1..1024 job IDs")
        unique = list(dict.fromkeys(jobs))
        records = {}
        columns = "job,status,attempt,manifest" if verify else "job,status,attempt"
        with self._db() as db:
            db.execute("BEGIN")
            for offset in range(0, len(unique), 500):
                chunk = unique[offset : offset + 500]
                marks = ",".join("?" for _ in chunk)
                for row in db.execute(
                    "SELECT " + columns + " FROM jobs WHERE job IN (" + marks + ")",
                    chunk,
                ):
                    records[row["job"]] = row
        states = {}
        result = []
        completed = {}
        for job in unique:
            if job not in records:
                raise KeyError("unknown job")
            row = records[job]
            state = row["status"]
            states[state] = states.get(state, 0) + 1
            if state == "done" and verify:
                completed[job] = row["manifest"]
            result.append(dict(job=job, status=state, attempt=row["attempt"]))
        if completed:
            self._verify_many(completed)
        return dict(
            jobs=result, counts=states, pending=sum(states.get(k, 0) for k in _ACTIVE)
        )

    def wait_many(self, jobs, *, timeout=None, verify=True):
        if timeout is not None and (
            type(timeout) not in (int, float) or not 0 <= timeout <= 86400
        ):
            raise ValueError("invalid wait timeout")
        start = time.monotonic()
        while True:
            report = self.status_many(jobs)
            if not report["pending"]:
                return self.status_many(jobs, verify=True) if verify else report
            if timeout is not None and time.monotonic() - start >= timeout:
                raise TimeoutError("wait expired, batch still active")
            time.sleep(0.05)

    def history(self, job):
        with self._db() as db:
            _get(db, job)
            records = db.execute(
                "SELECT * FROM events WHERE job=? ORDER BY seq", (job,)
            )
            return dict(
                job=job,
                runs=[
                    dict(r)
                    for r in db.execute(
                        "SELECT attempt,claimed,finished,worker,gpu_index,cache_hit,seconds "
                        "FROM runs WHERE job=? ORDER BY attempt",
                        (job,),
                    )
                ],
                events=[
                    dict(
                        row, detail=json.loads(row["detail"]) if row["detail"] else None
                    )
                    for row in records
                ],
            )

    def wait(self, job, timeout=None, verify=True):
        if timeout is not None and (
            type(timeout) not in (int, float) or not 0 <= timeout <= 86400
        ):
            raise ValueError("invalid wait timeout")
        start = time.monotonic()
        while True:
            result = self.status(job, verify=verify)
            if result["status"] not in _ACTIVE:
                return result
            if timeout is not None and time.monotonic() - start >= timeout:
                raise TimeoutError("wait expired, job still active")
            time.sleep(0.05)

    def cancel(self, job, *, agent=None):
        """With an agent ID withdraw only this interest. Bare cancel is global."""
        with self._db(True) as db:
            state = _get(db, job)["status"]
            remaining = 0
            if agent is not None:
                _name(agent)
                if not db.execute(
                    "DELETE FROM interests WHERE job=? AND agent=?", (job, agent)
                ).rowcount:
                    raise ValueError("agent has no active interest in job")
                remaining = db.execute(
                    "SELECT count(*) FROM interests WHERE job=?", (job,)
                ).fetchone()[0]
            if not remaining:
                if state == "queued":
                    _record(db, job, "cancelled")
                elif state == "running":
                    _record(db, job, "cancelling")
        status = self.status(job)
        if agent is not None:
            status.update(detached=agent, remaining_agents=remaining)
        return status

    def retry(self, job, *, agent=None):
        with self._db(True) as db:
            row = _get(db, job)
            if row["status"] not in ("failed", "timeout", "cancelled"):
                raise ValueError("retry requires a failed, timed-out or cancelled job")
            if row["build"] != build_id():
                raise ValueError("engine changed, submit under a new key")
            if os.path.lexists(self.root / "results" / job):
                raise FileExistsError("existing result requires manual review")
            if _vacancies(db) < 1:
                raise QueueFull(1)
            identity = _name(agent) if agent is not None else row["agent"]
            db.execute("INSERT OR IGNORE INTO interests VALUES (?,?)", (job, identity))
            _record(
                db,
                job,
                "queued",
                queued=time.time(),
                pid=None,
                error=None,
                result=None,
                token=None,
                manifest=None,
            )
        return self.status(job)

    def stats(self):
        with self._db() as db:
            db.execute("BEGIN")
            counts = dict(
                db.execute("SELECT status,count(*) FROM jobs GROUP BY status")
            )
            active = db.execute(
                "SELECT jobs.job,agent,pid,lane,memory_mb,runs.finished FROM jobs "
                "LEFT JOIN runs USING(token) "
                "WHERE status IN ('running','cancelling','publishing')"
            )
            running, sealing = [], []
            for row in active:
                item = dict(row)
                (running if item.pop("finished") is None else sealing).append(item)
        try:
            with lock(self.root / ".broker.lock"):
                broker = False
        except RuntimeError:
            broker = True
        return dict(
            counts=counts,
            running=running,
            sealing=sealing,
            broker=broker,
            reserved_mb=sum(j["memory_mb"] for j in running),
        )

    def reclaim(self, jobs, *, dry_run=True):
        """Verify published results and inspect or remove their scratch files."""
        from ._publication import reclaim

        if (
            not isinstance(jobs, list)
            or not 1 <= len(jobs) <= 1024
            or not all(isinstance(job, str) for job in jobs)
            or type(dry_run) is not bool
        ):
            raise ValueError("expected 1..1024 job IDs and boolean dry_run")
        with lock(self.root / ".broker.lock"):
            records = []
            with self._db() as db:
                db.execute("BEGIN")
                for job in dict.fromkeys(jobs):
                    row = _get(db, job)
                    tokens = [
                        r["token"]
                        for r in db.execute(
                            "SELECT token FROM runs WHERE job=?", (job,)
                        )
                    ]
                    records.append((row, tokens))
            return reclaim(self.root, records, dry_run)

    def drive(
        self,
        jobs,
        *,
        workers=2,
        memory_mb=2048,
        worker_limit_mb=None,
        cache_slots=1,
        gpu_indices=None,
        verify=True,
        timeout=None,
        share_seconds=0,
    ):
        """Cooperatively run this queue. Another waiting client can take over.

        No detached process is installed. On completion the owner may keep
        serving compatible backlog for share_seconds. Already-dispatched work
        always finishes before the owner releases the lock.
        """
        if timeout is not None and (
            type(timeout) not in (float, int) or not 0 <= timeout <= 86400
        ):
            raise ValueError("invalid wait timeout")
        start = time.monotonic()
        target = _Goal(
            self, jobs, start + timeout if timeout is not None else float("inf")
        )
        target.share_seconds = _share(share_seconds)
        return self._cooperate(
            target,
            verify=verify,
            workers=workers,
            memory_mb=memory_mb,
            worker_limit_mb=worker_limit_mb,
            cache_slots=cache_slots,
            gpu_indices=gpu_indices,
        )

    def _cooperate(self, target, *, verify, **options):
        leads = 0
        while not target.is_set():
            try:
                self.run(stop=target, **options)
                leads += 1
            except LockBusy:
                time.sleep(0.1)
        if target.waiting:
            raise TimeoutError("queue admission expired, batch not submitted")
        report = self.status_many(target.jobs, verify=verify)
        if report["pending"]:
            raise TimeoutError("cooperative wait expired, jobs still active")
        return dict(**report, broker_runs=leads)

    def apply_file(
        self,
        path,
        *,
        agent="local",
        retries=2,
        priority=0,
        key=None,
        reuse=True,
        broker=None,
        timeout=None,
    ):
        """Freeze a standalone request and publish under this queue's result root."""
        from . import store
        from .scene import load

        path = Path(path).resolve(strict=True)
        q = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(q, dict) or not isinstance(q.get("scene"), (str, dict)):
            raise ValueError("queue run expects a request file with a scene")
        if q.get("op", "render") not in (
            "render",
            "observe",
            "dataset",
            "scan",
            "query",
        ):
            raise ValueError("unsupported durable file operation")
        if any(str(name).startswith("_") for name in q):
            raise ValueError("private request fields are not supported")
        owned = [name for name in ("out", "checkpoint_dir") if name in q]
        for name in owned:
            del q[name]
        source = q["scene"]
        base = path.parent
        if isinstance(source, str):
            if not source:
                raise ValueError("empty scene path")
            file = (base / source).resolve(strict=True)
            base = file.parent
            source = load(file)
        if store.is_handle(source):
            scene = dict(source, store=str((base / source["store"]).resolve()))
        else:
            source = load(source)
            if "objects" not in source:
                raise ValueError("expected scene objects")
            for obj in store._records(source):
                if "mesh_npy" in obj:
                    obj["mesh_npy"] = {
                        k: str((base / v).resolve(strict=True))
                        for k, v in obj["mesh_npy"].items()
                    }
                mat = obj.get("material", {})
                if "texture" in mat:
                    mat["texture"] = str((base / mat["texture"]).resolve(strict=True))
            scene = store.publish(source, self.root / "library")["scene"]
        q["scene"] = scene
        result = self.apply(
            q,
            agent=agent,
            priority=priority,
            retries=retries,
            key=key,
            reuse=reuse,
            broker=broker,
            timeout=timeout,
        )
        return dict(result, scene=scene, queue_managed=owned)

    def apply(
        self,
        request,
        *,
        agent="local",
        priority=0,
        retries=1,
        key=None,
        reuse=True,
        broker=None,
        timeout=None,
    ):
        """Submit, participate in recovery and return a verified single result."""
        result = self._apply_batch(
            [request],
            agent,
            priority,
            retries,
            [key],
            reuse,
            broker,
            timeout,
            verify=False,
        )
        entry = result["jobs"][0]
        return dict(
            self.status(entry["job"], verify=True),
            duplicate=entry["duplicate"],
            broker_runs=result["broker_runs"],
            backpressure=result["backpressure"],
        )

    def apply_many(
        self,
        requests,
        *,
        agent="local",
        priority=0,
        retries=1,
        keys=None,
        reuse=True,
        broker=None,
        timeout=None,
    ):
        """Cooperate on backlog, admit a batch atomically and verify every result."""
        return self._apply_batch(
            requests,
            agent,
            priority,
            retries,
            keys,
            reuse,
            broker,
            timeout,
            verify=True,
        )

    def _apply_batch(
        self,
        requests,
        agent,
        priority,
        retries,
        keys,
        reuse,
        broker,
        timeout,
        *,
        verify,
    ):
        if timeout is not None and (
            type(timeout) not in (float, int) or not 0 <= timeout <= 86400
        ):
            raise ValueError("invalid wait timeout")
        options = {} if broker is None else broker
        if not isinstance(options, dict) or set(options) - {
            "workers",
            "memory_mb",
            "worker_limit_mb",
            "cache_slots",
            "gpu_indices",
            "share_seconds",
        }:
            raise ValueError("invalid broker options")
        options = options.copy()
        share = _share(options.pop("share_seconds", 0))
        worker_bindings(**options)
        batch = self._batch(requests, agent, priority, retries, keys, reuse)
        if "memory_mb" not in options:
            options = dict(
                options, memory_mb=max(2048, *(q[0]["memory_mb"] for q in batch))
            )
        deadline = time.monotonic() + timeout if timeout is not None else float("inf")
        goal = _Admission(self, deadline, batch, agent, priority, retries)
        goal.share_seconds = share
        result = self._cooperate(goal, verify=verify, **options)
        unique = {row["job"]: row for row in result.pop("jobs")}
        return dict(
            **result,
            jobs=[dict(unique[job], duplicate=d) for job, d in goal.entries],
            accepted=sum(not d for _, d in goal.entries),
            duplicates=sum(d for _, d in goal.entries),
            backpressure=goal.backpressure,
        )

    def run(
        self,
        *,
        workers=2,
        memory_mb=2048,
        worker_limit_mb=None,
        cache_slots=1,
        gpu_indices=None,
        drain=False,
        stop=None,
    ):
        """Run foreground broker, optionally drain once or stop after a threading.Event."""
        options = dict(
            workers=workers,
            memory_mb=memory_mb,
            cache_slots=cache_slots,
            gpu_indices=gpu_indices,
        )
        # The broker explicitly forgets every acknowledged terminal reply.
        # At most one token per CPU/GPU slot awaits acknowledgement.
        if type(workers) is int:
            n = workers + (
                len(gpu_indices) if isinstance(gpu_indices, (list, tuple)) else 1
            )
            options.update(capacity=n, history=n)
        if worker_limit_mb is not None:
            options["worker_limit_mb"] = worker_limit_mb
        # Keep a reader connection open to avoid recreating WAL sidecars on every poll.
        with (
            lock(self.root / ".broker.lock"),
            self._db() as keeper,
            Pool(**options) as pool,
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="osr-seal") as output,
        ):
            keeper.execute("SELECT count(*) FROM agents").fetchone()
            broker = _Broker(self, pool, workers, keeper, output)
            if isinstance(stop, _Goal):
                broker.targets = stop.targets
                broker.goal = stop
            broker.recover()
            while True:
                broker.poll()
                if broker.goal is not None:
                    broker.goal.refresh_if_terminal(keeper)
                closing = stop is not None and stop.is_set()
                if (
                    (not closing or isinstance(stop, _Goal) and stop.sharing())
                    and len(broker.sealing) < broker.limit
                    and broker.pending()
                ):
                    broker.dispatch()
                busy = broker.active or broker.sealing
                if (
                    not busy
                    and not closing
                    and isinstance(stop, _Admission)
                    and stop.waiting
                ):
                    # No compatible backlog. Try once more in case other
                    # clients just submitted the same requests. Never hold
                    # the broker lock waiting for a different build/budget.
                    stop.admit()
                    if stop.waiting:
                        raise QueueFull(stop.needed)
                    continue
                if not busy and (closing or drain and not broker.pending()):
                    return self._totals()
                # Finish notifications also wake the loop for sub-millisecond
                # queries. Poll external cancellations and new work on timeout.
                pool._ready.wait(0.02 if busy else 0.05)
                pool._ready.clear()

    def _totals(self):
        with self._db() as db:
            return dict(db.execute("SELECT status,count(*) FROM jobs GROUP BY status"))


class _Goal:
    """Lightweight wait condition, keeping progress checks out of the hot path."""

    def __init__(self, queue, jobs, deadline):
        self.queue = queue
        self.jobs = jobs
        self.targets = set(jobs)
        self.waiting = False
        self.deadline = deadline
        self.next_check = 0
        self.stopped = False
        self.share_seconds = 0
        self.share_until = 0
        self.pending = []

    def refresh_if_terminal(self, db):
        """Check one pending goal cheaply, including inside the claim transaction.

        A terminal target must not authorize claiming unrelated work until
        the next 80 ms client poll. Recheck all states once the last known
        target finishes, since another client can explicitly retry a job.
        """
        if self.waiting or self.stopped:
            return False
        while self.pending:
            status = db.execute(
                "SELECT status FROM jobs WHERE job=?", (self.pending[-1],)
            ).fetchone()
            if status and status[0] in _ACTIVE:
                return False
            self.pending.pop()
        self.next_check = 0
        return True

    def sharing(self):
        # Dispatch while there is compatible work. The caller exits as soon
        # as all slots are idle, even if the sharing interval has not elapsed.
        return self.stopped and time.monotonic() < self.share_until

    def is_set(self):
        now = time.monotonic()
        if now >= self.next_check and not self.stopped:
            report = self.queue.status_many(self.jobs)
            self.pending = [r["job"] for r in report["jobs"] if r["status"] in _ACTIVE]
            self.stopped = not self.pending
            if self.stopped:
                self.share_until = min(self.deadline, now + self.share_seconds)
            self.next_check = now + 0.08
        return self.stopped or now >= self.deadline


class _Admission(_Goal):
    """Wait for room without losing the broker's warm workers or splitting a batch."""

    def __init__(self, queue, deadline, batch, agent, priority, retries):
        super().__init__(queue, [], deadline)
        self.args = (batch, agent, priority, retries)
        self.waiting = True
        self.backpressure = False
        self.admit()

    def admit(self):
        try:
            self.entries = self.queue._enqueue(*self.args)
        except QueueFull as e:
            if e.needed > _CAPACITY:
                raise
            self.backpressure = True
            self.needed = e.needed
            self.next_check = time.monotonic() + 0.08
            self.retry_at = time.monotonic() + 1
        else:
            self.waiting = False
            self.jobs = list(dict.fromkeys(job for job, _ in self.entries))
            self.targets.update(self.jobs)
            self.next_check = 0

    def is_set(self):
        now = time.monotonic()
        if self.waiting:
            if now >= self.deadline:
                return True
            if now >= self.next_check:
                self.next_check = now + 0.08
                with self.queue._db() as db:
                    room = _vacancies(db) >= self.needed
                if room or now >= self.retry_at:
                    self.admit()
        return False if self.waiting else super().is_set()


class _Broker:
    def __init__(self, queue, pool, workers, keeper, output):
        self.root = queue.root
        self.keeper = keeper
        self.output = output
        self.sealing = {}
        self.limit = max(2, workers + pool.gpu_count)
        self.pool = pool
        self.slots = {"cpu": workers, "gpu": pool.gpu_count}
        self.active = {}
        self.targets = None
        self.goal = None

    @contextmanager
    def db(self, write=False):
        # Only the broker thread owns this connection and the publication
        # state machine. Hashing threads never write the database.
        with self.keeper as db:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    def pending(self):
        with self.db() as db:
            return db.execute(
                "SELECT 1 FROM jobs WHERE status='queued' LIMIT 1"
            ).fetchone()

    def finish_error(self, row, error, *, crash=False, state="failed"):
        job = row["job"]
        with self.db(True) as db:
            db.execute(
                "UPDATE runs SET finished=?,worker=?,gpu_index=?,seconds=? "
                "WHERE token=? AND finished IS NULL",
                (
                    time.time(),
                    error.get("worker"),
                    error.get("gpu_index"),
                    error.get("seconds"),
                    row["token"],
                ),
            )
            if _get(db, job)["status"] == "cancelling" or state == "cancelled":
                _record(db, job, "cancelled", pid=None)
            else:
                if crash:
                    scheduled = row["retries"] > 0
                    error = dict(
                        error,
                        retry_scheduled=scheduled,
                        retryable=True,
                        action="wait for the existing job"
                        if scheduled
                        else "resolve the failure and retry the existing job explicitly",
                    )
                if crash and row["retries"] > 0:
                    _record(
                        db,
                        job,
                        "queued",
                        queued=time.time(),
                        retries=row["retries"] - 1,
                        error=encode(error),
                        pid=None,
                    )
                else:
                    _record(db, job, state, error=encode(error), pid=None)

    def recover(self):
        with self.db() as db:
            rows = db.execute(
                "SELECT * FROM jobs WHERE status IN ('running','cancelling','publishing')"
            ).fetchall()
        for row in rows:
            if row["status"] == "publishing":
                self.publish(row, recover=True)
            else:
                self.finish_error(
                    row,
                    {"code": "BROKER_LOST", "message": "broker interrupted"},
                    crash=True,
                )

    def publish(self, row, recover=False):
        job = row["job"]
        stage = directory(self.root / "staging") / row["token"]
        final = directory(self.root / "results") / job
        try:
            if os.path.lexists(final):
                if not recover or os.path.lexists(stage):
                    raise FileExistsError("output already exists")
                verify_files(final, row["manifest"])
            else:
                if recover:
                    verify_files(stage, row["manifest"])
                stage.rename(final)
        except (OSError, ValueError) as exc:
            self.finish_error(row, diagnostic(exc))
            return
        with self.db(True) as db:
            _record(db, job, "done", pid=None)

    def complete(self, row, result):
        stage = directory(self.root / "staging") / row["token"]
        final = directory(self.root / "results") / row["job"]
        future = self.output.submit(seal, stage, final, row, result)
        self.sealing[row["job"]] = row, future
        future.add_done_callback(lambda _: self.pool._ready.set())

    def commit(self, row, future):
        try:
            signature, reply = future.result()
        except Exception as exc:
            self.finish_error(row, diagnostic(exc))
            return
        with self.db(True) as db:
            job = row["job"]
            if _get(db, job)["status"] == "cancelling":
                _record(db, job, "cancelled", pid=None)
                return
            _record(
                db,
                job,
                "publishing",
                result=encode(reply),
                manifest=signature,
                pid=None,
            )
            publishing = _get(db, job)
        self.publish(publishing)

    def poll(self):
        for job, (row, future) in list(self.sealing.items()):
            if future.done():
                self.commit(row, future)
                del self.sealing[job]
        if not self.active:
            return
        with self.db() as db:
            current_rows = {
                r["job"]: r
                for r in db.execute(
                    "SELECT job,pid,status FROM jobs WHERE status IN ('running','cancelling')"
                )
            }
        for job, row in list(self.active.items()):
            current = current_rows[job]
            token = row["token"]
            if current["status"] == "cancelling":
                self.pool.cancel(token)
                self.finish_error(row, {}, state="cancelled")
            else:
                status = self.pool.status(token)
                state = status["status"]
                if state in ("queued", "running"):
                    if current["pid"] != status.get("pid"):
                        with self.db(True) as db:
                            db.execute(
                                "UPDATE jobs SET pid=? WHERE job=?",
                                (status.get("pid"), job),
                            )
                    continue
                if state == "done":
                    with self.db(True) as db:
                        db.execute("UPDATE jobs SET pid=NULL WHERE job=?", (job,))
                        db.execute(
                            "UPDATE runs SET finished=?,worker=?,gpu_index=?,cache_hit=?,seconds=? WHERE token=?",
                            (
                                time.time(),
                                status["worker"],
                                status["gpu_index"],
                                status.get("cache_hit"),
                                status["seconds"],
                                token,
                            ),
                        )
                    self.complete(row, status["result"])
                else:
                    self.finish_error(
                        row,
                        status,
                        crash=state == "crashed",
                        state=state if state in ("timeout", "cancelled") else "failed",
                    )
            self.pool.forget(token)
            del self.active[job]

    def dispatch(self):
        free = dict(self.slots)
        available = self.pool.memory_mb
        for row in self.active.values():
            free[row["lane"]] -= 1
            available -= row["memory_mb"]
        for _ in range(sum(free.values()) + 8):
            if (
                not any(free.values())
                or available <= 0
                or len(self.active) + len(self.sealing) >= self.limit + 2
            ):
                break
            row = self.claim(free, available)
            if row is None:
                break
            try:
                if row["build"] != build_id():
                    raise ValueError("renderer changed since submission")
                if row["memory_mb"] > self.pool.memory_mb:
                    raise MemoryError("job exceeds broker memory budget")
                if os.path.lexists(directory(self.root / "results") / row["job"]):
                    raise FileExistsError("queue refuses to replace existing result")
                q = json.loads(row["request"])
                if digest(build_id() + row["request"]) != row["signature"]:
                    raise ValueError("request changed after submission")
                stage = directory(self.root / "staging") / row["token"]
                stage.mkdir()
                q["out"] = str(stage)
                q["_publication"] = [
                    str(stage),
                    str(self.root / "results" / row["job"]),
                ]
                if q["op"] in ("render", "dataset", "observe"):
                    total = 0
                    if q["op"] == "render":
                        total = len(q.get("timeline", q.get("views", [])))
                    elif q["op"] == "dataset":
                        total = len(q["views"]) if "views" in q else q.get("count", 8)
                    if total and q.get("resume_frames", True):
                        q["_frame_total"] = total
                if (
                    "_frame_total" in q
                    or q.get("mode") == "studio"
                    or any(
                        step.get("mode") == "studio" for step in q.get("timeline", [])
                    )
                ):
                    q["_checkpoint_dir"] = str(
                        directory(directory(self.root / "checkpoints") / row["job"])
                    )
                self.pool.submit(q, job=row["token"])
                self.active[row["job"]] = row
                free[row["lane"]] -= 1
                available -= row["memory_mb"]
            except Exception as exc:
                self.finish_error(row, diagnostic(exc))

    def claim(self, free, available):
        # Within an agent: bounded priority with aging. Across agents: least recently served.
        now = time.time()
        with self.db(True) as db:
            if self.goal is not None and (
                self.goal.refresh_if_terminal(db)
                or time.monotonic() >= self.goal.deadline
                or self.goal.stopped
                and not self.goal.sharing()
            ):
                return None
            candidates = db.execute(
                """
                SELECT jobs.job,lane,memory_mb,queued,build FROM jobs
                LEFT JOIN agents USING(agent) WHERE status='queued'
                    AND ((lane='cpu' AND ?) OR (lane='gpu' AND ?))
                ORDER BY coalesce(served,0), priority - (queued - ?)/5.0 DESC, jobs.rowid
                """,
                (free["cpu"], free["gpu"], now),
            )
            for candidate in candidates:
                if (
                    self.targets is not None
                    and candidate["job"] not in self.targets
                    and (
                        candidate["memory_mb"] > self.pool.memory_mb
                        or candidate["build"] != build_id()
                    )
                ):
                    # Another client may have a different installation or larger budget.
                    continue
                if available < candidate["memory_mb"] <= self.pool.memory_mb:
                    if now - candidate["queued"] >= 5:
                        return None
                    continue
                job = candidate["job"]
                row = _get(db, job)
                _record(
                    db,
                    job,
                    "running",
                    token=digest(uuid.uuid4().hex),
                    attempt=row["attempt"] + 1,
                    error=None,
                )
                db.execute(
                    "INSERT OR REPLACE INTO agents VALUES (?,last_insert_rowid())",
                    (row["agent"],),
                )
                db.execute(
                    "INSERT INTO runs(token,job,attempt,claimed) SELECT token,job,attempt,updated "
                    "FROM jobs WHERE job=?",
                    (job,),
                )
                return db.execute(
                    "SELECT jobs.*,inputs.request FROM jobs JOIN inputs USING(signature) "
                    "WHERE job=?",
                    (job,),
                ).fetchone()
        return None


def execute(queue, message):
    args = dict(message)
    op = args.pop("op")
    if op not in (
        "drive",
        "apply",
        "apply_many",
        "submit_many",
        "status_many",
        "wait_many",
        "submit",
        "status",
        "wait",
        "cancel",
        "retry",
        "history",
        "reclaim",
        "stats",
    ):
        raise ValueError("unknown queue operation, see capabilities")
    return getattr(queue, op)(**args)


def _print(result):
    print(json.dumps(result, allow_nan=False), flush=True)


def main(args=None):
    parser = argparse.ArgumentParser(prog="os-render queue")
    commands = parser.add_subparsers(dest="command", required=True)
    broker = commands.add_parser("broker", help="run a foreground local supervisor")
    broker.add_argument("root")
    broker.add_argument("--workers", type=int, default=2)
    broker.add_argument("--memory-mb", type=int, default=2048)
    broker.add_argument("--worker-limit-mb", type=int)
    broker.add_argument("--cache-slots", type=int, default=1)
    broker.add_argument(
        "--gpus", help="comma-separated visible GPU indices, one worker per device"
    )
    broker.add_argument(
        "--drain", action="store_true", help="exit when the queue empties"
    )
    client = commands.add_parser("client", help="read JSON lines or one control file")
    client.add_argument("root")
    client.add_argument("file", nargs="?")
    run = commands.add_parser("run", help="freeze and supervise a local request file")
    run.add_argument("root")
    run.add_argument("file")
    run.add_argument("--agent", default="local")
    run.add_argument("--key")
    run.add_argument("--priority", type=int, default=0)
    run.add_argument("--retries", type=int, default=2)
    run.add_argument("--workers", type=int, default=2)
    run.add_argument("--memory-mb", type=int)
    run.add_argument("--worker-limit-mb", type=int)
    run.add_argument("--cache-slots", type=int, default=1)
    run.add_argument("--share-seconds", type=float, default=0)
    run.add_argument("--gpus", help="comma-separated visible GPU indices")
    run.add_argument("--timeout", type=float, help="cooperative wait budget in seconds")
    cfg = parser.parse_args(args)
    try:
        queue = Queue(cfg.root)
        if cfg.command == "broker":
            result = queue.run(
                workers=cfg.workers,
                memory_mb=cfg.memory_mb,
                worker_limit_mb=cfg.worker_limit_mb,
                cache_slots=cfg.cache_slots,
                gpu_indices=[int(i) for i in cfg.gpus.split(",")]
                if cfg.gpus is not None
                else None,
                drain=cfg.drain,
            )
            _print(dict(status="drained", counts=result))
        elif cfg.command == "run":
            options = dict(
                workers=cfg.workers,
                worker_limit_mb=cfg.worker_limit_mb,
                cache_slots=cfg.cache_slots,
                share_seconds=cfg.share_seconds,
            )
            if cfg.memory_mb is not None:
                options["memory_mb"] = cfg.memory_mb
            if cfg.gpus is not None:
                options["gpu_indices"] = [int(i) for i in cfg.gpus.split(",")]
            result = queue.apply_file(
                cfg.file,
                agent=cfg.agent,
                retries=cfg.retries,
                priority=cfg.priority,
                key=cfg.key,
                broker=options,
                timeout=cfg.timeout,
            )
            _print(result)
            return 0 if result["status"] == "done" else 2
        elif cfg.file:
            _print(
                execute(
                    queue, json.loads(Path(cfg.file).read_text(encoding="utf-8-sig"))
                )
            )
        else:
            for line in sys.stdin:
                try:
                    _print(execute(queue, json.loads(line)))
                except Exception as exc:
                    _print(diagnostic(exc))
        return 0
    except KeyboardInterrupt:
        _print(
            dict(
                status="interrupted",
                action="restart broker to reconcile unfinished tasks",
            )
        )
        return 130
    except Exception as exc:
        _print(diagnostic(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
