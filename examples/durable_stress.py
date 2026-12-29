"""Local duplicate-submission load test. Run python -m examples.durable_stress."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

from os_render.durable import Queue


def producer(root, agent, count):
    queue = Queue(root)
    jobs = []
    for n in range(count):
        request = dict(
            scene={"objects": [{"id": "part", "box": [4, 3, 2]}]},
            outputs=["rgb"],
            size=[128, 96],
            exposure=(n % 16) / 16,
            memory_mb=256,
        )
        reply = queue.submit(request, agent=agent, key=f"frame-{n % 16}")
        jobs.append((reply["job"], reply["duplicate"]))
    return jobs


def exercise(root, count=96):
    queue = Queue(root)
    stop = Event()
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as service:
        foreground = service.submit(queue.run, workers=1, memory_mb=512, stop=stop)
        try:
            with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as clients:
                runs = [clients.submit(producer, root, agent, count) for agent in ("alpha", "beta")]
                submitted = [item for run in runs for item in run.result(timeout=90)]
            submit_seconds = perf_counter() - start
            jobs = {job for job, _ in submitted}
            results = [queue.wait(job, timeout=30) for job in jobs]
        finally:
            stop.set()
        totals = foreground.result(timeout=30)
    duplicates = sum(flag for _, flag in submitted)
    assert len(jobs) == len(submitted) - duplicates == 16
    assert totals == {"done": 16}
    assert all(item["status"] == "done" and item["attempt"] == 1 for item in results)
    folders = list((Path(root) / "results").iterdir())
    assert len(folders) == len(jobs)
    return dict(
        client_processes=2,
        renderer_processes=1,
        submissions=len(submitted),
        duplicates=duplicates,
        published=len(folders),
        attempts=sum(item["attempt"] for item in results),
        submit_seconds=round(submit_seconds, 4),
        total_seconds=round(perf_counter() - start, 4),
    )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(exercise(folder)))
