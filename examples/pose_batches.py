"""Compile independent render requests into durable timelines without leaking poses.

Only the Python standard library is needed. Input is an apply_many message on
stdin, optionally with a reset table for transforms on the original scene.
"""

import argparse
import json
import sys


def _pose(patch):
    if not isinstance(patch, dict):
        return False
    return all(
        isinstance(key, str)
        and isinstance(obj, dict)
        and bool(obj)
        and not set(obj) - {"translate", "matrix"}
        for key, obj in patch.items()
    )


def _base(request):
    """Only coalesce requests sharing a resource envelope and an immutable source."""
    handle = request.get("scene")
    if (
        request.get("op", "render") != "render"
        or request.get("mode", "solid") != "solid"
        or request.get("object_table", "auto") != "auto"
        or not isinstance(handle, dict)
        or set(handle) != {"store", "scene_id"}
        or set(request)
        & {
            "out",
            "views",
            "timeline",
            "timeline_frame",
            "snapshot_storage",
            "cancel",
            "checkpoint_dir",
        }
        or not _pose(request.get("patch", {}))
    ):
        return None
    return {k: v for k, v in request.items() if k not in {"patch", "seed", "camera"}}


def _step(request, prev, reset):
    patch = request.get("patch", {})
    delta = {key: dict(fields) for key, fields in patch.items()}
    # Missing values in an independent request refer to the immutable base.
    # Never guess a pose or let the last timeline update persist implicitly.
    for key, fields in prev.items():
        for attr in fields:
            if attr not in patch.get(key, {}):
                if attr not in reset.get(key, {}):
                    return None
                delta.setdefault(key, {})[attr] = reset[key][attr]
    step = {k: request[k] for k in ("camera", "seed") if k in request}
    if delta:
        step["patch"] = delta
    return step


def plan(requests, *, group_size=64, reset=None):
    """Return (queue requests, [(job offset, optional frame offset), ...]).

    A group is a single queue job with one timeout and cancellation boundary.
    Input order is preserved. Missing resets create a safe group boundary.
    """
    if type(group_size) is not int or not 1 <= group_size <= 512:
        raise ValueError("group_size must be in 1..512")
    if (
        not isinstance(requests, list)
        or not requests
        or not all(isinstance(r, dict) for r in requests)
    ):
        raise ValueError("expected nonempty list of requests")
    reset = {} if reset is None else reset
    if not _pose(reset):
        raise ValueError(
            "reset must map IDs to original translate and/or matrix fields"
        )
    handles = {
        json.dumps(r["scene"], sort_keys=True) for r in requests if _base(r) is not None
    }
    if reset and len(handles) > 1:
        raise ValueError("a reset table can only refer to one scene")
    jobs = []
    offsets = []
    start = 0
    while start < len(requests):
        first = requests[start]
        base = _base(first)
        frames = []
        previous = {}
        if base is not None and group_size > 1:
            fingerprint = json.dumps(base, allow_nan=False, sort_keys=True)
            for i in range(start, min(start + group_size, len(requests))):
                r = requests[i]
                if (
                    i != start
                    and json.dumps(_base(r), allow_nan=False, sort_keys=True)
                    != fingerprint
                ):
                    break
                step = _step(r, previous, reset)
                if step is None:
                    break
                frames.append(step)
                previous = r.get("patch", {})
        slot = len(jobs)
        if len(frames) < 2:
            offsets.append((slot, None))
            jobs.append(first)
            start += 1
        else:
            group = dict(
                base, timeline=frames, object_table="shared", snapshot_storage="delta"
            )
            group.setdefault("context_bytes", 4096)
            offsets.extend((slot, j) for j in range(len(frames)))
            jobs.append(group)
            start += len(frames)
    if len(jobs) > 256:
        raise ValueError("more than 256 jobs after grouping, split the input")
    return jobs, offsets


def compile_message(message):
    if not isinstance(message, dict) or message.get("op") not in (
        "apply_many",
        "submit_many",
    ):
        raise ValueError("expected an apply_many or submit_many message")
    if "keys" in message:
        raise ValueError("independent keys require independent jobs")
    control = dict(message)
    control["requests"], offsets = plan(
        control["requests"],
        group_size=control.pop("group_size", 64),
        reset=control.pop("reset", None),
    )
    return dict(status="ok", control=control, positions=offsets)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    # Binary JSON input accepts UTF-8 with or without a BOM in a Windows pipe.
    # Do not let the host ANSI code page rewrite identifiers or store paths.
    try:
        print(
            json.dumps(
                compile_message(json.load(sys.stdin.buffer)),
                allow_nan=False,
                separators=(",", ":"),
            )
        )
    except (KeyError, TypeError, ValueError) as error:
        print(
            json.dumps(
                dict(
                    status="error",
                    code="POSE_BATCH",
                    message=str(error),
                    action="check the request, reset table and batch limits",
                )
            )
        )
        sys.exit(2)
