"""Content-bound timeline snapshots with a shared base and ordered edits."""

import hashlib
import json
import zlib
from dataclasses import dataclass
from pathlib import Path

REFERENCE = "os-render/frame-ref/1"
_ARCHIVE = "os-render/timeline/1"
_NAME = "timeline.bin"


@dataclass(frozen=True)
class Motion:
    """Collapsible pose-only edits on an immutable, potentially prepared base."""

    handle: dict
    patch: dict


def save(session, q):
    from .store import atomic_file, canonical

    if session.scene_id is not None:
        base = {"store": str(session.store_root), "scene_id": session.scene_id}
    else:
        base = session.scene
    edits = []
    for step in q["timeline"]:
        if any(k.startswith("_") for k in step) or set(step) & {
            "scene",
            "views",
            "timeline",
            "out",
            "op",
            "timeline_frame",
        }:
            raise ValueError("delta timeline requires one scene and ordered patches")
        edits.append(step.get("patch", {}))
    raw = canonical(dict(schema=_ARCHIVE, base=base, patches=edits))
    payload = zlib.compress(raw, level=1)
    atomic_file(Path(q["out"]) / _NAME, lambda stream: stream.write(payload))
    return hashlib.sha256(payload).hexdigest()


def reference(digest, frame):
    return {"schema": REFERENCE, "frame": frame, "sha256": digest}


def read(path, ref, *, defer_motion):
    """Resolve a frame relative to its archive. No path comes from the reference."""
    from .scene import patch_object
    from .store import is_handle
    from .store import read as read_store

    index = ref["frame"]
    if type(index) is not int or index < 0 or path.parent.name != str(index):
        raise ValueError("invalid timeline frame number")
    payload = (path.parent.parent / _NAME).read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError("timeline checksum mismatch")
    data = json.loads(zlib.decompress(payload))
    if data["schema"] != _ARCHIVE or index >= len(data["patches"]):
        raise ValueError("invalid timeline archive")
    base = data["base"]
    steps = data["patches"][: index + 1]
    if (
        defer_motion
        and is_handle(base)
        and all(
            not set(change) - {"matrix", "translate"}
            for patch in steps
            for change in patch.values()
        )
    ):
        combined = {}
        for patch in steps:
            for name, change in patch.items():
                combined.setdefault(name, {}).update(change)
        return Motion(base, combined)
    scene = read_store(base) if is_handle(base) else base
    if not any(steps):
        return scene
    if "observation_id" in scene:
        raise ValueError("reload original observation at new pose")
    objects = scene["objects"]
    slots = {obj["id"]: i for i, obj in enumerate(objects)}
    assets = scene.get("assets", {})
    for patch in steps:
        for key, change in patch.items():
            if key not in slots or "id" in change:
                raise ValueError("timeline patch requires existing immutable ids")
            i = slots[key]
            objects[i] = patch_object(objects[i], change, assets)
    return scene
