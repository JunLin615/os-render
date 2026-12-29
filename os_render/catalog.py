"""Derived source-row offsets for large arrays of a single translated asset.

The canonical scene stays authoritative. The optional index maps rows into the
verified manifest, without deserializing a Python tree for every instance.
"""

import hashlib
import json
import operator
import re
import struct
from collections.abc import Sequence

import numpy as np

_MAGIC = b"OSRROWS2"
_HEADER = struct.Struct("<8s32s32sQQ")
_FIELDS = {"asset", "translate", "id", "class_id"}
_START = b'"objects":[{"asset":'
_NEXT = re.compile(rb'},\{"asset":')


class Objects(Sequence):
    """Copy-on-write edits over immutable JSON rows. Only simple assets qualify."""

    def __init__(self, raw, offsets, classes, names, lookup):
        self.raw = raw
        self.offsets = offsets
        self.classes = classes
        self.names = names
        self.lookup = lookup
        self.edits = {}

    def copy(self):
        clone = Objects(self.raw, self.offsets, self.classes, self.names, self.lookup)
        clone.edits = self.edits.copy()
        return clone

    def __deepcopy__(self, memo):
        from copy import deepcopy

        return [deepcopy(row, memo) for row in self]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        i = operator.index(key)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        if i in self.edits:
            return self.edits[i]
        start, end = self.offsets[i : i + 2]
        return json.loads(self.raw[int(start) : int(end) - 1].tobytes())

    def __setitem__(self, i, value):
        self.edits[i] = value


def write(path, key, manifest, objects, check):
    from .store import atomic_file, canonical

    n = len(objects)
    if n < 4096:
        return False
    asset = objects[0].get("asset")
    if not isinstance(asset, str):
        return False
    classes = np.zeros(n + 1, dtype="<u2")
    names = []
    for i, item in enumerate(objects):
        if i % 16384 == 0:
            check()
        category = item.get("class_id", 0)
        if (
            item.get("asset") != asset
            or not _FIELDS.issuperset(item)
            or type(category) is not int
            or not 0 <= category <= 65535
        ):
            return False
        classes[i + 1] = category
        names.append(item["id"])
    # The input is the store's canonical JSON. The first sorted key is asset.
    # Embedded strings cannot contain an unescaped double quote. Decline
    # unconventional envelopes and fall back to regular scene loading.
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.stem:
        raise ValueError("shared scene manifest checksum mismatch")
    if raw.count(_START) != 1:
        return False
    start = raw.index(_START) + len(b'"objects":[')
    last = canonical(objects[-1])
    pos = raw.rfind(last)
    end = pos + len(last)
    if pos < start or raw[end : end + 1] != b"]":
        return False
    try:
        envelope = json.loads(raw[:start] + raw[end:])
        if envelope["scene"]["objects"] != []:
            return False
    except (ValueError, KeyError, TypeError):
        return False
    offsets = np.empty(n + 1, dtype="<u8")
    offsets[0], offsets[-1] = start, end + 1
    cuts = np.fromiter(
        (m.start() + 2 for m in _NEXT.finditer(raw, start, end)), dtype="<u8"
    )
    if len(cuts) != n - 1:
        return False
    offsets[1:-1] = cuts
    check()
    from .object_index import encode

    lookup, compressed = encode(
        n, lambda a, b: [{"id": name} for name in names[a:b]], check
    )
    labels = canonical(dict(names=names, lookup=lookup))
    length = len(labels)
    h = hashlib.sha256(key + struct.pack("<QQ", n, length))
    for block in (offsets, classes, compressed, labels):
        h.update(block)

    def emit(f):
        f.write(_HEADER.pack(_MAGIC, key, h.digest(), n, length))
        for block in (offsets, classes, compressed, labels):
            check()
            f.write(block)

    atomic_file(path, emit)
    return True


def open_scene(root, sid, manifest, *, header_only):
    """Return a verified thin envelope, or None to use the ordinary reader."""
    from .prepared import _location

    pack, key = _location(root, sid)
    path = pack.with_suffix(".rows")
    if not path.is_file() or not pack.is_file():
        return None
    try:
        table = np.memmap(path, dtype=np.uint8, mode="r")
        magic, stored, checksum, n, length = _HEADER.unpack(table[: _HEADER.size])
        payload = table[_HEADER.size :]
        if (
            magic != _MAGIC
            or key != stored
            or n < 4096
            or len(payload) <= 10 * (n + 1) + length
            or not length
        ):
            return None
        h = hashlib.sha256(key + struct.pack("<QQ", n, length))
        h.update(payload)
        if h.digest() != checksum:
            return None
        offsets = np.asarray(payload[: 8 * (n + 1)]).view("<u8")
        if np.any(offsets[1:] <= offsets[:-1]):
            return None
        raw = np.memmap(manifest, dtype=np.uint8, mode="r")
        if hashlib.sha256(raw).hexdigest() != sid:
            return None
        start, end = int(offsets[0]), int(offsets[-1]) - 1
        if not 0 < start < end < len(raw):
            return None
        envelope = json.loads(raw[:start].tobytes() + raw[end:].tobytes())
        if envelope["scene"]["objects"] != []:
            return None
        if not header_only:
            info = json.loads(payload[-length:].tobytes())
            names = info["names"]
            lookup = info["lookup"], payload[10 * (n + 1) : -length]
            if len(names) != n:
                return None
            classes = np.asarray(payload[8 * (n + 1) : 10 * (n + 1)]).view("<u2")
            envelope["scene"]["objects"] = Objects(raw, offsets, classes, names, lookup)
        return envelope
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return None
