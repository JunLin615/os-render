"""Seekable, block-compressed frame labels, independent of the original store."""

import hashlib
import json
import operator
import zlib
from collections.abc import Sequence
from pathlib import Path

from .store import atomic_file, canonical

_BLOCK = 1024
_FILE = "objects.bin"
_FORMAT = "os-render/object-index/1"
_REFERENCE = "os-render/batch-index/1"
_TABLE = "objects.index"


def summarize(mesh):
    source = mesh["source"]
    return {
        k: source[k]
        for k in ("id", "instance", "design_id", "instance_path")
        if k in source
    }


def encode(count, get, check):
    offsets = [0]
    encoded = bytearray()
    for start in range(0, count, _BLOCK):
        check()
        chunk = get(start, start + _BLOCK)
        encoded.extend(zlib.compress(canonical(chunk), level=3))
        offsets.append(len(encoded))
    index = dict(
        format=_FORMAT,
        file=_FILE,
        block_rows=_BLOCK,
        count=count,
        offsets=offsets,
        sha256=hashlib.sha256(encoded).hexdigest(),
    )
    return index, encoded


def _encoded(meshes, check):
    data = getattr(meshes, "summary_index", None)
    if data is None:
        data = encode(
            len(meshes), lambda a, b: [summarize(m) for m in meshes[a:b]], check
        )
        if hasattr(meshes, "geometry_key"):
            meshes.summary_index = data
    return data


def write(folder, meshes, check):
    index, encoded = _encoded(meshes, check)
    (folder / _FILE).write_bytes(encoded)
    return index


def share(q, meshes, check):
    """One checksummed label table in the root of a stable batch."""
    if q.get("object_table") != "shared":
        return q
    root = Path(q["out"])
    check()
    index, encoded = _encoded(meshes, check)
    data = canonical(index)
    digest = hashlib.sha256(data).hexdigest()
    atomic_file(root / _FILE, lambda stream: stream.write(encoded))
    atomic_file(root / _TABLE, lambda stream: stream.write(data))
    if "_frame_proofs" in q:
        q["_frame_proofs"].update({_FILE: index["sha256"], _TABLE: digest})
    return {
        **q,
        "_label_ref": dict(
            format=_REFERENCE, file=_TABLE, sha256=digest, count=len(meshes)
        ),
    }


class Indexed(Sequence):
    """Verify compressed bytes once. Decode at most one block per lookup."""

    def __init__(self, folder, index):
        if (
            index["format"] != _FORMAT
            or index["file"] != _FILE
            or index["block_rows"] != _BLOCK
        ):
            raise ValueError("unsupported frame object index")
        n = index["count"]
        offsets = index["offsets"]
        path = Path(folder) / _FILE
        if (
            type(n) is not int
            or n <= 0
            or len(offsets) != (n + _BLOCK - 1) // _BLOCK + 1
            or offsets[0] != 0
            or any(
                type(a) is not int or type(b) is not int or a >= b
                for a, b in zip(offsets, offsets[1:])
            )
            or offsets[-1] != path.stat().st_size
        ):
            raise ValueError("invalid object index offsets")
        self._bytes = path.read_bytes()
        self.digest = hashlib.sha256(self._bytes).hexdigest()
        if self.digest != index["sha256"]:
            raise ValueError("object index checksum mismatch")
        self._n = n
        self._offsets = tuple(offsets)
        self._last = (-1, None)

    def __len__(self):
        return self._n

    def _block(self, i):
        key, data = self._last
        if i != key:
            begin, end = self._offsets[i : i + 2]
            try:
                data = json.loads(zlib.decompress(self._bytes[begin:end]))
            except zlib.error as exc:
                raise ValueError("invalid compressed object index") from exc
            if len(data) != min(_BLOCK, self._n - i * _BLOCK):
                raise ValueError("invalid object block length")
            self._last = (i, data)
        return data

    def __getitem__(self, item):
        if isinstance(item, slice):
            return [self[i] for i in range(*item.indices(self._n))]
        i = operator.index(item)
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(item)
        return self._block(i // _BLOCK)[i % _BLOCK]

    def __iter__(self):
        for i in range(len(self._offsets) - 1):
            yield from self._block(i)


def _resolve(folder, index):
    if index["format"] != _REFERENCE:
        return folder, index
    folder = folder.resolve()
    if not folder.name.isdecimal() or index["file"] != _TABLE:
        raise ValueError("invalid batch object index")
    folder = folder.parent
    raw = (folder / _TABLE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != index["sha256"]:
        raise ValueError("batch object index checksum mismatch")
    table = json.loads(raw)
    if table["count"] != index["count"]:
        raise ValueError("inconsistent batch object count")
    return folder, table


def estimate(folder, index):
    root, table = _resolve(folder, index)
    return (root / _FILE).stat().st_size + table["count"] * 88


def frame_objects(folder, meta=None):
    """Load a sequence of records for inline, indexed or shared tables."""
    from .replies import check_frame

    folder = Path(folder)
    check_frame(folder)
    if meta is None:
        meta = json.loads((folder / "frame.json").read_bytes())
    if "object_index" in meta:
        return Indexed(*_resolve(folder, meta["object_index"]))
    return meta["objects"]
