"""Byte-compatible geometry fingerprints for ordinary and packed instances."""

import hashlib
import json
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1024)
def _header(shape, dtype):
    return str((shape, dtype)).encode()


def update(leaf, source, vertices, triangles):
    keys = ("triangle_faces", "instance", "instance_path", "design_id")
    if "material" not in source and not any(k in source for k in keys):
        # The exact default JSON representation used by geometry schemes 1
        # and 2, including ASCII escaping and the standard separator spaces.
        label = json.encoder.encode_basestring_ascii(source["id"])
        metadata = "[" + label + ", {}, [null, null, null, null]]"
    else:
        metadata = json.dumps(
            [source["id"], source.get("material", {}), [source.get(k) for k in keys]],
            sort_keys=True,
        )
    leaf.update(metadata.encode())
    for array in (vertices, triangles):
        leaf.update(_header(array.shape, array.dtype))
        leaf.update(np.ascontiguousarray(array))
    return leaf


def leaf_digest(mesh):
    """One geometry/2 leaf. Mapped descriptors already contain the digest."""
    if "_digest" in mesh:
        return mesh["_digest"]
    leaf = hashlib.sha256()
    update(leaf, mesh["source"], mesh["vertices"], mesh["triangles"])
    mesh["_digest"] = leaf.digest()
    return mesh["_digest"]
