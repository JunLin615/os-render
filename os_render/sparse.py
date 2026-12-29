"""Immutable sparse overrides for packed vertex and spatial index lookups."""

from dataclasses import dataclass

import numpy as np


def gather(base, indices, keys, updates):
    """Internal, nonnegative NumPy integer indices. Keys are sorted and unique."""
    out = base[indices]
    # Most remote probes only touch unchanged pages.
    possible = (indices >= keys[0]) & (indices <= keys[-1])
    if possible.any():
        ids = indices[possible]
        offsets = keys.searchsorted(ids)
        equal = keys[offsets] == ids
        possible[possible] = equal
        out[possible] = updates[offsets[equal]]
    return out


@dataclass(frozen=True)
class Rows:
    base: np.ndarray
    ids: np.ndarray
    values: np.ndarray

    def __len__(self):
        return len(self.base)

    def __getitem__(self, key):
        return gather(self.base, key, self.ids, self.values)


def replace(original, ids, values):
    """Replace sorted rows. Never chain overrides or modify shared memory."""
    if isinstance(original, Rows):
        keys = np.union1d(original.ids, ids)
        data = np.empty((len(keys), *values.shape[1:]), dtype=values.dtype)
        data[keys.searchsorted(original.ids)] = original.values
        data[keys.searchsorted(ids)] = values
        ids, values = keys, data
        original = original.base
    if len(original) < 4096 or len(ids) > 4096 or len(ids) * 8 > len(original):
        # A dense snapshot is cheaper on short or heavily edited layers.
        out = original.copy()
        out[ids] = values
        out.flags.writeable = False
        return out
    ids.flags.writeable = values.flags.writeable = False
    return Rows(original, ids, values)
