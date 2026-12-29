"""Bounded studio scheduling and durable tile progress, independent of Mitsuba."""

import time
from contextlib import nullcontext
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ._publication import build_id, digest, encode, lock
from .store import atomic_file


def tile_size(q, width, height):
    value = q.get("tile_size", [width, height])
    if type(value) is int:
        value = [value, value]
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(n) is not int or n < 1 for n in value)
    ):
        raise ValueError("tile_size must be positive or [width,height]")
    tw, th = min(width, value[0]), min(height, value[1])
    if ((width + tw - 1) // tw) * ((height + th - 1) // th) > 65536:
        raise ValueError("tile count exceeds 65536")
    return tw, th


def schedule(q, width, height, geometry, limit=None):
    """Use the full film projection with at most one GPU tile resident at a time."""
    tw, th = tile_size(q, width, height)
    spp = q.get("spp", 16)
    passes = q.get("passes", 1)
    if (
        any(type(k) is not int for k in (spp, passes))
        or not 1 <= passes <= spp <= 2**24
    ):
        raise ValueError("require integer 1 <= passes <= spp <= 16777216")
    cap = q.get("max_batch_samples", 4194304)
    every = q.get("checkpoint_every", 1)
    if type(every) is not int or every < 1:
        raise ValueError("checkpoint_every must be a positive integer")
    if type(q.get("ordered_samples", False)) is not bool:
        raise ValueError("ordered_samples must be a boolean")
    if q.get("ordered_samples"):
        # Each launch now contributes once per pixel. The running mean is
        # evaluated in pass order without an atomic many-to-one reduction.
        passes = spp
    if type(cap) is not int or not 1 <= cap <= 2**28:
        raise ValueError("max_batch_samples must be an integer in [1,268435456]")
    if limit is not None:
        available = (limit - geometry) * 1_000_000
        area = min(cap, available // 448)
        if area < 1:
            raise MemoryError("GPU memory budget cannot fit geometry and one tile")
        if tw * th > area:
            # Scale both axes. Rounding down leaves room for slim panoramas.
            scale = (area / (tw * th)) ** 0.5
            tw = max(1, min(area, int(tw * scale)))
            th = max(1, min(area // tw, int(th * scale)))
            tw, th = tile_size({"tile_size": [tw, th]}, width, height)
        pixels = tw * th
        batch = min((available - pixels * 256) // (192 * pixels), cap // pixels)
        passes = max(passes, (spp + batch - 1) // batch)
    tiles = ((height + th - 1) // th) * ((width + tw - 1) // tw)
    if tiles * passes > 2**32:
        raise ValueError("tile and pass combination exhausts seed range")
    return dict(
        tile_size=[tw, th],
        checkpoint_every=every,
        tiles=tiles,
        passes=passes,
        spp=spp,
        ordered_samples=passes == spp,
        gpu_estimate_mb=geometry
        + (tw * th * (256 + 192 * ((spp + passes - 1) // passes)) + 999999) // 1000000
        if limit is not None
        else None,
    )


class Progress:
    """Accumulate full-frame linear RGB using one atomic, checksummed record per tile."""

    def __init__(self, settings, camera, width, height, variant):
        plan = settings["_schedule"]
        self.plan = plan
        self.mean = np.zeros((height, width, 3), dtype=np.float32)
        self.passes = plan["passes"]
        self.spp = plan["spp"]
        self.seed = settings.get("seed", 0)
        self.tiles = []
        tw, th = plan["tile_size"]
        for y in range(0, height, th):
            for x in range(0, width, tw):
                self.tiles.append((x, y, min(tw, width - x), min(th, height - y)))
        self.done = [0] * len(self.tiles)
        self.next_update = 0.0
        self.completed = 0
        self.retained = 0
        self.root = None
        plan.update(
            resumed_tile_passes=0, written_tiles=0, invalid_tiles=0, checkpoint_id=None
        )
        root = settings.get("_checkpoint_dir", settings.get("checkpoint_dir"))
        if root is not None:
            if not isinstance(root, (str, Path)) or not str(root):
                raise ValueError("checkpoint_dir must be a directory")
            identity = dict(
                format="os-render/tile/1",
                build=build_id(),
                geometry=settings["_geometry_id"],
                camera=camera,
                size=[width, height],
                variant=variant,
                tile_size=[tw, th],
                passes=self.passes,
                spp=self.spp,
                seed=self.seed,
                depth=settings.get("max_depth", 16),
                preset=settings.get("preset", "product"),
                studio_rig=settings.get("studio_rig"),
                smooth_angle=settings.get("smooth_angle", 0),
            )
            self.key = plan["checkpoint_id"] = digest(encode(identity))
            self.root = Path(root) / self.key
            self.root.mkdir(exist_ok=True, parents=True)

    def exclusive(self):
        if self.root is not None:
            return lock(self.root / ".lock", wait=True)
        return nullcontext()

    def _pixels(self, i):
        x, y, w, h = self.tiles[i]
        return self.mean[y : y + h, x : x + w]

    def _path(self, i):
        return self.root / f"{i:05d}.npz"

    def samples(self, passes):
        return passes * (self.spp // self.passes) + min(passes, self.spp % self.passes)

    def restore(self, check):
        if self.root is None:
            return
        for i in range(len(self.tiles)):
            check()
            path = self._path(i)
            if not path.exists():
                continue
            pixels = self._pixels(i)
            try:
                with np.load(path, allow_pickle=False) as record:
                    info = record["info"]
                    k = int(info[1])
                    data = record["linear"]
                    if (
                        str(record["key"]) != self.key
                        or info.dtype != np.int64
                        or not 1 <= k <= self.passes
                        or info.tolist() != [i, k, self.samples(k), *self.tiles[i]]
                        or data.shape != pixels.shape
                        or data.dtype != np.float32
                        or not np.isfinite(data).all()
                    ):
                        raise ValueError("invalid tile checkpoint")
                pixels[:] = data
                self.done[i] = k
                self.plan["resumed_tile_passes"] += k
            except (ValueError, EOFError, KeyError, IndexError, TypeError, BadZipFile):
                self.plan["invalid_tiles"] += 1
        self.restored = self.done.copy()
        self.completed = self.retained = self.plan["resumed_tile_passes"]
        self._report()

    def _report(self):
        now = time.monotonic()
        total = self.passes * len(self.tiles)
        if now < self.next_update and self.completed < total:
            return
        self.next_update = now + 0.35
        summary = dict(
            checkpoint_id=self.key,
            completed=self.completed,
            retained=self.retained,
            total=total,
            updated=time.time(),
            resumed=self.plan["resumed_tile_passes"],
        )
        try:
            atomic_file(
                self.root / "progress.json",
                lambda f: f.write(encode(summary).encode("ascii")),
            )
        except PermissionError:
            # On Windows a simultaneous status reader may briefly hold this hint.
            # Tile records remain authoritative.
            pass

    def advance(self, i, k, value):
        pixels = self._pixels(i)
        if value.shape != pixels.shape or not np.isfinite(value).all():
            raise RuntimeError("invalid radiance tile")
        total = self.samples(k)
        pixels += (value - pixels) * ((total - self.samples(k - 1)) / total)
        if not np.isfinite(pixels).all():
            raise RuntimeError("nonfinite tile")
        every = self.plan["checkpoint_every"]
        if self.root is not None and (k == self.passes or k % every == 0):
            info = np.asarray([i, k, total, *self.tiles[i]], np.int64)
            atomic_file(
                self._path(i),
                lambda f: np.savez(f, key=self.key, info=info, linear=pixels),
            )
            self.plan["written_tiles"] += 1
            self.retained += k - max(self.restored[i], ((k - 1) // every) * every)
        self.done[i] = k
        if self.root is not None:
            self.completed += 1
            self._report()
