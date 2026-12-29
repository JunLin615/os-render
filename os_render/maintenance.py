"""Explicit, bounded housekeeping for derived packs in a trusted local store."""

import os
import time
from pathlib import Path

from . import catalog, prepared, store
from ._publication import LockBusy, _no_links, lock


def _regular(path):
    _no_links(path)
    if not path.is_file():
        raise ValueError("expected ordinary cache file")
    return store._stamp(path)


def _group(pack):
    """Recognize generated files by name, file type, keyed header and extent."""
    key = bytes.fromhex(pack.stem)
    guard = pack.with_suffix(".lock")
    if _regular(guard)[0]:
        raise ValueError("invalid pack lock")
    stamp = _regular(pack)
    with pack.open("rb") as stream:
        header = stream.read(prepared._HEADER.size)
    if len(header) != prepared._HEADER.size:
        raise ValueError("invalid pack")
    magic, stored, _, n, nv, nt = prepared._HEADER.unpack(header)
    expected = len(header) + (prepared._LAYOUT.itemsize + 32) * n + 24 * (nv + nt)
    if (
        magic not in (b"OSRPACK1", prepared._MAGIC)
        or stored != key
        or min(n, nv, nt) < 1
        or stamp[0] != expected
    ):
        raise ValueError("unrecognized pack")
    group = {pack: stamp}
    rows = pack.with_suffix(".rows")
    if os.path.lexists(rows):
        mark = _regular(rows)
        with rows.open("rb") as stream:
            header = stream.read(catalog._HEADER.size)
        if len(header) != catalog._HEADER.size:
            raise ValueError("incomplete row index")
        magic, stored, _, count, length = catalog._HEADER.unpack(header)
        if (
            magic != catalog._MAGIC
            or stored != key
            or count != n
            or n < 4096
            or not length
            or mark[0] <= len(header) + 10 * (n + 1) + length
        ):
            raise ValueError("unrecognized row index")
        group[rows] = mark
    return group


def prune(root, *, dry_run=True, budget_mb=0, min_age_seconds=604800, keep=None):
    """Prune only recognizable, incompatible prepared packs, oldest writes first."""
    if type(dry_run) is not bool or any(
        type(value) is not int or value < 0 for value in (budget_mb, min_age_seconds)
    ):
        raise ValueError(
            "expected boolean dry_run and nonnegative integer budget_mb and min_age_seconds"
        )
    if keep is None:
        keep = []
    if not isinstance(keep, list) or not all(
        isinstance(k, str) and store._HEX.fullmatch(k) for k in keep
    ):
        raise ValueError("keep requires a list of prepared cache_key strings")
    base = Path(root).absolute()
    if not base.name or str(base).startswith(("//", "\\\\")):
        raise ValueError("expected dedicated local store")
    _no_links(base)
    base = base.resolve(strict=True)
    for folder in [base / "scenes", base / "prepared"]:
        if os.path.lexists(folder):
            _no_links(folder)
            if not folder.is_dir():
                raise ValueError("expected scene store directories")
    cutoff = time.time_ns() - min_age_seconds * 1_000_000_000
    # List packs before manifests. A new scene must be committed first.
    packs = list((base / "prepared").glob("*.pack"))
    active = set()
    for file in (base / "scenes").glob("*.json"):
        if store._HEX.fullmatch(file.stem):
            _regular(file)
            active.add(prepared._location(base, file.stem)[0].stem)
    if not active:
        raise ValueError("expected published scene store")
    retained = active.union(keep)
    total = eligible = protected = ignored = selected = removed = busy = count = 0
    candidates = []
    for pack in packs:
        try:
            if pack.suffix != ".pack" or not store._HEX.fullmatch(pack.stem):
                raise ValueError("invalid pack name")
            group = _group(pack)
        except (OSError, ValueError):
            ignored += 1
            continue
        size = sum(stamp[0] for stamp in group.values())
        newest = max(stamp[1] for stamp in group.values())
        total += size
        if pack.stem in retained or newest > cutoff:
            protected += size
        else:
            eligible += size
            candidates.append((newest, pack, size, group))
    target = budget_mb * 1_000_000
    for _, pack, size, group in sorted(candidates):
        if total - (selected if dry_run else removed) <= target:
            break
        try:
            with lock(pack.with_suffix(".lock")):
                if _group(pack) != group:
                    busy += 1
                    continue
                selected += size
                count += 1
                if not dry_run:
                    # Leave a valid pack if removing its optional table fails.
                    for path, stamp in reversed(group.items()):
                        path.unlink()
                        removed += stamp[0]
                    store._sync_parent(pack.parent)
        except (LockBusy, OSError, ValueError):
            busy += 1
    after = total - (selected if dry_run else removed)
    return dict(
        dry_run=dry_run,
        codec_id=prepared.codec_id(),
        budget_mb=budget_mb,
        min_age_seconds=min_age_seconds,
        recognized_bytes=total,
        protected_bytes=protected,
        eligible_bytes=eligible,
        selected_packs=count,
        selected_bytes=selected,
        removed_bytes=removed,
        projected_bytes=after,
        within_budget=after <= target,
        busy_or_changed=busy,
        ignored_packs=ignored,
    )
