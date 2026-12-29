"""Bounded CPU projection of line segments. No triangle or tube expansion."""
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from . import gpu_gate
from .scene import VIEWS, fit, unit

_FIELDS = ("segments_mm", "colors", "intensity", "wavelength_nm")
_OUTPUTS = ("source.npy", "segment.npy", "count.npy", "front_count.npy", "parameter.npy",
            "depth.npy", "linear.npy", "mask.npy", "rgb.png", "paths.json")
_NOTICE = "Projected display samples only. Not CAD or optical propagation measurements."
_SCHEMA = "os-render/paths/1"
_PLANES = ("segment", "count", "front_count", "parameter", "depth")
_STRIDE = 16384
# The 100k cold benchmark is dominated by CUDA context setup and transfers.
_AUTO_MIN = 262144


def _digest(data, start):
    check = sha256()
    for name in _PLANES:
        check.update(data[name].reshape(-1)[start:start + _STRIDE])
    return check.hexdigest()


def _array(value, key):
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.suffix.lower() != ".npy":
            raise ValueError(f"{key} requires a .npy file")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        if isinstance(value, (list, tuple)) and len(value) > 8192:
            raise ValueError("use .npy or a NumPy array above 8192 rows")
        a = np.asarray(value)
    if not isinstance(a, np.ndarray) or a.dtype.kind not in "fiu" or a.dtype.itemsize > 8:
        raise ValueError(f"{key} requires real numeric arrays of at most 64 bits")
    return a


def _inputs(q):
    arrays = {k: _array(q[k], k) for k in _FIELDS if k in q}
    a = arrays.get("segments_mm")
    if a is None or a.ndim != 3 or a.shape[1:] != (2, 3) or not 1 <= len(a) <= 1_000_000:
        raise ValueError("segments_mm requires shape (N,2,3), 1 <= N <= 1000000")
    n = len(a)
    for key, shape in (("colors", (n, 3)), ("intensity", (n,)), ("wavelength_nm", (n,))):
        if key in arrays and arrays[key].shape not in (shape, shape[1:]):
            raise ValueError(f"{key} requires shape {shape} or {shape[1:]}")
    records = q.get("records")
    if records is not None and (not isinstance(records, list) or len(records) != n or n > 8192):
        raise ValueError("records must have one item per row, at most 8192")
    if not isinstance(q.get("source", {}), dict):
        raise ValueError("source must be an object")
    if len(json.dumps([records, q.get("source")], allow_nan=False)) > 2_000_000:
        raise ValueError("source and records exceed 2 MB")
    return arrays


def _palette(wavelength):
    # Qualitative wavelength key. Out-of-range values use neutral grey.
    nm = [380, 440, 490, 530, 580, 630, 780]
    colors = [[.42, 0, .7], [.07, .14, 1.], [0, .72, 1.], [.05, 1., .14],
              [1., .88, 0], [1., .09, .01], [.46, .01, .02]]
    return np.stack([np.interp(wavelength, nm, channel, left=.45, right=.45)
                     for channel in zip(*colors)], axis=1)


def _snapshot(folder, arrays, block, check):
    """Stream immutable little-endian rows, with independently verifiable source blocks."""
    n = len(arrays["segments_mm"])
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    hashes = []
    with (folder / "source.npy").open("wb") as f:
        np.lib.format.write_array_header_2_0(
            f, dict(descr="<f8", fortran_order=False, shape=(n, 11))
        )
        offset = f.tell()
        for start in range(0, n, block):
            check()
            end = min(start + block, n)
            table = np.empty((end - start, 11), dtype="<f8")
            table[:, :6] = arrays["segments_mm"][start:end].reshape(-1, 6)
            points = table[:, :6].reshape(-1, 2, 3)
            lo = np.minimum(lo, points.min(axis=(0, 1)))
            hi = np.maximum(hi, points.max(axis=(0, 1)))
            for key, col, default in (("intensity", 9, 1), ("wavelength_nm", 10, 0)):
                value = arrays.get(key)
                table[:, col] = default if value is None else value if value.ndim == 0 else value[start:end]
            colors = arrays.get("colors")
            if colors is not None:
                table[:, 6:9] = colors if colors.ndim == 1 else colors[start:end]
            elif "wavelength_nm" in arrays:
                table[:, 6:9] = _palette(table[:, 10])
            else:
                table[:, 6:9] = [0.11, .66, 1.]
            if not np.isfinite(table).all() or (table[:, 6:] < 0).any():
                raise ValueError("require finite endpoints and nonnegative finite colors and intensity")
            if "wavelength_nm" in arrays and (table[:, 10] <= 0).any():
                raise ValueError("wavelength_nm must be positive")
            hashes.append(sha256(table).hexdigest())
            f.write(memoryview(table))
    return lo, hi, offset, hashes


def _clip(rows, c, w, h, near):
    """Clip the original parameter in camera space before perspective division."""
    eye = np.asarray(c["eye"])
    axis = np.subtract(c["target"], eye)
    z = unit(axis)
    x = unit(np.cross(z, c["up"]))
    v = (rows[:, :6].reshape(-1, 2, 3) - eye) @ np.array([x, -np.cross(x, z), z]).T
    d = np.linalg.norm(axis)
    lo, hi = np.zeros(len(v)), np.ones(len(v))

    def plane(f):
        a, b = f.T
        outside = (a < 0) & (b < 0)
        hi[outside] = -1
        crossing = (a < 0) != (b < 0)
        t = np.divide(a, a - b, where=crossing, out=np.zeros(len(a)))
        np.maximum(lo, t, where=crossing & (a < 0), out=lo)
        np.minimum(hi, t, where=crossing & (b < 0), out=hi)

    plane(v[:, :, 2] - near)
    half = c["span"] / 2
    if c["perspective"]:
        half = half * v[:, :, 2] / d
    for dim, extent in ((0, half * w / h), (1, half)):
        plane(extent + v[:, :, dim])
        plane(extent - v[:, :, dim])
    keep = np.flatnonzero(hi >= lo)
    v = v[keep]
    interval = np.stack([lo[keep], hi[keep]], axis=1)
    v = v[:, :1] + (v[:, 1:] - v[:, :1]) * interval[:, :, None]
    v[:, :, 2] = np.maximum(v[:, :, 2], near)
    v[:, :, :2] *= h / c["span"]
    if c["perspective"]:
        v[:, :, :2] *= d / v[:, :, 2:]
    v[:, :, :2] += [w / 2, h / 2]
    np.clip(v[:, :, :2], [0., 0.], [w, h], out=v[:, :, :2])
    if not np.isfinite(v).all():
        raise ValueError("nonfinite projection")
    return v, interval, keep


def _cells(v, interval, keep, w, h, batch, perspective, check, pixel=None):
    """One major-axis strip crosses at most two cells with positive projected length."""
    vertical = abs(v[:, 1, 1] - v[:, 0, 1]) > abs(v[:, 1, 0] - v[:, 0, 0])
    v[vertical, :, :2] = v[vertical, :, 1::-1]
    flip = v[:, 1, 0] < v[:, 0, 0]
    v[flip] = v[flip, ::-1]
    interval[flip] = interval[flip, ::-1]
    x, y, z = v[:, 0].T
    dx, dy, dz = (v[:, 1] - v[:, 0]).T
    first = np.minimum(x.astype(np.int64), np.where(vertical, h, w) - 1)
    count = np.maximum(1, np.ceil(v[:, 1, 0]).astype(np.int64) - first)
    if pixel is not None:
        # Select just one major-axis strip for a requested pixel. Depth-tested
        # contributors are a prefix of all hits sorted by (depth, original row).
        chosen = np.where(vertical, pixel[1], pixel[0])
        count = ((chosen >= first) & (chosen < first + count)).astype(np.int64)
        first = chosen
    ends = np.concatenate(([0], count.cumsum()))
    for start in range(0, ends[-1], batch):
        check()
        end = min(start + batch, ends[-1])
        left = ends.searchsorted(start, side="right") - 1
        right = ends.searchsorted(end)
        lengths = np.diff(np.clip(ends[left:right+1], start, end))
        i = np.repeat(np.arange(left, right), lengths)
        column = first[i] + np.arange(start, end) - ends[i]
        diff = column - x[i]
        inv = np.divide(1., dx[i], out=np.zeros(len(i)), where=dx[i] > 0)
        a = np.maximum(0., diff * inv)
        b = np.minimum(1., (diff + 1.) * inv)
        point = dx[i] == 0
        a[point] = b[point] = (dz[i[point]] < 0).astype(float)
        u, t = y[i] + dy[i] * a, y[i] + dy[i] * b
        limit = np.where(vertical[i], w, h) - 1
        low = np.minimum(np.maximum(0., np.minimum(u, t)).astype(np.int64), limit)
        high = np.minimum(np.ceil(np.maximum(u, t)).astype(np.int64) - 1, limit)
        extra = np.flatnonzero(high > low)
        sample = (a + b) * .5
        if len(extra):
            k = i[extra]
            edge = ((low[extra] + 1 - y[k]) / dy[k]).clip(a[extra], b[extra])
            sample[extra] = (edge + np.where(dy[k] > 0, a[extra], b[extra])) * .5
            other = (edge + np.where(dy[k] > 0, b[extra], a[extra])) * .5
            sample = np.concatenate((sample, other))
            i = np.concatenate((i, k))
            column = np.concatenate((column, column[extra]))
            low = np.concatenate((low, high[extra]))
        pix = np.where(vertical[i], column * w + low, low * w + column)
        if perspective:
            sample *= z[i] / ((1 - sample) * v[i, 1, 2] + sample * z[i])
        param = interval[i, 0] * (1 - sample) + interval[i, 1] * sample
        yield pix, keep[i], param, z[i] + sample * dz[i]


class _Image:
    def __init__(self, w, h, blend, base):
        self.w, self.h = w, h
        self.blend, self.base = blend, base
        n = w * h
        self.segment = np.full(n, -1, np.int32)
        self.count = np.zeros(n, np.uint32)
        self.front_count = np.zeros(n, np.uint32)
        self.parameter = np.full(n, np.nan)
        self.depth = np.full(n, np.inf)
        self.linear = np.zeros((n, 3))
        self.occluded = 0

    def add(self, pix, rows, offset, index, param, depth):
        if self.base is not None:
            surface = self.base[pix]
            show = np.isnan(surface) | (depth <= surface)
            self.occluded += len(show) - np.count_nonzero(show)
            pix, index, param, depth = (a[show] for a in (pix, index, param, depth))
        if len(pix):
            self._accumulate(pix, rows, offset, index, param, depth)

    def _accumulate(self, pix, rows, offset, index, param, depth):
        np.add.at(self.count, pix, 1)
        if self.blend == "additive":
            for channel in range(3):
                np.add.at(self.linear[:, channel], pix, rows[index, 6 + channel])
        reduced = pix[depth < self.depth[pix]]
        self.front_count[reduced] = 0
        self.segment[reduced] = np.iinfo(np.int32).max
        np.minimum.at(self.depth, pix, depth)
        best = depth == self.depth[pix]
        p, ids = pix[best], index[best]
        np.add.at(self.front_count, p, 1)
        np.minimum.at(self.segment, p, ids + offset)
        choose = self.segment[p] == ids + offset
        p = p[choose]
        self.parameter[p] = param[best][choose]
        if self.blend == "opaque":
            self.linear[p] = rows[ids[choose], 6:9]

    def write(self, folder, q, check):
        mask = self.count > 0
        self.depth[~mask] = np.nan
        self.hashes = [_digest(vars(self), start) for start in range(0, len(mask), _STRIDE)]
        for key in (*_PLANES, "linear", "mask"):
            check()
            a = mask if key == "mask" else getattr(self, key)
            np.save(folder / key, a.reshape(self.h, self.w, *a.shape[1:]))
        bg = np.asarray(q.get("background", [.004, .009, .018]), dtype=float)
        if bg.shape != (3,) or not np.isfinite(bg).all() or min(bg) < 0:
            raise ValueError("invalid linear RGB background")
        overlay = None
        if q.get("overlay"):
            with Image.open(Path(q["depth_frame"]) / "rgb.png") as image:
                if image.size != (self.w, self.h):
                    raise ValueError("RGB and depth dimensions disagree")
                overlay = np.array(image.convert("RGB")).reshape(-1, 3)
        pixels = np.empty((len(mask), 3), np.uint8)
        for i in range(0, len(mask), 32768):
            check()
            sl = slice(i, i + 32768)
            if overlay is not None:
                value = overlay[sl] / 255.
                bg = np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055)**2.4)
            rgb = self.linear[sl] * 2.**q.get("exposure", 0)
            if self.blend == "additive":
                rgb += bg
            else:
                rgb = np.where(mask[sl, None], rgb, bg)
            rgb = rgb.clip(0, 1)
            pixels[sl] = np.rint(np.where(rgb <= .0031308, 12.92 * rgb,
                                        1.055 * rgb**(1 / 2.4) - .055) * 255)
        Image.fromarray(pixels.reshape(self.h, self.w, 3)).save(folder / "rgb.png")
        return dict(pixels=int(mask.sum()), samples=int(self.count.sum()),
                    occluded=int(self.occluded), overlap_pixels=int((self.count > 1).sum()))


class _CudaImage(_Image):
    """The CPU defines every fragment. CUDA only reduces those exact samples."""

    def __init__(self, w, h, blend, base):
        from ._native import drjit_backend

        dr = drjit_backend()

        if not dr.has_backend(dr.JitBackend.CUDA):
            raise RuntimeError("Dr.Jit CUDA unavailable")
        self.w, self.h = w, h
        self.blend, self.base, self.occluded = blend, base, 0
        self.dr = dr
        U, F = dr.cuda.UInt, dr.cuda.Float64
        n = w * h
        self.segment = dr.full(U, 0xffffffff, n)
        self.count = dr.zeros(U, n)
        self.front_count = dr.zeros(U, n)
        self.depth = dr.full(F, float("inf"), n)
        self.parameter = dr.full(F, float("nan"), n)
        self.linear = [dr.zeros(F, n) for _ in range(3)]
        self.offset = None

    def _accumulate(self, pix, rows, offset, index, param, depth):
        dr = self.dr
        U, F = dr.cuda.UInt, dr.cuda.Float64
        if self.offset != offset:
            self.colors = [F(np.ascontiguousarray(rows[:, i], dtype=np.float64)) for i in (6, 7, 8)]
            self.offset = offset
        p = U(pix.astype(np.uint32))
        row = U(index.astype(np.uint32))
        ids = row + dr.opaque(U, offset)
        z = F(np.ascontiguousarray(depth))

        # Capture the old surface before updating global minima. Each batch may
        # replace that surface, add equal-depth ties, or only add hidden samples.
        previous = dr.gather(F, self.depth, p)
        dr.eval(previous)
        dr.scatter_reduce(dr.ReduceOp.Min, self.depth, z, p)
        dr.scatter_add(self.count, 1, p)
        if self.blend == "additive":
            for channel, table in zip(self.linear, self.colors):
                dr.scatter_add(channel, dr.gather(F, table, row), p)
        dr.eval(self.depth, self.count, *self.linear)
        front = z == dr.gather(F, self.depth, p)
        closer = front & (z < previous)
        dr.scatter_reduce(dr.ReduceOp.Min, self.front_count, 0, p, closer)
        dr.scatter_reduce(dr.ReduceOp.Max, self.segment, 0xffffffff, p, closer)
        dr.eval(self.front_count, self.segment)
        dr.scatter_add(self.front_count, 1, p, front)
        dr.scatter_reduce(dr.ReduceOp.Min, self.segment, ids, p, front)
        dr.eval(self.front_count, self.segment)

        # Exactly one sample for each (original row, pixel) pair. Only the
        # winning row writes the parameter and optional opaque colour.
        chosen = front & (ids == dr.gather(U, self.segment, p))
        dr.scatter(self.parameter, F(np.ascontiguousarray(param)), p, chosen)
        if self.blend == "opaque":
            for channel, table in zip(self.linear, self.colors):
                dr.scatter(channel, dr.gather(F, table, row), p, chosen)
        dr.eval(self.parameter, *self.linear)
        dr.sync_thread()

    def download(self):
        for key in _PLANES:
            setattr(self, key, np.array(getattr(self, key), copy=True))
        self.segment = self.segment.view(np.int32)
        self.linear = np.stack([np.asarray(c) for c in self.linear], axis=1)
        if not np.isfinite(self.linear).all():
            raise FloatingPointError("non-finite CUDA path signal")


def _locked(q):
    if "depth_frame" not in q:
        if q.get("overlay"):
            raise ValueError("overlay requires depth_frame")
        return q.get("size", [640, 480]), None, None
    folder = Path(q["depth_frame"])
    from .replies import check_frame

    check_frame(folder)
    meta = json.loads((folder / "frame.json").read_text(encoding="utf8"))
    if meta["storage"] != "npy" or "depth" not in meta["outputs"]:
        raise ValueError("require storage=npy with depth output")
    if q.get("overlay") and "rgb" not in meta["outputs"]:
        raise ValueError("overlay requires rgb output")
    if q.get("camera", meta["camera"]) != meta["camera"] or list(q.get("size", meta["size"])) != meta["size"]:
        raise ValueError("lock camera and size to depth_frame")
    depth = _array(folder / "depth.npy", "depth")
    if list(depth.shape[::-1]) != meta["size"] or depth.dtype.kind != "f":
        raise ValueError("invalid depth plane")
    return meta["size"], meta["camera"], depth


def _hit(meta, item, segment, param, depth):
    info = dict(segment=segment, parameter=param, depth=depth,
                sample_mm=(item[:3] * (1 - param) + item[3:6] * param).tolist(),
                start_mm=item[:3].tolist(), end_mm=item[3:6].tolist(),
                color=item[6:9].tolist(), intensity=float(item[9]),
                wavelength_nm=float(item[10]) if item[10] else None)
    if meta["records"] is not None:
        info["record"] = meta["records"][segment]
    return info


def _layers(meta, source, pixel, limit, check):
    """Recover additional contributors on demand without storing a global hit list."""
    w, h = meta["size"]
    c = meta["camera"]
    block = meta["block"]
    nearest = []
    with Path(source.filename).open("rb") as f:
        f.seek(source.offset)
        for j in range(0, len(source), block):
            check()
            rows = np.fromfile(f, dtype="<f8", count=min(block, len(source)-j) * 11).reshape(-1, 11)
            if sha256(rows).hexdigest() != meta["hashes"][j // block]:
                raise ValueError("source row block changed after projection")
            v, interval, keep = _clip(rows, c, w, h, meta["near_mm"])
            for pix, idx, t, depth in _cells(v, interval, keep, w, h, block, c["perspective"], check, pixel):
                hit = np.flatnonzero(pix == pixel[1] * w + pixel[0])
                if len(hit):
                    best = hit[np.lexsort((idx[hit], depth[hit]))[:limit]]
                    nearest.extend((float(depth[k]), int(idx[k]) + j, float(t[k]),
                                    rows[idx[k]].copy()) for k in best)
                    nearest.sort(key=lambda candidate: candidate[:2])
                    del nearest[limit:]
    return [_hit(meta, item, segment, t, z) for z, segment, t, item in nearest]


def _query(folder, q, check, budget):
    pixel = q["pixel"]
    manifest = folder / "paths.json"
    if (folder / ".paths-incomplete").exists():
        raise ValueError("incomplete path frame")
    if manifest.stat().st_size * 3 > budget:
        raise MemoryError("metadata exceeds query budget")
    meta = json.loads(manifest.read_text(encoding="utf8"))
    if meta.get("schema") != _SCHEMA:
        raise ValueError("unsupported path frame")
    x, y = pixel
    w, h = meta["size"]
    if type(x) is not int or type(y) is not int or not (0 <= x < w and 0 <= y < h):
        raise ValueError("pixel outside path frame")
    limit = q.get("layers", 1)
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("layers must be in [1,128]")
    block = meta["block"]
    if block * (2048 if limit > 1 else 88) + 1_000_000 > budget:
        raise MemoryError("source block exceeds query budget")
    planes = {k: _array(folder / (k + ".npy"), k) for k in _PLANES}
    if any(a.shape != (h, w) or not a.flags.c_contiguous for a in planes.values()):
        raise ValueError("corrupt path frame")
    tile = (y * w + x) // _STRIDE
    if _digest(planes, tile * _STRIDE) != meta["plane_hashes"][tile]:
        raise ValueError("lookup planes changed after projection")
    segment, count, ties, param, depth = (planes[k][y,x].item() for k in _PLANES)
    if segment == -1:
        return dict(status="miss", pixel=pixel, notice=_NOTICE)
    if not 0 <= segment < meta["segments"]:
        raise ValueError("corrupt segment index")
    source = _array(folder / "source.npy", "source")
    if source.shape != (meta["segments"], 11) or source.dtype != np.dtype("<f8"):
        raise ValueError("cannot identify source table")
    check()
    group, row = divmod(segment, block)
    rows = source[group * block : (group + 1) * block]
    if sha256(rows).hexdigest() != meta["hashes"][group]:
        raise ValueError("source row block changed after projection")
    info = _hit(meta, rows[row], segment, param, depth)
    common = dict(pixel=pixel, count=count, front_count=ties, source=meta["source"], notice=_NOTICE)
    if ties > 1 or (meta["blend"] == "additive" and count > 1):
        result = dict(status="ambiguous", reason="tie" if ties > 1 else "additive",
                      representative=info, **common)
    else:
        result = dict(status="ok", **info, **common)
    if limit > 1 and count > 1:
        hits = _layers(meta, source, pixel, min(limit, count), check)
        if len(hits) != min(limit, count) or hits[0]["segment"] != segment:
            raise ValueError("path projection no longer reproduces this pixel")
        result.update(candidates=hits, truncated=count > len(hits))
    check()
    context = q.get("context_bytes", 4096)
    if len(json.dumps(result)) > context:
        result.pop("source")
        result["source_ref"] = str(manifest) + "#/source"
        for hit in [result.get("representative", result), *result.get("candidates", [])]:
            if "record" in hit:
                hit.pop("record")
                hit["record_ref"] = str(manifest) + "#/records/" + str(hit["segment"])
        while result.get("candidates") and len(json.dumps(result)) > context:
            result["candidates"].pop()
            result["truncated"] = True
        if len(json.dumps(result)) > context:
            raise ValueError("context budget too small for a path hit")
    return result


@gpu_gate.scoped
def handle(session, q):
    """Render array-backed path samples, or inspect one published sample."""
    start = time.perf_counter()
    timeout = q.get("timeout", 120)
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("expected positive finite timeout")

    def check():
        if time.perf_counter() - start > timeout:
            raise TimeoutError("path operation timed out")
        if "cancel" in q and Path(q["cancel"]).exists():
            raise InterruptedError("path operation cancelled")

    check()
    folder = Path(q["out"])
    device = q.get("device", "cpu")
    if device not in ("cpu", "cuda", "auto"):
        raise ValueError("paths requires device cpu, cuda or auto")
    budget = q.get("memory_mb", 1024)
    if type(budget) is not int or budget < 1:
        raise ValueError("memory_mb must be a positive integer")
    if "pixel" in q:
        if "segments_mm" in q:
            raise ValueError("inspect an existing paths output without segments_mm")
        return _query(folder, q, check, budget * 1_000_000)
    if any(k in q for k in ("scene", "patch", "views", "timeline", "region", "clip")):
        raise ValueError("paths requires a single array request; use depth_frame for mesh occlusion")
    if q.get("units", "mm") != "mm":
        raise ValueError("paths requires world mm")
    blend = q.get("blend", "additive")
    if blend not in ("additive", "opaque"):
        raise ValueError("choose additive or opaque")
    if not -100 <= q.get("exposure", 0) <= 100:
        raise ValueError("exposure outside [-100,100]")
    (w, h), locked, base = _locked(q)
    if type(w) is not int or type(h) is not int or min(w, h) <= 0:
        raise ValueError("invalid size")
    if w * h > min(4_000_000, q.get("max_pixels", 1_000_000)):
        raise ValueError("pixel budget exceeded")
    arrays = _inputs(q)
    n = len(arrays["segments_mm"])
    fixed = 2_000_000 + 128 * w * h + 160 * min(w * h, 32768)
    available = budget * 1_000_000 - fixed - sum(a.nbytes for a in arrays.values())
    if available < 1_000_000:
        raise MemoryError("path memory budget too small for inputs and screen buffers")
    block = min(32768, available // 2048)
    batch = min(131072, available // 1024)
    limit = q.get("vram_mb", 1024)
    if type(limit) is not int or limit <= 0:
        raise ValueError("vram_mb must be a positive integer")
    # Include context allowance, persistent planes, transient batches with
    # a possible second cell per strip and the current source colour table.
    estimate = 256_000_000 + 112 * w * h + 384 * batch + 64 * block
    if device == "cuda" and estimate > limit * 1_000_000:
        raise MemoryError("path CUDA memory budget exceeded")
    if base is not None:
        if Path(q["depth_frame"]).resolve() == folder.resolve():
            raise ValueError("depth_frame and out must differ")
        base = base.reshape(-1)
    sources = {Path(q[k]).resolve() for k in _FIELDS if isinstance(q.get(k), (str, Path))}
    if any((folder / key).resolve() in sources for key in _OUTPUTS):
        raise ValueError("output collides with input")
    if (folder / "frame.json").exists() or any(
        (folder / key).is_symlink() or ((folder / key).exists() and (folder / key).stat().st_nlink != 1)
        for key in (*_OUTPUTS, ".paths-incomplete")
    ):
        raise ValueError("use a separate path output folder")
    if not (folder / "paths.json").exists() and not (folder / ".paths-incomplete").exists():
        if any((folder / key).exists() for key in _OUTPUTS):
            raise FileExistsError("path output would overwrite existing files")
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / ".paths-incomplete"
    marker.touch()
    lo, hi, offset, hashes = _snapshot(folder, arrays, block, check)
    del arrays
    if np.array_equal(lo, hi):
        lo, hi = lo - .5, hi + .5
    params = q.get("camera", {})
    if locked is None and "span" not in params:
        delta = hi - lo
        if np.count_nonzero(delta) == 1:
            axis = (np.subtract(params["eye"], params.get("target", .5 * (lo + hi)))
                    if "eye" in params else VIEWS[params.get("view", "iso")])
            if not np.any(np.cross(delta, axis)):
                params = dict(params, span=np.linalg.norm(delta))
    c = locked or fit([dict(id="paths", vertices=np.stack((lo, hi)))], w, h, params)
    near = q.get("near_mm", 1e-9)
    if not np.isfinite(near) or near <= 0:
        raise ValueError("expected positive finite near_mm")
    def render(image):
        projected = 0
        with (folder / "source.npy").open("rb") as f, np.errstate(invalid="raise", over="raise"):
            f.seek(offset)
            for j in range(0, n, block):
                check()
                rows = np.fromfile(f, dtype="<f8", count=min(block, n - j) * 11).reshape(-1, 11)
                if sha256(rows).hexdigest() != hashes[j // block]:
                    raise ValueError("source snapshot changed during projection")
                rows[:, 6:9] *= rows[:, 9:10]
                v, interval, keep = _clip(rows, c, w, h, near)
                projected += len(keep)
                for pix, index, param, depth in _cells(v, interval, keep, w, h, batch, c["perspective"], check):
                    image.add(pix, rows, j, index, param, depth)
        if isinstance(image, _CudaImage):
            image.download()
        return image, projected

    fallback = None
    if device == "auto" and (n < _AUTO_MIN or estimate > limit * 1_000_000):
        fallback = "small segment count" if n < _AUTO_MIN else "CUDA memory budget"
    admission = None
    if device != "cpu" and not fallback:
        admission = gpu_gate.acquire(check)
        try:
            image, projected = render(_CudaImage(w, h, blend, base))
        except (RuntimeError, MemoryError, ImportError) as exc:
            if device == "cuda":
                raise
            fallback = str(exc) or type(exc).__name__
    if device == "cpu" or fallback:
        check()
        image, projected = render(_Image(w, h, blend, base))
    stats = image.write(folder, q, check)
    check()
    summary = dict(schema=_SCHEMA, out=str(folder), size=[w, h], camera=c, blend=blend,
                   segments=n, projected=projected, near_mm=near,
                   backend="cuda" if isinstance(image, _CudaImage) else "cpu",
                   fallback=fallback, gpu_admission=admission, vram_estimate_mb=(estimate + 999999) // 1000000,
                   seconds=round(time.perf_counter() - start, 6), notice=_NOTICE, **stats)
    meta = dict(summary, hashes=hashes, plane_hashes=image.hashes, block=block, batch=batch, units="mm",
                source=q.get("source", {}), records=q.get("records"), files=list(_OUTPUTS),
                exposure=q.get("exposure", 0), background=q.get("background", [.004, .009, .018]),
                depth_frame=str(q["depth_frame"]) if locked else None, overlay=bool(q.get("overlay")))
    (folder / "paths.json").write_text(json.dumps(meta, allow_nan=False), encoding="utf8")
    marker.unlink()
    return summary
