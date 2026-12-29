"""Queue-backed orthographic machine images. See TILED.md for the JSON contract."""

import argparse
import hashlib
import json
import sys
import uuid
from collections import Counter, OrderedDict
from pathlib import Path

# Conservative bytes per output pixel for planning across the two backends.
BPP = dict(
    object=8,
    triangle=8,
    face=8,
    depth=8,
    normal=24,
    world=24,
    weights=24,
    rgb=3,
    linear=24,
)
SCHEMA = "os-render/examples/tiles/1"


def _positive(n):
    return type(n) is int and n > 0


def _box(box, extent):
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or any(type(n) is not int for n in box)
        or not extent[0] <= box[0] < box[2] <= extent[2]
        or not extent[1] <= box[1] < box[3] <= extent[3]
    ):
        raise ValueError(
            "expected nonempty half-open pixel box inside the requested image"
        )
    return list(box)


def _intersect(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    r, s = min(a[2], b[2]), min(a[3], b[3])
    if x < r and y < s:
        return [x, y, r, s]


def _channels(outputs, allowed):
    if (
        not isinstance(outputs, list)
        or not outputs
        or len(outputs) != len(set(outputs))
        or not set(outputs) <= set(allowed)
    ):
        raise ValueError(f"expected a nonempty subset of {sorted(allowed)}")
    return sorted(outputs)


def plan(request, *, tile, group_size=4, region=None, max_output_mb=2048):
    """Plan the exact same groups for a full frame or a sparse ROI. Never load geometry."""
    extra = request.keys() - {
        "scene",
        "camera",
        "size",
        "scale",
        "max_pixels",
        "device",
        "outputs",
        "vram_mb",
        "timeout",
        "memory_mb",
        "light",
        "background",
        "exposure",
    }
    if extra:
        raise ValueError(f"unsupported tiled options {sorted(extra)}")
    if not isinstance(request.get("scene"), (str, Path, dict)):
        raise ValueError("supply a scene, path or immutable handle")
    w, h = request["size"]
    dx, dy = tile
    k = request["scale"]
    limit = request.get("max_pixels", 4_000_000)
    if (
        not all(map(_positive, (w, h, dx, dy, k, group_size, limit, max_output_mb)))
        or group_size > 64
    ):
        raise ValueError("expected positive integers and group_size <= 64")
    if not isinstance(request.get("camera", {}), dict) or request.get("camera", {}).get(
        "perspective"
    ):
        raise ValueError("tiles require an orthographic camera")
    if request.get("device", "cpu") not in ("cpu", "cuda", "auto"):
        raise ValueError("expected cpu, cuda or auto")
    outputs = _channels(request.get("outputs", ["object", "depth"]), BPP)
    width, height = w * k, h * k
    full = [0, 0, width, height]
    region = full if region is None else _box(region, full)
    if max(w * h, min(dx, w) * min(dy, h) * k * k) > min(4_000_000, limit):
        raise ValueError("base size or scaled tile exceeds machine frame budget")
    cols, rows = (w + dx - 1) // dx, (h + dy - 1) // dy
    if cols * rows > 4096:
        raise ValueError("at most 4096 tiles")
    groups = []
    pixels = 0
    for y in range(0, h, dy):
        for x in range(0, w, dx * group_size):
            r = min(w, x + dx * group_size)
            b = min(h, y + dy)
            if _intersect([k * x, k * y, k * r, k * b], region):
                groups.append([[i, y, min(r, i + dx), b] for i in range(x, r, dx)])
                pixels += k * k * (r - x) * (b - y)
    if len(groups) > 256:
        raise ValueError(
            "more than 256 groups, request a smaller region or increase group_size"
        )
    size = pixels * sum(BPP[name] for name in outputs)
    if size > max_output_mb * 1_000_000:
        raise ValueError(f"array estimate {size} bytes exceeds max_output_mb")
    return dict(
        size=[width, height],
        region=region,
        outputs=outputs,
        groups=groups,
        tiles=sum(map(len, groups)),
        rendered_pixels=pixels,
        array_upper_bytes=size,
    )


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _record(root, category, data):
    from os_render import store

    payload = store.canonical(data)
    path = root / category / (hashlib.sha256(payload).hexdigest() + ".json")
    try:
        if not path.exists():
            store.atomic_file(path, lambda f: f.write(payload))
    except PermissionError:
        if not path.exists():
            raise
    if path.read_bytes() != payload:
        raise ValueError("stored index checksum mismatch")
    return str(path)


def render(root, request, *, agent="tiles", broker=None, timeout=1200, **layout):
    """Publish a sparse or full virtual image. Only the requested groups enter the queue."""
    import numpy as np

    from os_render import store
    from os_render.durable import Queue

    spec = plan(request, **layout)
    groups = spec.pop("groups")
    root = Path(root).resolve()
    source = request["scene"]
    handle = (
        source
        if store.is_handle(source)
        else store.publish(
            str(source) if isinstance(source, Path) else source, root / "scenes"
        )["scene"]
    )
    q = dict(
        request,
        scene=handle,
        outputs=spec["outputs"],
        storage="npy",
        object_table="shared",
        snapshot_storage="delta",
        max_pixels=request.get("max_pixels", 4_000_000),
    )
    queue = Queue(root / "queue")
    result = queue.apply_many(
        [dict(q, timeline=[dict(region=box) for box in group]) for group in groups],
        agent=agent,
        broker=broker,
        timeout=timeout,
    )
    if result["counts"] != {"done": len(groups)}:
        bad = next(row for row in result["jobs"] if row["status"] != "done")
        state = queue.status(bad["job"])
        raise RuntimeError(f"group {bad['job']} {bad['status']} {state.get('error')}")
    k = q["scale"]
    tiles = []
    meta_key = None
    formats = {}
    for row, group in zip(result["jobs"], groups, strict=True):
        state = queue.status(row["job"])
        base = Path(state["out"])
        publication = json.loads((base / "publication.json").read_bytes())
        if publication["job"] != row["job"]:
            raise ValueError("unexpected publication")
        for i, box in enumerate(group):
            folder = base / str(i)
            meta = json.loads((folder / "frame.json").read_bytes())
            x, y, r, b = rect = [c * k for c in box]
            if (
                meta["size"] != [r - x, b - y]
                or meta["settings"]["region"] != box
                or meta["scene_id"] != handle["scene_id"]
                or meta["camera"]["perspective"]
            ):
                raise ValueError("mismatched tile")
            key = dict(
                geometry_id=meta["geometry_id"],
                objects=meta["object_index"],
                backend=meta["backend"],
            )
            if meta_key is not None and key != meta_key:
                raise ValueError(
                    "inconsistent geometry, labels or backend, pin device explicitly"
                )
            meta_key = key
            proofs = {"frame.json": publication["files"][f"{i}/frame.json"]}
            for name in spec["outputs"]:
                file = name + ".npy"
                proofs[file] = publication["files"][f"{i}/{file}"]
                array = np.load(folder / file, mmap_mode="r", allow_pickle=False)
                fmt = dict(dtype=array.dtype.str, tail=list(array.shape[2:]))
                if (
                    array.shape[:2] != (b - y, r - x)
                    or formats.setdefault(name, fmt) != fmt
                    or array.itemsize * int(np.prod(array.shape[2:])) > BPP[name]
                ):
                    raise ValueError("inconsistent channel format")
                del array
            tiles.append(dict(rect=rect, job=row["job"], frame=i, sha256=proofs))
    record = dict(
        spec,
        schema=SCHEMA,
        **meta_key,
        scene=handle,
        channels=formats,
        base_size=q["size"],
        scale=k,
        entries=tiles,
        memory_mb=q.get("memory_mb", 1024),
    )
    index = _record(root, "maps", record)
    return dict(
        spec,
        backend=record["backend"],
        index=index,
        groups=len(groups),
        accepted=result["accepted"],
        duplicates=result["duplicates"],
        broker_runs=result["broker_runs"],
    )


class ImageMap:
    """Verified lookup by full-resolution pixel coordinates. No full-frame allocation."""

    def __init__(self, index, *, cache_mb=0):
        if type(cache_mb) is not int or not 0 <= cache_mb <= 65536:
            raise ValueError("expected cache_mb in 0..65536")
        self.cache_bytes = cache_mb * 1_000_000
        self._held = 0
        self._mapped = OrderedDict()
        self._hits = self._reads = self._bytes = 0
        index = Path(index).resolve()
        raw = index.read_bytes()
        self.data = json.loads(raw)
        self.root = index.parent.parent
        if (
            index.parent.name != "maps"
            or index.stem != hashlib.sha256(raw).hexdigest()
            or self.data["schema"] != SCHEMA
        ):
            raise ValueError("invalid image index")
        self.index = str(index)
        self._grid = None

    def stats(self):
        return dict(
            mapped_bytes=self._held,
            mapped=len(self._mapped),
            hits=self._hits,
            checked_files=self._reads,
            checked_bytes=self._bytes,
        )

    def clear(self):
        self._mapped.clear()
        self._held = 0

    @staticmethod
    def _stamp(path):
        info = path.stat()
        return (
            info.st_dev,
            info.st_ino,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_size,
        )

    def _array(self, entry, name):
        import numpy as np

        file = name + ".npy"
        key = (entry["job"], entry["frame"], file)
        cached = self._mapped.get(key)
        if cached is not None:
            path, stamp, tile = cached
            if stamp == self._stamp(path):
                self._hits += 1
                self._mapped.move_to_end(key)
                return tile
            self._held -= stamp[-1]
            del self._mapped[key]
        path = self._path(entry, file)
        stamp = self._stamp(path)
        self._file(entry, file)
        tile = np.load(path, mmap_mode="r", allow_pickle=False)
        if stamp != self._stamp(path):
            raise ValueError("tile changed during read")
        size = stamp[-1]
        self._bytes += size
        self._reads += 1
        if size <= self.cache_bytes:
            while self._held + size > self.cache_bytes or len(self._mapped) >= 512:
                _, (_, old, _) = self._mapped.popitem(last=False)
                self._held -= old[-1]
            self._held += size
            self._mapped[key] = (path, stamp, tile)
        return tile

    def _path(self, entry, file):
        return (
            self.root / "queue" / "results" / entry["job"] / str(entry["frame"]) / file
        )

    def _file(self, entry, file):
        path = self._path(entry, file)
        if _digest(path) != entry["sha256"][file]:
            raise ValueError(
                f"tile checksum mismatch {entry['job']}/{entry['frame']}/{file}"
            )
        return path

    def _parts(self, region):
        import numpy as np

        x, y, r, b = region
        area = 0
        for entry in self.data["entries"]:
            ox, oy, _, _ = entry["rect"]
            box = _intersect(entry["rect"], region)
            if box:
                a, c, d, e = box
                area += (d - a) * (e - c)
                yield (
                    entry,
                    np.s_[c - oy : e - oy, a - ox : d - ox],
                    np.s_[c - y : e - y, a - x : d - x],
                )
        if area != (r - x) * (b - y):
            raise ValueError("incomplete coverage")

    def _copy(self, name, region, path=None):
        import numpy as np

        fmt = self.data["channels"][name]
        x, y, r, b = region
        shape = (b - y, r - x, *fmt["tail"])
        if path is None:
            out = np.empty(shape, dtype=fmt["dtype"])
        else:
            out = np.lib.format.open_memmap(
                path, mode="w+", dtype=fmt["dtype"], shape=shape
            )
        for entry, src, dst in self._parts(region):
            tile = self._array(entry, name)
            out[dst] = tile[src]
            del tile
        if path is not None:
            out.flush()
        return out

    def _window(self, region, outputs, max_output_mb):
        box = self.data["region"]
        if region is not None:
            box = _box(region, box)
        keys = (
            self.data["outputs"]
            if outputs is None
            else _channels(outputs, self.data["outputs"])
        )
        pixels = (box[2] - box[0]) * (box[3] - box[1])
        if (
            not _positive(max_output_mb)
            or pixels * sum(BPP[name] for name in keys) > max_output_mb * 1_000_000
        ):
            raise ValueError("window exceeds max_output_mb")
        return box, keys

    def read(self, region=None, outputs=None, max_output_mb=128):
        box, keys = self._window(region, outputs, max_output_mb)
        return {name: self._copy(name, box) for name in keys}

    def export(self, region=None, outputs=None, max_output_mb=2048):
        from os_render import store

        box, keys = self._window(region, outputs, max_output_mb)
        dst = self.root / "windows" / uuid.uuid4().hex
        dst.mkdir(parents=True)
        files = {}
        for key in keys:
            path = dst / (key + ".npy")
            array = self._copy(key, box, path)
            del array
            files[path.name] = _digest(path)
        data = dict(index=self.index, region=box, sha256=files)
        path = dst / "window.json"
        store.atomic_file(path, lambda f: f.write(store.canonical(data)))
        return dict(manifest=str(path), region=box, outputs=keys)

    def project(self, points):
        """Return global pixel-centre coordinates and forward depth, including points outside a sparse ROI."""
        import numpy as np

        from os_render import Session

        coords = np.asarray(points, dtype=float)
        if (
            coords.ndim != 2
            or coords.shape[1] != 3
            or not 1 <= len(coords) <= 4096
            or not np.isfinite(coords).all()
        ):
            raise ValueError("expected 1..4096 finite 3D points")
        entry = self.data["entries"][0]
        meta = json.loads(self._file(entry, "frame.json").read_bytes())
        with Session() as s:
            projected = s.request(
                dict(
                    op="project",
                    camera=meta["camera"],
                    size=meta["size"],
                    points=coords.tolist(),
                )
            )["pixels"]
        x, y = entry["rect"][:2]
        return [[u + x, v + y, z] for u, v, z in projected]

    def _group(self, pixels, limit):
        import numpy as np

        if isinstance(pixels, list):
            if len(pixels) > limit or any(
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or any(type(n) is not int for n in pair)
                for pair in pixels
            ):
                raise ValueError("expected integer xy pairs")
        elif not isinstance(pixels, np.ndarray):
            raise ValueError("expected integer xy pairs")
        xy = np.asarray(pixels)
        if (
            xy.ndim != 2
            or xy.shape[1] != 2
            or xy.dtype.kind not in "iu"
            or not 1 <= len(xy) <= limit
        ):
            raise ValueError(f"expected 1..{limit} integer xy pairs")
        xy = xy.astype(np.int64, copy=False)
        x0, y0, x1, y1 = self.data["region"]
        x, y = xy.T
        if ((x < x0) | (x >= x1) | (y < y0) | (y >= y1)).any():
            raise ValueError("pixel outside requested region")
        if self._grid is None:
            boxes = np.asarray([e["rect"] for e in self.data["entries"]], np.int64)
            xs = np.unique(boxes[:, 0])
            ys = np.unique(boxes[:, 1])
            if (
                len(xs) * len(ys) != len(boxes)
                or not np.array_equal(boxes[:, 0], np.tile(xs, len(ys)))
                or not np.array_equal(boxes[:, 1], np.repeat(ys, len(xs)))
            ):
                raise ValueError("incorrect tile layout")
            self._grid = boxes, xs, ys
        boxes, xs, ys = self._grid
        cells = (ys.searchsorted(y, side="right") - 1) * len(xs) + (
            xs.searchsorted(x, side="right") - 1
        )
        order = np.argsort(cells, kind="stable")
        cuts = np.flatnonzero(np.diff(cells[order])) + 1
        groups = {}
        for pos in np.split(order, cuts):
            j = int(cells[pos[0]])
            local = xy[pos] - boxes[j, :2]
            if local.min() < 0 or (local >= boxes[j, 2:] - boxes[j, :2]).any():
                raise ValueError("unmapped pixel")
            groups[j] = pos, local
        return groups

    def sample(self, pixels, outputs=None):
        """Gather repeated, unsorted pixels across tiles. Preserve order, dtype and missing values."""
        import numpy as np

        groups = self._group(pixels, 65536)
        keys = (
            self.data["outputs"]
            if outputs is None
            else _channels(outputs, self.data["outputs"])
        )
        results = {}
        for name in keys:
            fmt = self.data["channels"][name]
            results[name] = np.empty((len(pixels), *fmt["tail"]), dtype=fmt["dtype"])
        for j, (pos, coords) in groups.items():
            x, y = coords.T
            for name, out in results.items():
                tile = self._array(self.data["entries"][j], name)
                out[pos] = tile[y, x]
        return results

    def write_sample(self, pixels, outputs=None):
        import numpy as np

        from os_render import store

        arrays = self.sample(pixels, outputs)
        dst = self.root / "samples" / uuid.uuid4().hex
        dst.mkdir(parents=True)
        files = {}
        for name, array in dict(
            arrays, pixels=np.asarray(pixels, dtype=np.int64)
        ).items():
            path = dst / (name + ".npy")
            np.save(path, array, allow_pickle=False)
            files[path.name] = _digest(path)
        data = dict(index=self.index, count=len(pixels), sha256=files)
        report = dst / "samples.json"
        store.atomic_file(report, lambda f: f.write(store.canonical(data)))
        return dict(manifest=str(report), count=len(pixels), outputs=sorted(arrays))

    def pick(self, pixels, *, max_candidates=8, timeout=120):
        from os_render import Session

        by_tile = self._group(pixels, 4096)
        if type(max_candidates) is not int or not 2 <= max_candidates <= 128:
            raise ValueError("expected max_candidates in 2..128")
        if type(timeout) not in (int, float) or not 0 < timeout <= 86400:
            raise ValueError("expected timeout in (0,86400]")
        results = [None] * len(pixels)
        chunk = min(256, 4096 // max_candidates)
        with Session() as session:
            session.request(dict(op="load", scene=self.data["scene"]))
            for j, (pos, coords) in by_tile.items():
                items = list(zip(pos, coords.tolist(), strict=True))
                folder = self._file(self.data["entries"][j], "frame.json").parent
                for start in range(0, len(items), chunk):
                    batch = items[start : start + chunk]
                    report = session.request(
                        dict(
                            op="pick",
                            out=str(folder),
                            pixels=[p for _, p in batch],
                            memory_mb=self.data["memory_mb"],
                            timeout=timeout,
                            max_candidates=max_candidates,
                            context_bytes=10_000_000,
                        )
                    )
                    for (i, _), hit in zip(batch, report["results"], strict=True):
                        results[i] = hit
        return results


class Client:
    """One bounded reader cache. Every request names its own immutable input."""

    def __init__(self, cache_mb=0):
        self.cache_mb = cache_mb
        self.reader = None

    def request(self, op, **q):
        if op == "capabilities":
            return dict(
                schema=SCHEMA,
                operations=[
                    "capabilities",
                    "plan",
                    "render",
                    "read",
                    "sample",
                    "pick",
                    "project",
                    "stats",
                    "unload",
                ],
                limits=dict(
                    tile_pixels=4_000_000,
                    tiles=4096,
                    groups=256,
                    group_size=64,
                    points=4096,
                    picks=4096,
                    samples=65536,
                    cache_mb=self.cache_mb,
                ),
                channels=sorted(BPP),
                projection="orthographic",
                coordinates="global xy, origin top left, half-open rectangles",
                example=dict(
                    op="render",
                    root="out/grid",
                    request=dict(
                        scene=dict(objects=[dict(id="plate", box=[12, 8, 1])]),
                        camera=dict(
                            eye=[0, 0, 10], target=[0, 0, 0], up=[0, 1, 0], span=10
                        ),
                        size=[160, 100],
                        scale=2,
                        device="cpu",
                    ),
                    tile=[80, 50],
                ),
            )
        if op == "plan":
            for key in ("root", "agent", "broker", "timeout"):
                q.pop(key, None)
            spec = plan(**q)
            spec["groups"] = len(spec["groups"])
            return spec
        if op == "render":
            return render(**q)
        if op == "unload":
            self.reader = None
            return dict(released=True)
        if op == "stats":
            return (
                self.reader.stats()
                if self.reader is not None
                else dict(mapped=0, mapped_bytes=0)
            )
        if op not in ("read", "sample", "project", "pick"):
            raise ValueError("unknown operation, request capabilities")
        index = str(Path(q.pop("index")).resolve())
        if self.reader is None or self.reader.index != index:
            self.reader = ImageMap(index, cache_mb=self.cache_mb)
        image = self.reader
        if op == "read":
            return image.export(**q)
        if op == "sample":
            return image.write_sample(**q)
        if op == "project":
            pixels = image.project(**q)
            path = _record(
                image.root,
                "projections",
                dict(index=image.index, points=q["points"], pixels=pixels),
            )
            return dict(manifest=path, count=len(pixels))
        results = image.pick(**q)
        path = _record(
            image.root,
            "picks",
            dict(index=image.index, pixels=q["pixels"], results=results),
        )
        return dict(manifest=path, counts=dict(Counter(r["status"] for r in results)))


def dispatch(op, **q):
    return Client().request(op, **q)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path)
    parser.add_argument(
        "--unpacked",
        type=Path,
        help="verified install.command[-1] for an unpack layout",
    )
    parser.add_argument(
        "--serve", action="store_true", help="one JSON request and response per line"
    )
    parser.add_argument(
        "--cache-mb",
        type=int,
        default=0,
        help="verified read-only NPY mappings in serve mode",
    )
    args = parser.parse_args()
    if args.unpacked:
        path = args.unpacked.resolve(strict=True)
        if (
            path.name != "run.py"
            or not (path.parent / "os_render" / "__init__.py").is_file()
        ):
            raise ValueError("expected unpacked OS Render run.py")
        sys.path.insert(0, str(path.parent))
    if args.serve and args.file or not 0 <= args.cache_mb <= 65536:
        raise ValueError("serve expects stdin, cache-mb must be in 0..65536")
    client = Client(cache_mb=args.cache_mb)
    messages = (
        sys.stdin.buffer
        if args.serve
        else [args.file.read_bytes() if args.file else sys.stdin.buffer.read()]
    )
    for payload in messages:
        try:
            result = client.request(**json.loads(payload))
            print(
                json.dumps(dict(status="ok", result=result), allow_nan=False),
                flush=True,
            )
        except Exception as exc:
            failure(exc)
            if not args.serve:
                return 2
    return 0


def failure(exc):
    msg = str(exc)[:2048]
    code, action, retry = (
        "INVALID_REQUEST",
        "check capabilities, coordinate bounds and array budgets",
        False,
    )
    if isinstance(exc, ImportError):
        code, action = (
            "MISSING_COMPONENT",
            "select an installed OS Render Python or use --unpacked RUN_PY",
        )
    elif isinstance(exc, TimeoutError):
        code, action, retry = (
            "TIMEOUT",
            "replay the same request to join existing work",
            True,
        )
    elif "checksum" in msg or "integrity" in msg or "changed during read" in msg:
        code, action = "INTEGRITY", "use a verified source and fresh queue directory"
    elif isinstance(exc, OSError):
        code, action = "IO", "check input paths, available disk space and access"
    elif isinstance(exc, RuntimeError):
        code, action = (
            "GROUP_FAILED",
            "inspect the queue job and adjust its request or retry explicitly",
        )
    print(
        json.dumps(
            dict(
                status="error",
                error=type(exc).__name__,
                code=code,
                message=msg,
                retryable=retry,
                action=action,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        failure(exc)
        sys.exit(2)
