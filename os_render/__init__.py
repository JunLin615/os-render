"""OS Render local API."""

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import gpu_gate, identity, object_index, store, timeline
from ._native import drjit_backend as drjit_backend
from .changes import compare as compare
from .object_index import frame_objects as frame_objects
from .raster import raster
from .runtime import (
    CHANNELS,
    channels,
    check_step,
    doctor,
    gpu_info,
    preflight,
    validate,
)
from .scene import VIEWS, Meshes, compile_scene, fit, load, patch_object, project
from .screen import BATCH, COUNTS, invalidate
from .visibility import frame_visibility as frame_visibility

_DEVICE = object()

EXAMPLE = {"objects": [{"id": "block", "box": [4, 3, 2]}]}


def capabilities(topic=None):
    from importlib.util import find_spec

    from .recipes import TOPICS, recipe

    if topic is not None:
        return recipe(topic)

    return dict(
        schema="os-render/1",
        topics=list(TOPICS),
        topic_request=dict(op="capabilities", topic="scene"),
        version="0.3.3",
        example={"op": "render", "scene": EXAMPLE, "out": "out/block"},
        outputs=list(CHANNELS),
        storage=["npz", "compressed", "npy"],
        devices=["cpu", "auto", "cuda"],
        commands=[
            "capabilities",
            "devices",
            "query",
            "observe",
            "dataset",
            "paths",
            "scan",
            "serve",
            "pool",
            "queue",
            "publish",
            "prepare",
            "verify",
            "store_info",
            "store_prune",
            "doctor",
            "warmup",
            "validate",
            "estimate",
        ],
        examples=dict(
            preview=dict(
                scene=EXAMPLE, outputs=["rgb"], out="out/preview", device="auto"
            ),
            scan=dict(
                op="scan",
                scene=EXAMPLE,
                targets=["block"],
                device="auto",
                views=[dict(view="iso"), dict(view="top")],
                max_views=1,
            ),
            observe=dict(
                op="observe", scene=EXAMPLE, id="block", max_images=2, out="out/inspect"
            ),
        ),
        operations=[
            "devices",
            "unload",
            "paths",
            "scan",
            "doctor",
            "warmup",
            "publish",
            "prepare",
            "verify",
            "store_info",
            "store_prune",
            "estimate",
            "validate",
            "observe",
            "query",
            "dataset",
            "render",
            "pick",
            "project",
            "compare",
            "best",
            "snapshot",
            "load",
            "patch",
            "capabilities",
        ],
        modes=["solid", "wire", "hidden", "outline", "heat", "xray", "studio"],
        views=list(VIEWS),
        object_table=["inline", "indexed", "auto", "shared"],
        visibility="frame_visibility(folder) returns [pixels, projected] by object index. Indexed batches with 256+ objects store visibility.npy.",
        snapshot_storage=["full", "delta"],
        pick=dict(
            pixel="one [x,y]",
            pixels="1..4096 pairs",
            overflow="report_dir",
            unique="status=ok",
        ),
        dataset_masks=["auto", "png16", "npy32"],
        studio=bool(find_spec("mitsuba")),
        units="mm",
        protocol="JSON lines",
        queue=dict(
            operations=[
                "apply",
                "apply_many",
                "drive",
                "submit",
                "submit_many",
                "status",
                "status_many",
                "wait",
                "wait_many",
                "history",
                "cancel",
                "retry",
                "reclaim",
                "stats",
            ],
            example=dict(
                op="apply",
                request=dict(scene=EXAMPLE, size=[160, 120], outputs=["rgb"]),
            ),
            cooperative="apply or apply_many waits for room and verifies results. drive takes existing job IDs.",
            checkpoint=["timeline", "views", "dataset", "studio"],
            max_batch=256,
            capacity=1024,
            broker="queue broker ROOT",
            gpu_indices="optional visible indices, one isolated process per selected GPU",
            gpu_admission="Independent processes coordinate CUDA per visible device and frame. Use one local queue for shared work and memory budgets.",
            client="queue client ROOT",
            supervised_file=["queue", "run", "{shared_local_queue}", "{request_json}"],
            file_result="status=done and exit 0. Read out from the reply. The queue owns out and checkpoint_dir.",
            recovery="WORKER_LOST or BROKER_LOST: retry_scheduled means wait for the existing job.",
            cancel_scope="agent if specified, otherwise shared",
        ),
        max_pixels=4000000,
        studio_color_max_pixels=16777216,
        studio_options=[
            "checkpoint_every",
            "smooth_angle",
            "studio_rig",
            "denoise",
            "ordered_samples",
            "tile_size",
            "max_batch_samples",
            "spp",
            "passes",
            "seed",
            "checkpoint_dir",
            "vram_mb",
        ],
        device_frame=dict(
            api="Session.device_frame",
            dlpack="cuda",
            mode="solid",
            outputs=sorted(set(CHANNELS) - {"hits", "cap", "visibility"}),
        ),
        batch=["views", "timeline"],
        limits=["memory_mb", "max_pixels", "timeout", "cancel", "context_bytes"],
        input=[
            "os-render/1",
            "os-mech/observation/1",
            "OBJ",
            "PLY",
            "STL",
            "glTF",
            "GLB",
        ],
        products=["frame.json", "rgb.png", "data.npz", "hits.npz"],
    )


def pick(path, x, y):
    from .selection import select

    return select(None, dict(out=path, pixel=[x, y]))


class Session:
    def __init__(self):
        self.scene = None
        self.store_root = None
        self.scene_id = self._base_id = None
        self._spatial = None
        self._branch_base = None
        self._spatial_moves = set()
        self._store_hit = False
        self._prepared = None
        self.cache = {}
        self.fragments = {}
        self.revision = 0
        self.gpu = {}
        self.compiled = {}
        self._motion = None
        self._loaded = None
        self._meshes = None
        self._signature = None

    def close(self):
        """Drop session-owned scene, maps and prepared state. Safe to reuse."""
        self._clear()
        self.scene = self.scene_id = self._base_id = self.store_root = None
        self._store_hit = False
        self.revision = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _compile(self, prepare=None):
        if self._base_id:
            store.confirm(self.store_root, self._base_id)
        if self._loaded is not self.scene:
            previous = self._meshes
            self._prepared = None
            self._meshes = None
            if self.scene_id and previous is None:
                from .prepared import instances, read

                self._meshes, self._prepared = read(
                    self.store_root, self.scene_id, self.scene, self.cache
                )
                if self._meshes is None and prepare is not None:
                    self._meshes = instances(self.scene, self.cache, *prepare)
                    if self._meshes is not None:
                        self._prepared = "instanced"
            if self._meshes is None:
                self._meshes = compile_scene(
                    self.scene, self.cache, previous, self._motion
                )
            self._motion = None
            self._loaded = self.scene
            self._signature = None
            current = self._meshes
            same = (
                previous is not None and current.geometry_key is previous.geometry_key
            )
            if (
                self._spatial is not None or self._branch_base is not None
            ) and current.moved:
                self._spatial_moves.update(current.moved)
            elif not same:
                self._spatial = self._branch_base = None
                self._spatial_moves.clear()
            if self.gpu and (
                not (same or current.moved) or self.gpu.get("owner") is not previous
            ):
                self.gpu.clear()
            if self.gpu:
                self.gpu["moved"] = tuple(
                    sorted(set(current.moved).union(self.gpu.get("moved", ())))
                )
                self.gpu["owner"] = current
                if any(
                    previous[i]["material"] != current[i]["material"]
                    for i in current.edited
                ):
                    self.gpu.pop("table", None)
                if any(
                    previous[i]["source"].get("triangle_faces")
                    is not current[i]["source"].get("triangle_faces")
                    for i in current.edited
                ):
                    self.gpu.pop("faces", None)
            # A revision change invalidates the compiled scene. The next
            # Studio call can still verify and retain unmodified groups.
            self.compiled.pop("scene", None)
            if not same:
                if BATCH in self.fragments or COUNTS in self.fragments:
                    invalidate(self.fragments, current.moved)
                elif self.fragments:
                    live = {m["key"] for m in current}
                    self.fragments = {
                        k: v for k, v in self.fragments.items() if k[0] in live
                    }
                if not current.moved and previous is not None:
                    used = {m["key"][0] for m in current}
                    self.cache = {k: v for k, v in self.cache.items() if k in used}
        return self._meshes

    def _identity(self, meshes, legacy=False):
        if not legacy and self._signature and self._meshes is meshes:
            return self._signature
        digest = hashlib.sha256()
        digest.update(
            json.dumps(
                [
                    self.scene.get(k)
                    for k in (
                        "observation_id",
                        "pose_id",
                        "design_id",
                        "assembly_id",
                        "positions",
                    )
                ],
                sort_keys=True,
            ).encode()
        )
        if not legacy:
            digest.update(b"os-render/geometry/2")

        def leaf_bytes(m):
            if not legacy:
                return identity.leaf_digest(m)
            identity.update(digest, m["source"], m["vertices"], m["triangles"])

        if legacy:
            for m in meshes:
                leaf_bytes(m)
        elif isinstance(meshes, Meshes) and len(meshes) >= 256:
            if not hasattr(meshes, "leaf_blocks"):
                meshes.leaf_blocks = [None] * ((len(meshes) + 1023) // 1024)
            # Keep scheme 2 byte-for-byte stable. Reuse only prefix states
            # from the same scene lineage, never persistent hash objects.
            if not hasattr(meshes, "digest_states"):
                meshes.digest_states = [digest.copy()]
            states = meshes.digest_states
            first = (len(states) - 1) * 16
            digest = states[-1].copy()
            for i in range(first, len(meshes.leaf_blocks)):
                block = meshes.leaf_blocks[i]
                if block is None:
                    start = i * 1024
                    if hasattr(meshes, "catalog"):
                        block = meshes.items.group.digests[start : start + 1024].copy()
                        edits = meshes.items.edits
                        for j in range(start, start + len(block)):
                            if j in edits:
                                block[j - start] = leaf_bytes(edits[j])
                    else:
                        block = b"".join(
                            leaf_bytes(m) for m in meshes[start : start + 1024]
                        )
                    meshes.leaf_blocks[i] = block
                digest.update(block)
                if (i + 1) % 16 == 0:
                    states.append(digest.copy())
        else:
            for m in meshes:
                digest.update(leaf_bytes(m))
        value = digest.hexdigest()
        if not legacy and self._meshes is meshes:
            self._signature = value
        return value

    def _clear(self):
        self.fragments.clear()
        self.cache.clear()
        self.gpu.clear()
        self.compiled.clear()
        self._motion = None
        self._loaded = self._meshes = None
        self._spatial = self._signature = self._prepared = self._branch_base = None
        self._spatial_moves.clear()

    def _load(self, source):
        if store.is_handle(source):
            root, sid = store.identity(source)
            if (
                self.store_root == root
                and self.scene_id == sid
                and self._loaded is self.scene
                and self.scene is not None
            ):
                self._store_hit = True
                return
            self.scene = store.read(source, compact=True)
            self.store_root, self.scene_id = root, sid
        else:
            loaded = load(copy.deepcopy(source), defer_motion=True)
            if isinstance(loaded, timeline.Motion):
                self._load(loaded.handle)
                if loaded.patch:
                    self._compile()
                    self._request(dict(op="patch", patch=loaded.patch))
                return
            self.scene = loaded
            self.store_root = self.scene_id = None
        self._base_id = self.scene_id
        self._clear()
        self.revision += 1

    def device_frame(self, q):
        """Return stream-synchronized CUDA arrays implementing the DLPack protocol."""
        if type(q.get("include_ids", True)) is not bool:
            raise ValueError("include_ids requires a boolean")
        if q.get("op", "render") != "render" or any(
            k in q for k in ("views", "timeline", "crop", "axes", "dimensions", "out")
        ):
            raise ValueError(
                "device_frame requires a single unannotated render without out"
            )
        return self.request(
            {
                "outputs": ["linear", "depth", "object"],
                **q,
                "_destination": _DEVICE,
                "device": "cuda",
            }
        )

    def request(self, q):
        self._store_hit = False
        previous = (
            self.scene,
            self.revision,
            self.store_root,
            self.scene_id,
            self._base_id,
        )
        try:
            if not isinstance(q, dict):
                raise ValueError("expected a request object")
            proofs = None
            if "_publication" in q and (
                "_frame_total" in q
                or q.get("snapshot_storage") == "delta"
                or q.get("object_table") == "shared"
            ):
                proofs = {}
                q = {**q, "_frame_proofs": proofs}
            if (
                "out" in q
                and q.get("op", "render") == "render"
                and q.get("_destination") is not _DEVICE
            ):
                from .replies import bounded

                result = bounded(self._request, q)
            else:
                result = self._request(q)
            if proofs is not None:
                result["_frame_proofs"] = proofs
            return result
        except BaseException:
            self.scene, self.revision, self.store_root, self.scene_id, self._base_id = (
                previous
            )
            self._clear()
            raise

    def _request(self, q):
        if not isinstance(q, dict):
            raise ValueError("expected a request object")
        if any(isinstance(v, Path) for v in q.values()):
            q = {k: str(v) if isinstance(v, Path) else v for k, v in q.items()}
        op = q.get("op", "render")
        if op == "unload":
            self.close()
            return dict(status="unloaded")
        if op == "devices":
            self._devices = gpu_info()
            self._last_gpu = time.monotonic()
            return dict(
                gpus=self._devices,
                probe="nvidia-smi",
                verification="doctor --device cuda",
            )
        if op in ("doctor", "warmup"):
            return doctor(self, q)
        if op == "capabilities":
            return capabilities(q.get("topic"))
        if op == "publish":
            source = q.get("scene", self.scene)
            if source is None:
                raise ValueError("supply scene first")
            return store.publish(source, q["store"])
        if op == "paths":
            from .paths import handle

            return handle(self, q)
        if op == "verify":
            return store.verify(q["scene"])
        if op == "store_info":
            return store.info(q["store"])
        if op == "store_prune":
            extras = set(q) - {
                "op",
                "store",
                "dry_run",
                "budget_mb",
                "min_age_seconds",
                "keep",
            }
            if extras:
                raise ValueError("unrecognized store_prune fields")
            return store.prune(
                q["store"], **{k: v for k, v in q.items() if k not in ("op", "store")}
            )
        if op == "pick":
            from .selection import select

            return select(self, q)
        if op == "compare":
            return compare(
                q["before"],
                q["after"],
                q.get("out"),
                **{
                    k: q[k]
                    for k in ("channels", "depth_atol", "top", "memory_mb")
                    if k in q
                },
            )
        if op == "project":
            return dict(pixels=project(q["camera"], *q["size"], q["points"]).tolist())
        if "scene" in q:
            self._load(q["scene"])
        if self.scene is None:
            raise ValueError("supply scene first")
        if "patch" in q:
            if "observation_id" in self.scene:
                raise ValueError("reload original observation at new pose")
            if (
                self.scene_id
                and self._loaded is not self.scene
                and hasattr(self.scene["objects"], "offsets")
            ):
                self._compile()
            patch = copy.deepcopy(q["patch"])
            if any("id" in fields for fields in patch.values()):
                raise ValueError("id is immutable")
            self._motion = (
                self._meshes.motion(self.scene, patch)
                if self._loaded is self.scene
                else None
            )
            if self._motion is not None:
                slots = self._meshes.layout[0]
                objects = self.scene["objects"].copy()
                for key, change in patch.items():
                    i = slots[key]
                    objects[i] = {**objects[i], **change}
            else:
                unknown = set(patch) - {o["id"] for o in self.scene["objects"]}
                if unknown:
                    raise ValueError(f"unknown ids: {sorted(unknown)}")
                objects = [
                    patch_object(o, patch[o["id"]], self.scene.get("assets", {}))
                    if o["id"] in patch
                    else o
                    for o in self.scene["objects"]
                ]
            self.scene_id = None
            self.scene = {**self.scene, "objects": objects}
            self.revision += 1
        if op == "prepare":
            from .prepared import prepare

            return prepare(self, q)
        if op in ("load", "patch"):
            self._compile()
            return dict(
                revision=self.revision,
                scene_id=self.scene_id,
                scene_reused=self._store_hit,
                prepared=self._prepared,
                records="indexed" if hasattr(self._meshes, "catalog") else "inline",
            )
        if op == "snapshot":
            store.atomic_file(
                q["out"], lambda stream: stream.write(store.canonical(self.scene))
            )
            return dict(revision=self.revision)
        if op in ("estimate", "validate"):
            meshes = self._compile()
            if q.get("mode", "solid") not in capabilities()["modes"]:
                raise ValueError("unsupported mode")
            camera = fit(
                meshes,
                *q.get("size", [640, 480]),
                q.get("camera", self.scene.get("camera", {})),
            )
            if "region" in q and camera["perspective"]:
                raise ValueError("region requires orthographic")
            return (validate if op == "validate" else preflight)(meshes, q)
        if op in ("observe", "query", "dataset", "scan"):
            from .observe import handle

            return handle(self, self._compile(), q)
        if op not in ("render", "best"):
            raise ValueError("unsupported operation")
        meshes = self._compile()
        if "timeline" in q or "views" in q:
            q = {**q, "_deadline": time.perf_counter() + q.get("timeout", 120)}

            def check_batch():
                if time.perf_counter() >= q["_deadline"]:
                    raise TimeoutError("batch timed out")
                if "cancel" in q and Path(q["cancel"]).exists():
                    raise InterruptedError("cancelled")

        if "timeline" in q:
            if not isinstance(q["timeline"], list) or not q["timeline"]:
                raise ValueError("expected a nonempty timeline")
            for step in q["timeline"]:
                check_step(q, step)
            q = object_index.share(q, meshes, check_batch)
            base = {
                k: v for k, v in q.items() if k not in ("scene", "patch", "timeline")
            }
            frames = []
            if q.get("snapshot_storage") == "delta":
                base["_timeline_digest"] = timeline.save(self, q)
                if "_frame_proofs" in q:
                    q["_frame_proofs"]["timeline.bin"] = base["_timeline_digest"]
            for i, step in enumerate(q["timeline"]):
                frame = self._request(
                    {
                        **base,
                        **step,
                        "timeline_frame": i,
                        "op": "render",
                        "out": str(Path(q["out"]) / str(i)),
                    }
                )
                frames.append(frame)
            return dict(frames=frames)
        if op == "best":
            start = time.perf_counter()
            options = {
                k: q[k] for k in ("memory_mb", "max_pixels", "timeout") if k in q
            }
            if not preflight(meshes, dict(size=[128, 128], **options))[
                "fits_ram_estimate"
            ]:
                raise MemoryError("best probe budget exceeded")

            def check():
                if time.perf_counter() - start >= q.get("timeout", 120):
                    raise TimeoutError("best view timed out")
                if "cancel" in q and Path(q["cancel"]).exists():
                    raise InterruptedError("cancelled")

            def score(view):
                check()
                c = fit(meshes, 128, 128, dict(view=view, focus=q["id"]))
                return raster(
                    meshes,
                    c,
                    128,
                    128,
                    dict(outputs=["visibility"], **options),
                    {},
                    check,
                )[1][q["id"]]["pixels"]

            scores = {k: score(k) for k in VIEWS}
            return dict(view=max(scores, key=scores.get), scores=scores)
        if "views" in q:
            q = object_index.share(q, meshes, check_batch)
            return dict(
                frames=[
                    self.frame(
                        meshes, {**q, "camera": v, "out": str(Path(q["out"]) / str(i))}
                    )
                    for i, v in enumerate(q["views"])
                ]
            )
        return self.frame(meshes, q)

    @gpu_gate.scoped
    def frame(self, meshes, q):
        if "_frame_total" in q:
            from . import journal

            return journal.render(self, meshes, q)
        start = time.perf_counter()

        def check():
            if time.perf_counter() - start >= q.get("timeout", 120) or (
                "_deadline" in q and time.perf_counter() >= q["_deadline"]
            ):
                raise TimeoutError("frame timed out")
            if "cancel" in q and Path(q["cancel"]).exists():
                raise InterruptedError("cancelled")

        check()
        plan = preflight(meshes, q)
        wanted = channels(q)
        w, h = q.get("size", [640, 480])
        if not plan["fits_ram_estimate"]:
            raise MemoryError("estimated budget exceeded")
        c = fit(meshes, w, h, q.get("camera", self.scene.get("camera", {})))
        if "region" in q:
            if c["perspective"]:
                raise ValueError("region requires orthographic")
            x0, y0, x1, y1 = q["region"]
            up = np.asarray(c["up"])
            right = np.cross(np.subtract(c["target"], c["eye"]), up)
            delta = (
                ((x0 + x1 - w) * right / np.linalg.norm(right) + (h - y0 - y1) * up)
                * c["span"]
                / (2 * h)
            )
            for k in ("eye", "target"):
                c[k] = (c[k] + delta).tolist()
            c["span"] *= (y1 - y0) / h
            w, h = plan["size"]
        mode = q.get("mode", "solid")
        if mode not in capabilities()["modes"]:
            raise ValueError("unsupported mode")
        arrays, stats, reused, hits = {}, {}, 0, {}
        device = q.get("device", "cpu")
        native = q.get("_destination") is _DEVICE
        if native and mode != "solid":
            raise ValueError("device_frame is only available for solid mode")
        backend = "cpu"
        fallback = None
        studio = mode == "studio" and bool(wanted & {"rgb", "linear"})
        primary = (
            mode == "solid"
            and not wanted & {"hits", "visibility", "cap"}
            and "clip" not in q
            and (
                (meshes.opaque and not meshes.texture)
                if isinstance(meshes, Meshes)
                else all(
                    m["material"].get("kind") != "glass"
                    and m["material"].get("alpha", 1) == 1
                    and "texture" not in m["material"]
                    for m in meshes
                )
            )
        )
        if device == "cuda" and not (primary or studio):
            raise ValueError(
                "cuda requires studio color or solid opaque primary outputs without hits, cap or visibility"
            )
        use_gpu = device != "cpu" and (primary or studio)
        if (
            use_gpu
            and device == "auto"
            and not studio
            and (
                w * h < 65536
                or (plan["triangles"] < 2048 and not wanted <= {"rgb", "linear"})
                or "observation_id" in self.scene
                and not wanted <= {"rgb", "linear"}
            )
        ):
            use_gpu = False
            fallback = "small or precision-sensitive engineering frame"
        limit = q.get("vram_mb")
        if limit is not None and (type(limit) != int or limit <= 0):
            raise ValueError("invalid vram_mb")
        additional = plan["gpu_base_estimate_mb"]
        admission = None
        if use_gpu:
            admission = gpu_gate.acquire(check)
            if time.monotonic() - getattr(self, "_last_gpu", -1e6) > 3:
                self._devices = gpu_info()
                self._last_gpu = time.monotonic()
            free = self._devices[0]["free_mib"] if self._devices else 2048
            if primary:
                from .accelerate import incremental_mb

                additional = incremental_mb(meshes, self.gpu, plan, wanted)
            elif studio:
                from .studio import incremental_mb

                additional = incremental_mb(meshes, self.compiled, plan, c, q)
            resident_credit = plan["gpu_base_estimate_mb"] - additional
            limit = min(
                limit if limit is not None else 4096,
                max(0, free - 512) + resident_credit,
            )
        minimum = plan["gpu_base_estimate_mb"] + int(studio)
        if use_gpu and limit < minimum:
            if device == "cuda":
                raise MemoryError("GPU memory budget exceeded")
            use_gpu = False
            fallback = "GPU memory budget"
        if device == "auto" and not (primary or studio):
            fallback = "full geometry or unsupported preview mode"
        if use_gpu and primary:
            from .accelerate import trace

            try:
                arrays, stats, reused, hits = trace(
                    meshes, c, w, h, q, self.gpu, check, native=native
                )
                backend = "cuda-primary"
            except (ImportError, RuntimeError, MemoryError) as e:
                if device == "cuda":
                    raise
                fallback = str(e)
                self.gpu.clear()
        if native:
            check()
            if q.get("_stats_only"):
                return dict(camera=c, arrays=arrays)
            return dict(
                camera=c,
                size=[w, h],
                arrays=arrays,
                revision=self.revision,
                backend=backend,
                gpu_update=self.gpu.get("update"),
                acceleration_groups=self.gpu.get("acceleration_groups"),
                gpu_admission=admission,
                vram_budget_mb=limit,
                vram_increment_mb=additional,
                reused=reused,
                objects=len(meshes),
                ids=None
                if not q.get("include_ids", True)
                else list(meshes.by_id)
                if isinstance(meshes, Meshes)
                else [m["id"] for m in meshes],
                geometry_id=self._identity(meshes),
            )
        layout = q.get("object_table", "inline")
        if layout == "auto":
            layout = "indexed" if len(meshes) >= 256 else "inline"
        if backend == "cpu" and (not studio or wanted - {"linear", "rgb"}):
            arrays, stats, reused, hits = raster(
                meshes,
                c,
                w,
                h,
                q,
                self.fragments,
                check,
                binary_counts=layout != "inline" and len(meshes) >= 256,
            )
        if studio:
            if "clip" in q:
                raise ValueError("studio requires pre-cut geometry")
            if (
                meshes.texture
                if isinstance(meshes, Meshes)
                else any("texture" in m["material"] for m in meshes)
            ):
                raise ValueError("texture only in engineering modes")
            from .studio import render

            config = {
                **q,
                "_check": check,
                "_cache": self.compiled,
                "device": device if use_gpu else "cpu",
            }
            config["_gpu_base"] = plan["gpu_base_estimate_mb"]
            config["_gpu_limit"] = limit
            if "checkpoint_dir" in q or "_checkpoint_dir" in q:
                config["_geometry_id"] = self._identity(meshes)
            try:
                arrays["linear"] = render(meshes, c, w, h, config)
            except (RuntimeError, MemoryError) as e:
                if device != "auto" or not use_gpu or "on_pass" in q:
                    raise
                check()
                fallback = str(e)
                config["device"] = "cpu"
                arrays["linear"] = render(meshes, c, w, h, config)
            backend = config["_actual"] + "-studio"
            if use_gpu and backend == "cpu-studio" and not fallback:
                fallback = "CUDA unavailable"
        check()
        if "linear" in arrays and not np.isfinite(arrays["linear"]).all():
            raise RuntimeError("nonfinite color")
        folder = Path(q["out"])
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / ".incomplete"
        marker.touch()
        if "rgb" in wanted:
            if "rgb" not in arrays:
                source_rgb = arrays["linear"]
                if studio and q.get("denoise"):
                    from .finish import denoise

                    source_rgb = denoise(source_rgb, config, check)
                rgb = np.maximum(0, source_rgb * 2.0 ** q.get("exposure", 0))
                if mode == "studio":
                    rgb = np.clip(
                        rgb * (2.51 * rgb + 0.03) / (rgb * (2.43 * rgb + 0.59) + 0.14),
                        0,
                        1,
                    )
                arrays["rgb"] = np.rint(
                    255
                    * np.where(
                        rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055
                    ).clip(0, 1)
                ).astype("uint8")
            image = Image.fromarray(arrays["rgb"])
            draw = ImageDraw.Draw(image)
            for line in q.get("dimensions", []):
                pts = project(c, w, h, line)[:, :2]
                draw.line(list(map(tuple, pts)), fill="#ef6624", width=2)
                draw.text(
                    tuple(pts.mean(0)),
                    f"{np.linalg.norm(np.subtract(*line)):.3g} mm",
                    fill="#172638",
                )
            if q.get("axes"):
                origin = np.array(c["target"])
                pts = project(c, w, h, origin + np.eye(3) * c["span"] * 0.07)[:, :2] - [
                    w / 2 - 0.5,
                    h / 2 - 0.5,
                ]
                base = np.array([0.11 * h, 0.88 * h])
                for axis, offset, color in zip(
                    "XYZ", pts, ["#ce352a", "#228356", "#135bc2"]
                ):
                    draw.line([tuple(base), tuple(base + offset)], fill=color, width=2)
                    draw.text(tuple(base + offset * 1.2), axis, fill=color, anchor="mm")
            image.save(folder / "rgb.png")
            if "crop" in q:
                image.crop(q["crop"]).save(folder / "crop.png")
        storage = q.get("storage", "npz")
        save = np.savez_compressed if storage == "compressed" else np.savez
        selected = {k: v for k, v in arrays.items() if k in wanted}
        files = ["rgb.png"] if "rgb" in wanted else []
        if "crop" in q and "rgb" in wanted:
            files.append("crop.png")
        if storage == "npy":
            for k, v in selected.items():
                np.save(folder / k, v, allow_pickle=False)
                files.append(k + ".npy")
        elif selected and wanted != {"rgb"}:
            save(folder / "data", **selected)
            files.append("data.npz")
        if "hits" in wanted:
            save(folder / "hits", **hits)
            files.append("hits.npz")
        if "visibility" not in wanted:
            stats = {}
        check()
        visibility_index = None
        if isinstance(stats, np.ndarray):
            from .visibility import save as save_counts

            visibility_index = save_counts(folder, stats)
            files.append(visibility_index["file"])
            stats = {}
        if layout == "shared":
            lookup = q["_label_ref"]
            if lookup["count"] != len(meshes):
                raise ValueError("shared object count changed")
            objects = None
        elif layout == "indexed":
            lookup = object_index.write(folder, meshes, check)
            files.append(lookup["file"])
            objects = None
        else:
            objects = getattr(meshes, "summary", None)
            if objects is None:
                if hasattr(meshes, "catalog"):
                    objects = [{"id": name} for name in meshes.catalog.names]
                else:
                    objects = [object_index.summarize(m) for m in meshes]
                if isinstance(meshes, Meshes):
                    meshes.summary = objects
        source = {
            k: self.scene[k]
            for k in (
                "observation_id",
                "assembly_id",
                "pose_id",
                "positions",
                "design_id",
                "source",
                "time",
            )
            if k in self.scene
        }
        details = dict(
            scene_id=self.scene_id,
            scene_reused=self._store_hit,
            prepared=self._prepared,
            gpu_admission=admission,
            vram_budget_mb=limit if use_gpu else None,
            vram_increment_mb=additional if backend.startswith("cuda-") else None,
            outputs=sorted(wanted),
            storage=storage,
            object_table=layout,
            backend=backend,
            gpu_update=self.gpu.get("update") if backend == "cuda-primary" else None,
            acceleration_groups=self.gpu.get("acceleration_groups")
            if backend == "cuda-primary"
            else None,
            fallback=fallback,
            files=files,
            compiled_reused=bool(studio and config.get("_reused")),
            passes=config["_schedule"]["passes"] if studio else None,
            studio_plan=config["_schedule"] if studio else None,
        )
        meta = dict(
            **details,
            isolated=meshes is not self._meshes,
            geometry_scheme=2,
            geometry_id=self._identity(meshes),
            camera=c,
            size=[w, h],
            mode=mode,
            revision=self.revision,
            objects=objects,
            source=source,
            visibility=stats,
            settings={
                k: v
                for k, v in q.items()
                if not k.startswith("_")
                and k not in ("scene", "views", "on_pass", "timeline", "checkpoint_dir")
            },
        )
        if visibility_index:
            meta["visibility_index"] = visibility_index
        if "_publication" in q:
            stage, final = map(Path, q["_publication"])
            meta["settings"]["out"] = str(final / folder.relative_to(stage))
        if "timeline_frame" in q:
            snapshot = (
                timeline.reference(q["_timeline_digest"], q["timeline_frame"])
                if "_timeline_digest" in q
                else self.scene
            )
            (folder / "scene.json").write_bytes(store.canonical(snapshot))
            files.append("scene.json")
        if layout in ("indexed", "shared"):
            del meta["objects"]
            meta["object_index"] = lookup
            (folder / "frame.json").write_bytes(store.canonical(meta))
        elif len(meshes) >= 256 and isinstance(meshes, Meshes):
            # IDs and instance paths are unchanged across camera and motion
            # edits. Avoid encoding the full public table on every frame.
            meta.pop("objects")
            if not hasattr(meshes, "encoded_summary"):
                meshes.encoded_summary = store.canonical(objects)
            with (folder / "frame.json").open("wb") as stream:
                stream.write(store.canonical(meta)[:-1] + b',"objects":')
                stream.write(meshes.encoded_summary)
                stream.write(b"}")
        else:
            (folder / "frame.json").write_text(
                json.dumps(
                    meta, indent=2 if len(meshes) < 200 else None, allow_nan=False
                )
            )
        marker.unlink()
        return dict(
            **details,
            out=str(folder),
            camera=c,
            size=[w, h],
            revision=self.revision,
            reused=reused,
            objects=len(meshes),
            seconds=round(time.perf_counter() - start, 5),
            visibility=visibility_index["file"]
            if visibility_index
            else stats
            if len(stats) <= 12
            else "frame.json",
        )
