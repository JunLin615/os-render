"""Independent ray oracle, contention, corruption, invalidation and preview tests."""

import multiprocessing as mp
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from os_render import Session
from os_render.observe import handle, pixel_query
from os_render.scene import compile_scene, fit
from os_render.spatial import prepare, query

RAY = {"origin": [0.25, 0.11, 9], "direction": [0, 0, -1]}


def boxes():
    return compile_scene(
        {
            "objects": [
                {
                    "id": "core",
                    "box": [2, 2, 2],
                    "instance": "AA",
                    "design_id": "plate",
                    "triangle_faces": list(range(12, 24)),
                },
                {"id": "shell", "box": [4, 5, 6]},
            ]
        },
        {},
    )


def store(path, batch):
    for mesh in batch:
        for key in ("vertices", "triangles"):
            mesh[key].flags.writeable = False
    return SimpleNamespace(store_root=path, scene_id="fixed", _meshes=batch)


def worker(path, barrier, results):
    meshes = boxes()
    session = store(path, meshes)
    barrier.wait(timeout=20)
    index, info = prepare(session, meshes, {}, lambda: None)
    first = query(meshes, index, [RAY], 8, lambda: None)[0]
    results.put((info["cache"], first["count"], index.order.flags.writeable))
    barrier.wait(timeout=20)


def oracle(meshes, ray):
    """Moller-Trumbore in original mesh order, independent of the spatial index."""
    o = np.array(ray["origin"])
    d = np.array(ray["direction"]) / np.linalg.norm(ray["direction"])
    results = []
    for m in meshes:
        a, b, c = m["vertices"][m["triangles"]].transpose(1, 0, 2)
        u, v = b - a, c - a
        p = np.cross(d, v)
        q = np.cross(o - a, u)
        det = np.einsum("ij,ij->i", p, u)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.einsum("ij,ij->i", p, o - a) / det
            r = (q @ d) / det
            t = np.einsum("ij,ij->i", v, q) / det
        for j in np.flatnonzero(
            (abs(det) > 1e-12)
            & (s >= 0)
            & (r >= 0)
            & (s + r <= 1)
            & (t >= 0)
            & (t <= ray["max_distance_mm"])
        ):
            results.append((t[j], m["id"], j, [1 - s[j] - r[j], s[j], r[j]]))
    return sorted(results, key=lambda a: a[0])


class Spatial(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

    def test_random_double_precision(self):
        rng = np.random.default_rng(935)
        objects = []
        for i in range(3):
            points = rng.uniform(-1, 1, (150, 3))
            objects.append(
                {
                    "id": str(i),
                    "vertices": points,
                    "triangles": np.arange(len(points)).reshape(-1, 3),
                    "translate": [i * 0.5, 0, 0],
                }
            )
        meshes = compile_scene({"objects": objects}, {})
        index, _ = prepare(None, meshes, {}, lambda: None)
        rays = [
            {
                "origin": rng.uniform(-1, 1, 3),
                "direction": rng.normal(size=3),
                "max_distance_mm": rng.uniform(0.1, 3),
            }
            for _ in range(95)
        ]
        for ray, response in zip(rays, query(meshes, index, rays, 7, lambda: None)):
            truth = oracle(meshes, ray)
            self.assertEqual(len(truth), response["count"])
            self.assertEqual(min(len(truth), 7), len(response["hits"]))
            for ref, hit in zip(truth, response["hits"]):
                self.assertEqual((ref[1], ref[2]), (hit["id"], hit["triangle"]))
                self.assertAlmostEqual(ref[0], hit["distance_mm"], places=11)
                np.testing.assert_allclose(ref[3], hit["weights"], atol=1e-11)

    def test_deep_clip_original_identity_and_ties(self):
        # >128 front layers must not hide a hit behind a clip plane.
        objects = [
            {"id": str(i), "box": [4, 2, 0.01], "translate": [0, 0, 8 - i * 0.05]}
            for i in range(140)
        ]
        meshes = compile_scene({"objects": objects}, {}) + [boxes()[0]]
        index, _ = prepare(None, meshes, {}, lambda: None)
        self.assertGreater(
            query(meshes, index, [RAY], 1, lambda: None)[0]["count"], 128
        )
        camera = fit(meshes, 1, 1, {"eye": RAY["origin"], "target": [0.25, 0.11, 0]})
        meta = {
            "size": [1, 1],
            "camera": camera,
            "settings": {"clip": [0, 0, 1, 0]},
            "mode": "solid",
            "source": {"pose_id": "v1"},
        }
        hit = pixel_query(meshes, meta, [0, 0])
        self.assertEqual(
            (hit["id"], hit["instance"], hit["pose_id"]), ("core", "AA", "v1")
        )
        self.assertEqual(hit["face"], 12 + hit["triangle"])
        self.assertAlmostEqual(hit["depth"], 10)
        tri = meshes[-1]["vertices"][meshes[-1]["triangles"][hit["triangle"]]]
        np.testing.assert_allclose(hit["weights"] @ tri, hit["mesh_point_mm"])
        meta["settings"]["cap"] = True
        with self.assertRaises(ValueError):
            pixel_query(meshes, meta, [0, 0])
        same = [boxes()[0] for _ in range(50)]
        for i, m in enumerate(same):
            m["id"] = str(i)
        index, _ = prepare(None, same, {}, lambda: None)
        result = query(same, index, [RAY], 1, lambda: None)[0]
        self.assertEqual(
            (result["reason"], result["hits"][0]["id"], result["count"]),
            ("tie", "0", 100),
        )

    def test_large_coordinates_and_finite_distance(self):
        shift = 2**32
        scene = {
            "objects": [
                {
                    "id": "foil",
                    "box": [1, 1, 1 / 128],
                    "translate": [shift] * 3,
                    "material": {"alpha": 0.5},
                }
            ]
        }
        s = Session()
        ray = {
            "origin": [shift + 0.2, shift + 0.1, shift + 4],
            "direction": [0, 0, -1e-200],
        }
        result = s.request(
            {
                "op": "query",
                "scene": scene,
                "rays": [ray, {**ray, "max_distance_mm": 3}],
            }
        )["results"]
        self.assertAlmostEqual(result[0]["hits"][0]["distance_mm"], 4 - 1 / 256)
        self.assertEqual(result[0]["reason"], "transparent")
        self.assertEqual(result[1]["status"], "miss")

    def test_concurrent_publication(self):
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(2)
        results = ctx.Queue()
        children = [
            ctx.Process(target=worker, args=(self.path, barrier, results))
            for _ in range(2)
        ]
        for proc in children:
            proc.start()
        for proc in children:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            self.assertEqual(proc.exitcode, 0)
        got = sorted(results.get(timeout=5) for _ in children)
        self.assertEqual(got, [("created", 4, False), ("mmap", 4, False)])
        self.assertEqual(len(list((self.path / "spatial").glob("*.bvh"))), 1)

    def test_cache_subset_mutation_and_corruption(self):
        meshes = boxes()
        meshes[0]["vertices"] = np.asfortranarray(meshes[0]["vertices"])
        session = store(self.path, meshes)

        def get(batch):
            index, info = prepare(session, batch, {}, lambda: None)
            return info["cache"], query(batch, index, [RAY], 1, lambda: None)[0][
                "count"
            ]

        self.assertEqual(get(meshes), ("created", 4))
        self.assertEqual(get(meshes), ("memory", 4))
        session._spatial = None
        path = next((self.path / "spatial").glob("*.bvh"))
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        self.assertEqual(get(meshes), ("created", 4))
        self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(get(meshes[:1]), ("created", 2))
        self.assertEqual(get(meshes), ("mmap", 4))
        meshes[0]["vertices"] = meshes[0]["vertices"].copy()
        meshes[0]["vertices"] += 100
        self.assertEqual(get(meshes), ("created", 2))
        session.scene_id = None
        self.assertEqual(get(meshes), ("built", 2))
        session._spatial = None

    def test_cancellation_and_budget(self):
        meshes = boxes()
        session = store(self.path, meshes)

        def cancel():
            if list((self.path / "spatial").glob("*.tmp")):
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            prepare(session, meshes, {}, cancel)
        self.assertFalse(list((self.path / "spatial").glob("*.tmp")))
        self.assertFalse(list((self.path / "spatial").glob("*.bvh")))
        with self.assertRaises(MemoryError):
            prepare(None, meshes, {"memory_mb": 0}, lambda: None)
        with self.assertRaises(TimeoutError):
            pixel_query(
                meshes,
                {"camera": fit(meshes, 1, 1, {}), "settings": {}, "size": [1, 1]},
                [0, 0],
                options={"timeout": 0},
            )

    def test_probe_parity(self):
        s = Session()
        s.request({"op": "load", "scene": {"objects": [m["source"] for m in boxes()]}})
        reports = []
        for method in ("bvh", "raster"):
            r = handle(
                s,
                s._compile(),
                {
                    "op": "observe",
                    "probe_backend": method,
                    "probes": 4,
                    "target": "core",
                    "out": str(self.path / method),
                    "size": [61, 53],
                    "probe_size": 43,
                    "max_images": 1,
                    "context_bytes": 20000,
                },
            )
            reports.append(r)
            self.assertEqual(r["views"][0]["action"], "cut")
        for a, b in zip(*[r["candidates"] for r in reports]):
            self.assertEqual((a["pixels"], a["blockers"]), (b["pixels"], b["blockers"]))

    def test_dense_area_sampling(self):
        # Tiny triangles in a planar square, almost all invisible at pixel centres.
        nx = 64
        y, x = np.mgrid[: nx + 1, : nx + 1]
        v = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        base = np.arange(nx * nx)
        base += base // nx
        f = np.vstack(
            (
                np.column_stack([base, base + 1, base + nx + 2]),
                np.column_stack([base, base + nx + 2, base + nx + 1]),
            )
        )
        s = Session()
        r = s.request(
            {
                "op": "observe",
                "scene": {
                    "objects": [
                        {"id": "foil", "vertices": v.tolist(), "triangles": f.tolist()}
                    ]
                },
                "target": "foil",
                "probe_backend": "bvh",
                "probe_size": 16,
                "size": [32, 32],
                "probes": 4,
                "max_images": 1,
                "out": str(self.path / "dense"),
                "context_bytes": 20000,
            }
        )
        self.assertEqual(r["coverage_test"], "sample_rays")
        self.assertEqual(r["estimated_coverage"], 1.0)

    def test_overfull_leaf_batches_and_clip(self):
        tri = np.tile(np.array([[0, 1, 2]]), (32775, 1))
        mesh = {
            "id": "repeat",
            "vertices": np.array([[-1.0, -1.0, 0], [2.0, -1.0, 0], [-1.0, 2.0, 0]]),
            "triangles": tri,
            "material": {},
            "source": {},
        }
        index, _ = prepare(None, [mesh], {}, lambda: None)
        result = query([mesh], index, [RAY, RAY], 3, lambda: None)
        for r in result:
            self.assertEqual(r["count"], len(tri))
            self.assertEqual(r["reason"], "tie")
            self.assertEqual([h["triangle"] for h in r["hits"]], [0, 1, 2])
        self.assertEqual(
            query([mesh], index, [RAY], 1, lambda: None, clip=[0, 0, 1, -1])[0][
                "status"
            ],
            "miss",
        )
