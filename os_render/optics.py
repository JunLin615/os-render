"""Read the nominal PCX subset of OS Optics optical_scene v3, in world mm."""

import numpy as np


def revolve(profile, n=96, half=False):
    """CCW closed (axial, radial) polygon around X. Half keeps Y >= 0."""
    angle = np.linspace(-np.pi / 2, np.pi / 2 if half else 3 * np.pi / 2, n + 1)
    x, r = np.array(profile, float).T[:, :, None]
    rings = np.stack(
        np.broadcast_arrays(x, r * np.cos(angle), r * np.sin(angle)), axis=2
    )
    if not half:
        rings[:, -1] = rings[:, 0]
    vertices, idx = np.unique(rings.reshape(-1, 3), axis=0, return_inverse=True)
    a = idx.reshape(len(profile), -1)
    b = np.roll(a, -1, axis=0)
    rows = [
        np.stack(t, axis=-1).reshape(-1, 3)
        for t in ((a[:, :-1], b[:, :-1], b[:, 1:]), (a[:, :-1], b[:, 1:], a[:, 1:]))
    ]
    if half:  # end polygons must be convex
        for col in (a[:, 0][::-1], a[:, -1]):
            rows.append(np.array([[col[0], j, k] for j, k in zip(col[1:-1], col[2:])]))
    faces = np.concatenate(rows)
    return vertices, faces[(np.diff(np.sort(faces), axis=1) > 0).all(axis=1)]


def _rotation(wxyz):
    w, x, y, z = np.array(wxyz) / np.linalg.norm(wxyz)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * w * skew + 2 * skew @ skew


def _ray(points, radius):
    vertices, triangles = [], []
    for a, b in zip(points, points[1:]):
        axis = np.subtract(b, a)
        length = np.linalg.norm(axis)
        if not length:
            continue
        axis /= length
        u = np.cross(axis, np.eye(3)[abs(axis).argmin()])
        u /= np.linalg.norm(u)
        v, f = revolve([(0, 0), (length, 0), (length, radius), (0, radius)], 6)
        triangles.extend((f + len(vertices)).tolist())
        vertices.extend((v @ [axis, u, np.cross(axis, u)] + a).tolist())
    if not vertices:
        raise ValueError("ray has no finite length")
    return vertices, triangles


def adapt(scene, rays=True, radius=0.035):
    if (
        scene["schema"],
        scene["schema_version"],
        scene["length_unit"],
        scene["frame"],
    ) != ("opensci.optical_simulation_scene", "3.0", "mm", "PROJECT_DESIGN_FRAME"):
        raise ValueError("expected OS Optics optical_scene 3.0, project design mm")
    objects = []
    for elem in scene["elements"]:
        g = elem["geometry"]
        if g["kind"] == "SOURCE_EMITTER":
            continue
        if (
            g.get("form") != "PLANO_CONVEX_LENS"
            or g.get("fidelity") != "SURFACE_PRESCRIPTION"
        ):
            raise ValueError(f"unsupported optic: {elem['element_id']}")
        first, last = g["surfaces"]
        if last.get("radius_mm") or first.get("radius_mm", 0) < g["edge_radius_mm"]:
            raise ValueError("expected convex sphere followed by plane")
        R = first["radius_mm"]
        r = np.linspace(g["edge_radius_mm"], 0, 17)
        x = first["vertex_z_mm"] + r * r / (R + np.sqrt(R * R - r * r))
        end = last["vertex_z_mm"]
        if x.max() >= end:
            raise ValueError("crossed surfaces")
        vertices, triangles = revolve([(end, 0), (end, r[0]), *zip(x, r)])
        pose = elem["pose"]
        world = (
            vertices[:, [1, 2, 0]] @ _rotation(pose["quaternion_wxyz"]).T
            + pose["position_mm"]
        )
        ior = next(
            m["refractive_index"]
            for m in scene["display_media"]
            if m["medium_id"].split(":")[-1] == g["media"][0]
        )
        objects.append(
            dict(
                id=elem["element_id"],
                vertices=world.tolist(),
                triangles=triangles.tolist(),
                source=elem,
                material=dict(
                    kind="glass",
                    color=[0.18, 0.76, 0.92],
                    roughness=0.015,
                    ior=ior,
                    alpha=0.36,
                ),
            )
        )
    if rays:
        for path in scene["beam_paths"]:
            for ray in [path["chief_ray"], *path["pupil_rays"]]:
                v, f = _ray(
                    ray["points_mm"], radius * (2 if ray is path["chief_ray"] else 1)
                )
                objects.append(
                    dict(
                        id=f"{path['path_id']}/{ray['ray_index']}",
                        vertices=v,
                        triangles=f,
                        source=dict(
                            path_id=path["path_id"],
                            wavelength_nm=path["wavelength_nm"],
                            final_power_W=path.get("final_power_W"),
                            ray=ray,
                            display_radius_mm=radius
                            * (2 if ray is path["chief_ray"] else 1),
                        ),
                        material=dict(
                            color=path["display_rgb"], kind="diffuse", emission=1.25
                        ),
                    )
                )
    return dict(
        objects=objects,
        source={
            key: scene[key]
            for key in ("engine_run", "project", "observation_planes", "view_notice")
        },
    )
