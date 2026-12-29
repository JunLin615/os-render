def adapt(data):
    if data["units"] != "mm" or data["coordinates"] != "world":
        raise ValueError("world mm required")
    scene = {
        k: data[k]
        for k in ("observation_id", "design_id", "assembly_id", "pose_id", "positions")
    }
    scene["objects"] = [
        dict(
            id=i["id"] or "$part",
            instance=i["id"],
            design_id=i["design_id"],
            vertices=i["vertices_mm"],
            triangles=i["triangles"],
            triangle_faces=i["triangle_faces"],
            faces=i["faces"],
            instance_path=i["instance_path"],
        )
        for i in data["instances"]
    ]
    return scene
