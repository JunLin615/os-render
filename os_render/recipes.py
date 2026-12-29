"""Small self-contained protocol examples for callers without a source tree."""

TOPICS = (
    "scene",
    "observe",
    "compare",
    "store",
    "queue",
    "dataset",
    "gpu",
    "studio",
    "recovery",
    "timeline",
)


def recipe(topic):
    if topic not in TOPICS:
        raise ValueError("use capabilities topic from " + ", ".join(TOPICS))
    model = {
        "objects": [
            {"id": "plate", "box": [8, 6, 1]},
            {
                "id": "post",
                "radius": 1,
                "height": 2,
                "translate": [2, 0, 1.5],
                "class_id": 7,
            },
        ]
    }
    camera = dict(
        eye=[0, 0, 18], target=[0, 0, 0], up=[0, 1, 0], span=8, perspective=False
    )
    draw = dict(
        op="render",
        camera=camera,
        size=[160, 128],
        outputs=["rgb", "depth", "object"],
        storage="npy",
        object_table="auto",
    )
    overview = dict(
        op="scan",
        targets=["plate", "post"],
        views=[camera, dict(view="iso")],
        device="auto",
        size=[192, 128],
        max_views=2,
        context_bytes=6000,
    )
    job = dict(draw, scene=model, device="auto", memory_mb=512, timeout=60)
    data = dict(
        topic=topic, entry=["serve"], encoding="UTF-8 JSON lines, one reply per line"
    )
    if topic == "scene":
        return dict(
            data,
            requests=[
                dict(op="validate", scene=model),
                dict(draw, out="out/scene"),
                dict(op="pick", out="out/scene", pixel=[117, 65]),
                dict(op="unload"),
            ],
            scene="Right-handed mm, CCW, zero-based triangles. Stable object id, optional parent, matrix 4x4 times column vector. OS Mech vertices are already in world space.",
            camera="eye, target, up, vertical span at target. Pixel centers are integers from top left. Depth in mm along optical axis. Only use picks with status ok.",
        )
    if topic == "observe":
        return dict(
            data,
            requests=[
                dict(op="load", scene=model),
                overview,
                dict(
                    op="query",
                    rays=[dict(origin=[2.1, 0.12, 12], direction=[0, 0, -1])],
                    layers=3,
                ),
                dict(
                    op="observe",
                    target="post",
                    out="out/look",
                    size=[192, 128],
                    max_images=2,
                    max_image_pixels=49152,
                    context_bytes=2048,
                ),
            ],
            inspect="Use results[].pick for geometric evidence. A not_seen result does not establish absence. Read manifest if truncated.",
            limits=dict(
                scan_targets=128,
                scan_views=64,
                query_rays=4096,
                query_device="cpu-float64",
            ),
        )
    if topic == "compare":
        return dict(
            data,
            requests=[
                dict(draw, scene=model, out="out/a"),
                dict(
                    op="pick",
                    out="out/a",
                    pixels=[[117, 65], [0, 0]],
                    report_dir="out/selections",
                ),
                dict(draw, patch={"post": dict(translate=[-2, 0, 1.5])}, out="out/b"),
                dict(op="compare", before="out/a", after="out/b", out="out/delta"),
            ],
            lock="Reuse the complete returned camera and size across revisions. bbox is [x0,y0,x1,y1) with exclusive upper bounds.",
            pick="Use one pixel or 1..4096 pixels. Compact frames require the original scene or a matching Session. Never choose between ambiguous candidates by array order.",
        )
    if topic == "store":
        return dict(
            data,
            requests=[
                dict(op="publish", scene=model, store="store"),
                dict(op="store_info", store="store"),
                dict(op="store_prune", store="store", dry_run=True, budget_mb=2048),
            ],
            transfer="Supply the first reply's scene unchanged as the scene field of each follow_up request.",
            follow_up=[
                dict(op="verify"),
                dict(op="prepare", spatial=True, memory_mb=1024),
                overview,
            ],
            policy="Use an immutable absolute local store. Read-only mappings are shared across processes. Publish a new scene after patching.",
            prune="Dry run by default. Only incompatible packs older than min_age_seconds (default 604800) are eligible. Pin cache_key values of other active installations via keep. Use dry_run=false to apply.",
            counts="verify.nodes (also objects) includes groups and hidden nodes. Compare verify.renderable_objects with validate.objects.",
        )
    if topic == "timeline":
        return dict(
            data,
            requests=[
                dict(
                    draw,
                    scene=model,
                    out="out/track",
                    snapshot_storage="delta",
                    object_table="shared",
                    timeline=[
                        {},
                        dict(patch={"post": dict(translate=[-2, 0, 1.5])}),
                        {},
                    ],
                ),
                dict(op="unload"),
                dict(
                    op="pick",
                    out="out/track/0",
                    scene="out/track/0/scene.json",
                    pixel=[117, 65],
                ),
                dict(op="compare", before="out/track/0", after="out/track/1"),
            ],
            context="Set context_bytes on the outer render request to bound its JSON reply. Read render.json via manifest if truncated.",
            replay="Keep timeline.bin and numbered subdirectories together. Read N/scene.json through scene input. Keep the original store available for handles. Use full for separate snapshots.",
        )
    if topic == "queue":
        return dict(
            data,
            entry=["queue", "client", "queue"],
            supervised_file=["queue","run","{shared_local_queue}","{request_json}"],
            input="A standalone request file. Scene paths are relative to it. Assets are relative to the scene. The queue manages out and checkpoint_dir.",
            recovery="Read the terminal job status. A WORKER_LOST with retry_scheduled=true means wait for this job.",
            requests=[
                dict(
                    op="apply",
                    agent="planner",
                    request=job,
                    broker=dict(workers=2, memory_mb=1024),
                ),
                dict(op="apply", agent="check", request=job),
                dict(
                    op="apply_many",
                    agent="inspection",
                    requests=[job, dict(job, seed=2)],
                ),
                dict(op="stats"),
            ],
            batch="apply_many with requests (1..256) waits for room, submits atomically and returns jobs in input order. Counts cover distinct IDs. Or submit_many then drive. Use the same absolute queue root per installation.",
            sharing="Set broker.share_seconds to serve compatible backlog after the caller's own jobs finish. Defaults to zero. No idle wait.",
            results="Only done is successful. apply verifies publication. Do not supply out in a queue request. Use job for status, history or cancel with agent.",
        )
    if topic == "dataset":
        return dict(
            data,
            requests=[
                dict(
                    job,
                    op="dataset",
                    count=3,
                    seed=42,
                    randomize=["camera", "exposure"],
                    mask_format="auto",
                    out="out/data",
                )
            ],
            labels="Zero is background. Label i+1 identifies frame object i. Read PNG16 or uint32 NPY according to mask_format. Use frame_objects(folder) for all object table layouts.",
        )
    if topic == "gpu":
        return dict(
            data,
            requests=[
                dict(op="devices"),
                dict(op="doctor", device="cuda"),
                dict(job, device="cuda", out="out/gpu"),
            ],
            requires="CUDA plus Studio wheels. Strict cuda never silently changes device. auto permits CPU fallback. Scan requires opaque untextured solids.",
            primary="Specify outputs and omit hits, visibility and cap. Use Session.device_frame for CUDA DLPack. include_ids=false saves copying the ID list.",
            scheduling="Pin worker processes with gpu_indices from devices. vram_mb estimates total cost, worker_limit_mb limits host memory only.",
            native_temp="On Windows inspect doctor.native_temp. If NATIVE_TEMP_PATH is reported, set OS_RENDER_JIT_DIR to an existing writable ASCII directory in the worker environment. Use os_render.drjit_backend() for direct Dr.Jit access.",
        )
    if topic == "studio":
        return dict(
            data,
            requests=[
                dict(
                    scene=model,
                    op="render",
                    mode="studio",
                    size=[256, 160],
                    device="auto",
                    spp=8,
                    seed=19,
                    tile_size=[128, 80],
                    checkpoint_dir="work/tiles",
                    outputs=["rgb", "linear"],
                    out="out/photo",
                )
            ],
            studio_rig=dict(eye=[6, -10, 8], target=[0, 0, 0], up=[0, 0, 1], span=8),
            lighting="By default Studio softboxes follow the camera. Add studio_rig to keep their position and scale fixed during camera moves.",
            reuse="Inspect studio_plan.scene_cache, shape_groups_reused, shape_groups_built and geometry_blocks_scanned. Reuse a loaded scene or a published handle.",
            requires="Install Studio. Resume with the same build, scene, camera, device and sampling plan. Prefer ordered_samples for reproducible accumulation.",
        )
    return dict(
        data,
        entry=["queue", "client", "queue"],
        requests=[
            dict(
                op="apply",
                agent="worker",
                retries=2,
                request=dict(job, views=[camera, dict(view="iso")]),
            ),
            dict(op="stats"),
        ],
        supervised_file=["queue", "run", "{shared_local_queue}", "{request_json}"],
        recovery="Repeat apply or drive an existing job to elect a broker. For WORKER_LOST or BROKER_LOST check retry_scheduled. Wait when true, otherwise resolve the cause and retry a failed job on the same build. Verify with status verify=true.",
        cleanup="Use reclaim with jobs and dry_run=true while the broker is idle. dry_run=false removes only scratch for verified done jobs.",
    )
