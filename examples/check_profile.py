"""Run without a device for scheduling checks. --cuda exercises independent clients."""

import argparse
import hashlib
import itertools
import json
import os
import random
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def matrix_checks(mod):
    """Check budget arithmetic and the winner against an independent ranked list."""
    plan = mod["plan"]
    choose = mod["choose"]
    request = mod["dispatch"]("capabilities")["example"]["request"]
    rng = random.Random(184802)
    counts = dict(plans=0, no_pilots=0, budget_skips=0, rejected=0, decisions=0)
    for n in [1, 2, 3, 10, 120, 512]:
        request.pop("camera", None)
        request["views"] = [dict(view="iso")] * n
        for spp, rep, ordered, ceiling, fraction, explicit in itertools.product(
            [1, 4, 32, 16777216],
            [1, 2, 8],
            [False, True],
            [None, 2**18, 2**22, 2**28],
            [None, 0.0, 0.1, 1.0, 10.0],
            [True, False],
        ):
            q = dict(request, spp=spp, ordered_samples=ordered)
            if ceiling is not None:
                q["max_batch_samples"] = ceiling
            hi = ceiling or 2**28
            candidates = (
                [rng.randint(1, hi) for _ in range(7)]
                if explicit
                else [2400000, 4194304, 6000000, 12000000]
            )
            choices = {x for x in candidates if x <= hi} | {ceiling or 4194304}
            case = plan(
                q,
                repeats=rep,
                caps=candidates if explicit else None,
                max_pilot_fraction=fraction,
            )
            counts["plans"] += 1
            assert (
                case["caps"][0] == (ceiling or 4194304)
                and set(case["caps"]) == choices
                and len(case["caps"]) == len(choices)
            )
            overhead = len(choices) * rep * min(3, n) * 64000 * (spp + 1)
            total = n * 64000 * spp
            assert (
                case["proposed_samples"] == overhead
                and case["production_samples"] == total
            )
            skip = ordered or spp == 1 or len(choices) == 1
            if not skip and fraction is not None and overhead > total * fraction:
                skip = True
                assert case["skip"] == "over pilot fraction"
                counts["budget_skips"] += 1
            actual = 0 if skip else overhead
            assert case["primary_samples"] == actual and (case["jobs"] == 0) == skip
            assert len(set(case["indices"])) == min(n, 3) and max(case["indices"]) < n
            assert case["fits"] == (actual <= 2000000000)
            upper = actual + total * (1 if skip else 2)
            assert case["qualify_samples_upper_bound"] == upper
            reference = mod["_budget"](case, total, "reference")
            assert reference["action"] == "reference" and reference["reserved"] == total
            assert mod["_budget"](case, total - 1, "reference")["action"] == "reject"
            full = mod["_budget"](case, upper, "reject")
            assert (full["action"] != "reject") == case["fits"]
            counts["no_pilots"] += int(skip)
            counts["rejected"] += int(not case["fits"])
    config = plan(
        request, views=[0, 23, 47], repeats=1, max_mae=1, max_delta=32, min_saving=0.1
    )
    for _ in range(4096):
        entries = []
        allowed = []
        rank = 0
        for c in config["caps"]:
            rows = []
            for idx in config["indices"]:
                base = c == config["reference"]
                r = dict(
                    repeat=0,
                    view=idx,
                    cap=c,
                    seconds=1,
                    relative=1 if base else rng.randrange(4, 12) / 10,
                    passes=1 if base else rng.choice([1, 1, 2]),
                    tile_size=[160, 180],
                    estimate_mb=1048,
                    restored_samples=0 if base or rng.random() > 0.04 else 1,
                    compiled_reused=base or rng.random() > 0.04,
                    max_delta=0 if base else rng.randrange(40),
                    mae=0 if base else rng.random() * 1.23,
                )
                rows.append(r)
            rank += 1
            score = sorted(r["relative"] for r in rows)[1]
            if (
                score <= 0.9
                and any(r["passes"] > 1 for r in rows)
                and all(
                    r["compiled_reused"]
                    and not r["restored_samples"]
                    and r["max_delta"] <= 32
                    and r["mae"] <= 1
                    for r in rows
                )
            ):
                allowed.append((score, rank, c))
            entries.extend(rows)
        rng.shuffle(entries)
        actual = choose(config, entries)
        expected = min(allowed)[2] if allowed else config["reference"]
        assert actual["cap"] == expected and actual["changed"] == bool(allowed)
        counts["decisions"] += 1
    return counts


def check_decisions(script):
    mod = runpy.run_path(str(script))
    choose = mod["choose"]
    plan = mod["plan"]
    example = mod["dispatch"]("capabilities")["example"]
    request = example["request"]
    large = dict(
        request,
        size=[1024, 1024],
        max_pixels=1048576,
        views=[request["camera"]] * 8,
        spp=1024,
    )
    large.pop("camera")
    assert not plan(large)["fits"]
    assert (
        plan(large, views=[0, 7], repeats=1, caps=[1024])["primary_samples"]
        == 4 * 1025 * 1048576
    )
    assert plan(dict(request, ordered_samples=True))["jobs"] == 0
    budget = plan(request, max_pilot_fraction=0.1)
    assert (
        budget["skip"] == "over pilot fraction"
        and budget["jobs"] == budget["primary_samples"] == 0
    )
    assert budget["production_samples"] < budget["proposed_samples"]
    assert plan(request, max_pilot_fraction=9)["jobs"] == 8
    assert plan(dict(request, passes=request["spp"]))["primary_samples"] == 0
    ceiling = dict(request, max_batch_samples=256000)
    assert plan(ceiling)["caps"] == [256000]
    refused = 0
    for q, params in (
        (ceiling, dict(caps=[256001])),
        (request, dict(views=[0, 0])),
        (request, dict(views=[True])),
        (request, dict(max_mae=-1)),
        (request, dict(repeats=0)),
        (dict(request, out="other"), {}),
        (dict(request, device="auto"), {}),
        (dict(request, ordered_samples=1), {}),
        (dict(request, outputs=["object"]), {}),
        (dict(request, memory_mb=0), {}),
        (dict(request, vram_mb=False), {}),
        (dict(request, object_table="shared"), {}),
        (dict(request, checkpoint_every=0), {}),
    ):
        try:
            plan(q, **params)
        except ValueError:
            refused += 1
        else:
            raise AssertionError(params)
    config = plan(request, caps=[128000])

    def row(repeat, cap, seconds, passes):
        return dict(
            repeat=repeat,
            view=0,
            cap=cap,
            seconds=seconds,
            relative=seconds,
            passes=passes,
            tile_size=request["size"],
            estimate_mb=512,
            restored_samples=0,
            compiled_reused=True,
            max_delta=0,
            mae=0.0,
        )

    ref = [row(i, config["reference"], 1.0, 1) for i in range(2)]
    trials = [row(i, 128000, 0.6, 4) for i in range(2)]
    assert choose(config, ref + trials)["changed"]
    for key, value in [
        ("restored_samples", 1),
        ("compiled_reused", False),
        ("max_delta", 33),
        ("mae", 1.01),
        ("relative", 0.91),
        ("passes", 1),
    ]:
        assert not choose(config, ref + [dict(t, **{key: value}) for t in trials])[
            "changed"
        ]
    assert not choose(config, [dict(r, compiled_reused=False) for r in ref] + trials)[
        "changed"
    ]
    try:
        choose(config, ref + trials[1:])
    except ValueError:
        refused += 1
    else:
        raise AssertionError("missing trial accepted")
    return dict(rejections=refused, guarded=7, matrix=matrix_checks(mod))


def check_gpu(script, root, clients, unpacked):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-I", "-B"]
    if unpacked:
        command.extend(["-S", str(script), "--unpacked", str(unpacked.resolve())])
    else:
        command.append(str(script))

    def send(message, bad=False):
        proc = subprocess.run(
            command,
            input=("\ufeff" + json.dumps(message, ensure_ascii=False)).encode(),
            capture_output=True,
            timeout=240,
            cwd=root,
        )
        if proc.returncode != (2 if bad else 0):
            raise RuntimeError((proc.stdout + proc.stderr)[-1500:])
        reply = json.loads(proc.stdout)
        if bad:
            assert reply["code"] == "PROFILE_FAILED"
            return reply
        return reply["result"]

    def many(msg):
        with ThreadPoolExecutor(max_workers=clients) as pool:
            return list(
                pool.map(lambda i: send(dict(msg, agent=f"进程 {i}")), range(clients))
            )

    msg = send({"op": "capabilities"})["example"]
    msg.update(root="共享 场景", max_delta=0, max_mae=0, caps=[128000, 256000, 8000000])
    config = send(msg)
    assert config["jobs"] == 8 and config["frames"] == 16
    msg.update(op="profile")
    assert "max_samples" in send(dict(msg, max_samples=1), True)["message"]
    base = root / msg["root"]
    assert not base.exists()
    p = config["production_samples"]
    bound = config["qualify_samples_upper_bound"]
    assert bound == 2 * p + config["primary_samples"]
    qualify = dict(msg, op="qualify", max_total_samples=bound)
    for n, behavior in ((p - 1, "reference"), (bound - 1, "reject")):
        assert (
            "max_total_samples"
            in send(dict(qualify, max_total_samples=n, on_budget=behavior), True)[
                "message"
            ]
        )
    assert not base.exists()
    for limit, on_budget, expect in (
        (p, "reference", "reference"),
        (p, "reject", "reject"),
        (bound, "reject", "qualify"),
    ):
        estimate = send(
            dict(qualify, op="plan", max_total_samples=limit, on_budget=on_budget)
        )
        assert estimate["qualification"]["action"] == expect and not base.exists()
    trials = many(msg)
    assert len({t["profile"] for t in trials}) == 1
    t = trials[0]
    assert sum(s["accepted"] for s in trials) == 8
    assert sum(s["duplicates"] for s in trials) == 8 * (clients - 1)
    assert not t["changed"] and t["cap"] == config["reference"]
    assert not t["trials"][-1]["different_schedule"]
    path = Path(t["profile"])
    data = json.loads(path.read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem
    assert {k: v for k, v in data["request"].items() if k != "scene"} == {
        k: v for k, v in msg["request"].items() if k != "scene"
    }
    assert len({r["job"] for r in data["measurements"]}) == 8
    for r in data["measurements"]:
        assert r["compiled_reused"] and r["estimate_mb"] <= msg["request"]["vram_mb"]
    cached = send(dict(msg, max_delta=2))
    assert (
        cached["accepted"] == 0
        and cached["duplicates"] == 8
        and not cached["broker_runs"]
    )
    fixed = send(dict(msg, request=dict(msg["request"], ordered_samples=True)))
    skipped = send(dict(msg, max_pilot_fraction=0.1))
    assert skipped["reason"] == "over pilot fraction" and not skipped["broker_runs"]
    assert not skipped["changed"] and not skipped["primary_samples"]
    assert (
        not fixed["changed"]
        and not fixed["primary_samples"]
        and not fixed["broker_runs"]
    )
    assert (
        "max_batch_samples"
        not in json.loads(Path(fixed["profile"]).read_bytes())["request"]
    )
    corrupt = path.with_name("a" * 64 + ".json")
    corrupt.write_bytes(path.read_bytes() + b" ")
    assert "integrity" in send(dict(op="apply", profile=str(corrupt)), True)["message"]
    data["hardware"]["driver"] += "-other"
    body = json.dumps(data).encode()
    different = path.with_name(hashlib.sha256(body).hexdigest() + ".json")
    different.write_bytes(body)
    assert "mismatch" in send(dict(op="apply", profile=str(different)), True)["message"]
    apply = dict(op="apply", profile=str(path))
    audit = dict(op="audit", profile=str(path))
    assert "apply" in send(audit, True)["message"]
    runs = many(apply)
    assert len({r["job"] for r in runs}) == 1 and all(r["attempt"] == 1 for r in runs)
    assert sum(r["duplicate"] for r in runs) == clients - 1
    assert not send(apply)["broker_runs"]
    checked = send(audit)
    assert not checked["compared"] and checked["selected"] == "reference"
    assert checked["job"] == runs[0]["job"]
    assert send(dict(apply, reference=True))["job"] == checked["job"]
    qualified = many(qualify)
    for r in qualified:
        assert r["budget"]["nominal_samples"] == config["primary_samples"] + p
        assert r["profile"] == str(path) and r["job"] == checked["job"]
        assert (
            not r["pilot"]["accepted"] and not r["stages"]["reference"]["broker_runs"]
        )
    fallback = send(dict(qualify, on_budget="reference", max_total_samples=p))
    assert fallback["budget"]["reference_only_due_to_budget"]
    assert (
        fallback["budget"]["nominal_samples"] == p
        and not fallback["pilot"]["primary_samples"]
    )
    assert fallback["job"] == checked["job"]
    output = Path(runs[0]["out"])
    frame = json.loads((output / "frame.json").read_bytes())
    assert (
        frame["backend"] == "cuda-studio"
        and frame["studio_plan"]["spp"] == msg["request"]["spp"]
    )
    return dict(
        clients=clients,
        accepted=8,
        duplicates=8 * (clients - 1),
        production=1,
        qualified=len(qualified),
        budget_rejected=2,
        budget_fallback=True,
        verified_reference=True,
        reused=clients - 1,
        attempts=1,
        backend=frame["backend"],
        samples=config["primary_samples"],
        gpu=data["hardware"]["name"],
        broker_runs=sum(t["broker_runs"] for t in trials),
        profile_sha256=path.stem,
        rgb_sha256=hashlib.sha256((output / "rgb.png").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--script", type=Path, default=Path(__file__).with_name("studio_profile.py")
    )
    parser.add_argument("--cuda", type=Path, metavar="NEW_ROOT")
    parser.add_argument("--clients", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--unpacked", type=Path)
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    result = check_decisions(args.script)
    if args.cuda:
        result.update(
            check_gpu(args.script.resolve(), args.cuda, args.clients, args.unpacked)
        )
        (args.cuda / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
