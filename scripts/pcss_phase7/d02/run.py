"""D02 Q1 spatial pretraining. Entry through the Phase 7 GPU supervisor only."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

from scripts.pcss_phase7.stages.inputs import BASE, PREFIX
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from . import plan, recovery, transfer, volume

ENVIRONMENT = "7e123028b75832b5f4e29fa3a0c4af5ae2032d91f91f6cb87acbb597ddf7f272"


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("l1", "smoke", "formal", "resume"))
    cli.add_argument("--task", choices=plan.TASKS, required=True)
    cli.add_argument("--trial", required=True)
    cli.add_argument("--commit", required=True)
    cli.add_argument("--l1")
    cli.add_argument("--gate")
    cli.add_argument("--resume-pin")
    args = cli.parse_args()
    require(os.environ["PYTHONHASHSEED"] == "42" and re.fullmatch(r"smoke[0-9]{2}", args.trial)
            and int(args.trial[-2:]) > 0 and re.fullmatch("[a-f0-9]{40}", args.commit)
            and (args.stage == "l1") == (args.l1 is None)
            and (args.stage in ("formal", "resume")) == (args.gate is not None)
            and (args.stage == "resume") == (args.resume_pin is not None), "Stage contract")
    for pin in (args.l1, args.gate, args.resume_pin):
        require(pin is None or re.fullmatch("[a-f0-9]{64}", pin), "Receipt digest required")
    args.arm = "pre"
    return args


def define(args):
    from scripts.pcss_phase7.engine import downstream
    from tools.pcss_phase5.run import profile
    spec = downstream.SLOTS[args.task]
    require(spec["kind"] == "P2000" and spec["seed"] == 42 and spec["arm"] == args.arm, "Independent P2000")
    cfg = profile()
    environment = recovery.pinned(Path(cfg["environment"]), ENVIRONMENT)
    require(environment["status"] == "PASS" and Path(sys.prefix) == Path(environment["layout"])
            and sha256(cfg["coco_path"]) == cfg["coco_sha256"] and not cfg["test_authorized"]
            and sha256(cfg["class_weights_path"]) == cfg["class_weights_sha256"] == plan.WEIGHTS
            and sha256(PREFIX["path"]) == PREFIX["sha256"], "Environment or frozen resources")
    return dict(schema="P7_D02_TRAIN_V1", task=args.task, trial=args.trial, assignment=spec, seed=42,
                commit=args.commit, implementation=downstream.sources(), environment=ENVIRONMENT,
                storage=volume.route(args.task),
                initial=plan.INITIAL, prefix=PREFIX["sha256"], weights=plan.WEIGHTS,
                strategy="A_only" if args.task == "D02AP" else "A_minus_stopgrad_N",
                selection="first 2000 nonempty strict Q1 steps", population=plan.PIN,
                l1_packets=list(plan.L1), trainable=list(transfer.ALLOWED)+["pcss_decoder."],
                decoder=[64, 32, 7], foreground=list(plan.CLASSES), factor=1.3, aligned=True,
                roi=[16, 16], sample_ratio=2, objective="weighted_CE_plus_Dice_over_valid_ROIs",
                moments="A_only", updates=2000, checkpoint=100, dtype="FP32", tf32=False,
                offload=[0, 1], optimizer="AdamW", betas=[.9, .999], eps=1e-8, decay=.01, clip=10.,
                warm=100, lr=[1e-6, 1e-4, 1e-6], scheduler="linear_warmup_cosine",
                workers=5, tensor_budget_mib=6144, split="TRAIN", VAL=0, TEST=0)


def gate(args, home, protocol):
    from scripts.pcss_phase7.engine import downstream
    l1 = home/("l1_"+args.trial[-2:])
    smoke = home/args.trial
    formal = home/"formal"
    if args.stage != "resume":
        require(not formal.exists() and not (home/"CLAIM.json").exists(), "Slot already claimed")
    if args.stage == "l1":
        return l1, protocol, None
    decision = recovery.pinned(l1/"L1.json", args.l1)
    require(decision["status"] == "PASS_L1" and decision["task"] == args.task
            and decision["policy"] == digest(protocol) and decision["VAL"] == decision["TEST"] == 0
            and decision["updates"] == 0 and not any(decision["guard"].values())
            and [r["source"] for r in decision["rows"]] == list(plan.L1)
            and not any(r["adamw_calls"] for r in decision["rows"])
            and recovery.pinned(l1/"POLICY.json", decision["document"]) == protocol, "L1 evidence")
    policy = dict(**protocol, l1=args.l1, identity=decision["identity"], stream=decision["population"])
    if args.stage == "smoke":
        args.mounts = volume.preflight(smoke, 34*volume.MiB)
        return smoke, policy, None
    result = recovery.pinned(smoke/"DONE.json", args.gate)
    require(result["stage"] == "smoke" and result["status"] == "PASS_D02" and result["task"] == args.task
            and result["policy"] == digest(policy) and result["effective_updates"] == 3
            and result["population"] == plan.PIN and result["VAL"] == result["TEST"] == 0
            and not any(result["guard"].values()) and result["formal_updates"] == 0
            and recovery.pinned(smoke/"POLICY.json", result["document"]) == policy
            and sha256(smoke/"steps.jsonl") == result["steps"]
            and sha256(smoke/"smoke_prefix_only.pt") == result["prefix"], "Smoke evidence")
    proof = recovery.pinned(smoke/"RESUME.json", result["recovery"])
    receipt, _ = recovery.latest(smoke, result["latest"], digest(policy), smoke=True)
    require(receipt["step"] == 3 and proof["status"] == "PASS"
            and proof["direct"] == proof["restored"] == receipt["state"] == result["first3_state"]
            and result["transfer"]["stage"] == "smoke" and result["smoke_rejected"], "Continuation proof")
    weight = volume.allowance(receipt["bytes"])
    if args.stage == "formal":
        args.mounts = volume.preflight(formal, weight)
        downstream.charge(args, policy, args.mounts["system_min"])
    else:
        prior, _ = recovery.latest(formal, args.resume_pin, digest(policy))
        args.mounts = volume.preflight(formal, weight, prior["step"]//100+1, resume=True)
    claim = json.loads((home/"CLAIM.json").read_bytes())
    require(claim["budget"] == downstream.PIN and claim["gate"] == args.gate
            and claim["policy_sha256"] == digest(policy) and claim["task"] == args.task
            and claim["assignment"] == downstream.SLOTS[args.task] and claim["arm"] == args.arm
            and claim["trial"] == args.trial, "Missing original charge")
    return formal, policy, result


def session_folder(args, out, policy):
    require(out.resolve() == out and out.parent == BASE/args.task, "Fresh dedicated run")
    if args.stage != "resume":
        out.mkdir(exist_ok=False)
        write_json_exclusive(out/"POLICY.json", policy)
        if args.stage != "l1":
            (out/"checkpoints").mkdir()
    else:
        require(not (out/"DONE.json").exists() and json.loads((out/"POLICY.json").read_bytes()) == policy
                and shutil.disk_usage(BASE).free >= volume.SYSTEM_MIN, "Resume scope")
    folders = sorted(out.glob("s[0-9][0-9]"))
    require(len(folders) < 99 and all(f.name == f"s{i:02d}" for i, f in enumerate(folders, 1)), "Session IDs")
    session = out/f"s{len(folders)+1:02d}"
    session.mkdir()
    mounts = volume.open_session(out, session, args.mounts) if args.stage != "l1" else None
    write_json_exclusive(session/"START.json", dict(stage=args.stage, lease=os.environ["P7_TOKEN"],
                         policy=digest(policy), resume=args.resume_pin, begin_ns=time.time_ns(), mounts=mounts))
    return session


def run_step(train, packet, task, index, *, measure=False):
    from . import objective
    import torch
    torch.cuda.reset_peak_memory_stats()
    row, elapsed = objective.step_once(*train[:3], *packet, task, index, measure=measure)
    return dict(**row, seconds=elapsed, allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())


def probe_l1(args, session, train, qualification, scheduled):
    import torch
    from scripts.pcss_phase6b.distill import run as kd
    from . import feed, objective
    requested = [item for item in scheduled if item["step"] in plan.L1]
    examples = feed.packets(session/"in", qualification, requested)
    model, opt, _, identity = train
    original = kd.tree_hash(model.state_dict())
    buffers = [(v, v.detach().clone()) for v in model.buffers()]
    rng = kd.get_rng()
    rows = []
    for packet in examples:
        row = run_step(train, packet, args.task, 1, measure=True)
        with torch.no_grad():
            for buf, saved in buffers:
                buf.copy_(saved)
        kd.restore_rng(rng)
        objective.check_state(model, opt, identity, 0)
        require(kd.tree_hash(model.state_dict()) == original and all(p.grad is None for p in model.parameters()),
                "L1 changed E0")
        rows.append(row)
        print("D02_L1", row["source"], row["rois"], row["loss"], row["grad"], row["allocated"], flush=True)
    require([r["source"] for r in rows] == list(plan.L1) and max(r["rois"] for r in rows) == 21
            and max(r["normal_slots"] for r in rows) == 15 and not any(r["adamw_calls"] for r in rows),
            "Missing stress packets")
    return rows

def smoke(args, out, session, train, qualification, scheduled, policy_sha):
    from scripts.pcss_phase6b.distill import run as kd
    from . import feed, objective
    packets = feed.packets(session/"in", qualification, scheduled[:3])
    extra, = feed.packets(session/"restart", qualification, scheduled[2:3])
    require(packets[-1][2] == extra[2], "Independent TRAIN reload changed the next step")
    history = []
    previous, initial = recovery.checkpoint(out, session, policy_sha, train, history, scheduled, None)
    for n in range(2):
        history.append(run_step(train, packets[n], args.task, n+1))
    boundary, _ = recovery.checkpoint(out, session, policy_sha, train, history, scheduled, previous)
    history.append(run_step(train, packets[-1], args.task, 3))
    direct = kd.tree_hash(recovery.snap(*train[:2], policy_sha, 3))
    trial = objective.make()
    require(trial[-1] == train[-1], "Independent E000 rebuild differed")
    import random
    import numpy as np
    import torch
    random.random()
    np.random.random()
    torch.rand(1)
    torch.rand(1, device=kd.DEVICE)
    prefix = recovery.restore(out, boundary, policy_sha, trial, scheduled, smoke=True)
    repeated = run_step(trial, extra, args.task, 3)
    restored = kd.tree_hash(recovery.snap(*trial[:2], policy_sha, 3))
    require(prefix == history[:2] and recovery.fixed(repeated) == recovery.fixed(history[-1])
            and direct == restored, "U2 to U3 continuation mismatch")
    previous, sig = recovery.checkpoint(out, session, policy_sha, train, history, scheduled, boundary)
    require(sig == direct, "Unstable smoke state")
    evidence = dict(status="PASS", direct=direct, restored=restored, checkpoint=boundary,
                    independently_loaded_source=6, trace=repeated["receipt"], replay_calls=1, perturbed_rng=True)
    proof = write_json_exclusive(out/"RESUME.json", evidence)
    return history, previous, dict(first3_state=sig, first3_rows=digest([recovery.fixed(r) for r in history]),
                                  e0=initial, recovery=proof["sha256"])


def formal(args, out, session, train, qualification, scheduled, policy_sha, gate_report):
    from scripts.pcss_phase6b.distill import run as kd
    from scripts.pcss_phase7.engine.native import check_lease
    from . import feed
    path = out/"FIRST3.json"
    if args.stage == "resume":
        previous = args.resume_pin
        history = recovery.restore(out, previous, policy_sha, train, scheduled)
    else:
        history = []
        previous, initial = recovery.checkpoint(out, session, policy_sha, train, history, scheduled, None)
        require(initial == gate_report["e0"], "Smoke to formal E000 mismatch")
    if len(history) < plan.N:
        with (session/"progress.jsonl").open("xb") as f:
            for packet in feed.full(session/"in", qualification, scheduled, len(history)):
                n = len(history)+1
                row = run_step(train, packet, args.task, n)
                history.append(row)
                recovery.append(f, row)
                if n == 3:
                    require(digest([recovery.fixed(r) for r in history]) == gate_report["first3_rows"],
                            "First three smoke updates drifted")
                    sig = kd.tree_hash(recovery.snap(*train[:2], policy_sha, 3))
                    require(sig == gate_report["first3_state"], "Smoke to formal model, BN, optimizer or RNG drift")
                    pin = write_json_exclusive(session/"FIRST3.json", dict(
                        state=sig, rows=gate_report["first3_rows"], gate=args.gate))["sha256"]
                    recovery.publish(session/"FIRST3.json", path, pin)
                if n % 100 == 0 and n < plan.N:
                    check_lease()
                    os.fsync(f.fileno())
                    previous, _ = recovery.checkpoint(out, session, policy_sha, train, history, scheduled, previous)
                if n % 25 == 0:
                    print("D02", args.task, n, row["source"], row["loss"], row["grad"], row["allocated"], flush=True)
            os.fsync(f.fileno())
        require(len(history) == plan.N, "Incomplete P2000")
        previous, _ = recovery.checkpoint(out, session, policy_sha, train, history, scheduled, previous)
    proof = json.loads(path.read_bytes())
    require(proof["state"] == gate_report["first3_state"] and proof["gate"] == args.gate
            and proof["rows"] == gate_report["first3_rows"] == digest([recovery.fixed(r) for r in history[:3]]),
            "Formal trace drift")
    return history, previous, dict(first3_state=proof["state"], first3_rows=proof["rows"], recovery=sha256(path))


def export(args, out, session, train, policy_sha, n):
    from scripts.pcss_phase6b.distill import run as kd
    from scripts.pcss_phase7.a01 import probe as a01
    smoke = args.stage == "smoke"
    name = "smoke_prefix_only.pt" if smoke else "prefix_final.pt"
    state = transfer.make(train[0], args.task, train[3]["before"], policy_sha, "smoke" if smoke else "formal", n)
    path = out/name
    if not path.exists():
        pin = kd.save(session/name, state)
        recovery.publish(session/name, path, pin)
    else:
        require(args.stage == "resume" and path.resolve(strict=True) == path, "Exclusive prefix")
        pin = sha256(path)
    model, _, source = a01.model_and_projection()
    key = "T02/E000.pt"
    require(a01.load_master(model, a01.read_manifest()["checkpoints"][key], key, source) == plan.INITIAL,
            "Unexpected transfer source")
    rejected = False
    if smoke:
        try:
            transfer.install(model, path, pin, args.task)
        except ValueError as exc:
            require(str(exc) == "Smoke and non-final artifacts are not transferable", "Unexpected refusal")
            rejected = True
        require(rejected and a01.frozen_hash(model) == plan.INITIAL, "Smoke escaped transfer guard")
    proof = transfer._install(model, path, pin, args.task, smoke=smoke)
    require(proof["result"] == state["after"] and proof["protected"] == train[3]["frozen"]
            and proof["policy"] == policy_sha, "Deployment round trip")
    return dict(prefix=pin, transfer=proof, smoke_rejected=rejected)


def execute(args, home):
    from scripts.pcss_phase7.engine.native import check_lease
    from tools.pcss_v04.pilot_run import set_scratch
    start = time.monotonic()
    check_lease()
    out, policy, gate_report = gate(args, home, define(args))
    policy_sha = digest(policy)
    session = session_folder(args, out, policy)
    os.chdir(set_scratch(session)/"tmp")
    from scripts.pcss_phase6b.b02.isolation import train_io
    from scripts.pcss_phase7.a01 import probe as a01
    from tools.pcss_v04 import train_packets
    from . import feed, objective
    import torch
    import torchvision
    a01.configure()
    require(train_packets.ROI_SIZE == 16 and train_packets.ROI_FACTOR == 1.3
            and train_packets.DECODER_CLASS == dict(zip(plan.CLASSES, range(1, 7)))
            and torchvision.__version__ == "0.23.0+cu128" and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3080 Ti", "Pinned TRAIN environment")
    guard = train_io(out)
    if args.stage != "l1":
        volume.bind_guard(guard, session)
    with guard.scope():
        qualification, scheduled, population = feed.initialize()
        train = objective.make()
        objective.check_state(train[0], train[1], train[3], 0)
        require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
                and torch.are_deterministic_algorithms_enabled(), "FP32 deterministic policy")
        initial = train[3]
        header = dict(task=args.task, policy=policy_sha, document=sha256(out/"POLICY.json"), seed=42,
                      identity=digest(initial), lease=os.environ["P7_TOKEN"], VAL=0, TEST=0)
        write_json_exclusive(session/"INITIAL.json", dict(**header, model=initial, population=population))
        if args.stage == "l1":
            rows = probe_l1(args, session, train, qualification, scheduled)
            done = dict(**header, stage="l1", status="PASS_L1", rows=rows, updates=0, population=population)
        else:
            require(population == policy["stream"] and digest(initial) == policy["identity"], "L1 mismatch")
            common = (args, out, session, train, qualification, scheduled, policy_sha)
            if args.stage == "smoke":
                stage = "smoke"
                rows, previous, metadata = smoke(*common)
            else:
                stage = "formal"
                rows, previous, metadata = formal(*common, gate_report)
            n = 3 if stage == "smoke" else plan.N
            cohort = recovery.validate(rows, scheduled, n)
            endpoint, _ = recovery.latest(out, previous, policy_sha, smoke=stage == "smoke")
            require(endpoint["step"] == n and endpoint["history"] == digest(rows), "Endpoint identity")
            if stage == "formal":
                require(sum(r["normal_slots"] for r in rows) == 9844
                        and sum(28 if r["source"] % 21 == 0 else 32 for r in rows) == 63640,
                        "D02 input exposure changed")
            transfer_proof = export(args, out, session, train, policy_sha, n)
            steps = recovery.finish(out, session, rows)
            done = dict(**header, status="PASS_D02", stage=stage, steps=steps, latest=previous,
                        population=plan.PIN, effective_updates=n, formal_updates=n if stage == "formal" else 0,
                        classes=[sum(r["labels"][i] for r in rows) for i in range(6)], population_actual=cohort,
                        normal_used=sum(r["normal_used"] for r in rows), rois=sum(r["rois"] for r in rows),
                        **metadata, **transfer_proof)
        require(not any(guard.train.events.values()), "Outside TRAIN scope")
        check_lease()
        done.update(guard=guard.train.events, session=session.name, session_seconds=time.monotonic()-start,
                    peak_allocated=max(r["allocated"] for r in rows), peak_reserved=max(r["reserved"] for r in rows))
        name = "L1.json" if args.stage == "l1" else "DONE.json"
        pin = write_json_exclusive(session/name, done)["sha256"]
        recovery.publish(session/name, out/name, pin)
    print(done["status"], args.task, args.stage, pin, flush=True)


def main():
    import fcntl
    args = parse()
    home = BASE/args.task
    require(home.resolve() == home and BASE.resolve(strict=True) == BASE, "Dedicated private run")
    from scripts.pcss_phase7.engine.native import check_lease
    check_lease()
    with (BASE/"engine.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        home.mkdir(exist_ok=True)
        execute(args, home)


if __name__ == "__main__":
    main()
