"""Pin a single downstream arm. Count only irreversible formal claims in T01..T08."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory
from tools.pcss_phase5.run import profile, source_sha256
from tools.pcss_v04.pilot_run import json_read, verify_file
from scripts.pcss_phase6b.replay_s.ledger import read_manifest, read_member
from scripts.pcss_phase6b.replay_s.produce import BASE, plan_rows

GIB, MIB = 2**30, 2**20
SLOTS = tuple(f"T{i:02}" for i in range(1,9))
HERE = Path(__file__).resolve().parents[3]


def safe_root(path, pin):
    require(path.parent==BASE and re.fullmatch("rs_[a-z0-9_]+",path.name) and path.resolve(strict=True)==path
            and path.is_dir() and sha256(path/"SEALED.json")==pin, "Sealed directory")


def sources():
    archive = HERE/"source.tgz"
    require(HERE.parent==BASE and HERE.name.startswith("engine_src") and archive.is_file(), "Deployed tree")
    contents = {str(f.relative_to(HERE)):sha256(f) for f in sorted((HERE/"scripts").rglob("*.py"))}
    return dict(runtime=source_sha256(), bundle=sha256(archive), modules=contents)


def prepare(args):
    safe_root(args.root,args.manifest)
    header = read_manifest(args.root,args.manifest)
    seed, recipe = header["seed"], header["recipe"]
    require(os.environ["PYTHONHASHSEED"]==str(seed) and args.task in SLOTS and
            re.fullmatch("[a-f0-9]{40}",args.commit) and re.fullmatch("[a-f0-9]{64}",args.decision),
            "Approval and deployment identity")
    require((args.arm=="pcss")==bool(args.plan)==bool(args.plan_sha), "Only strict PCSS is admitted here")
    if args.plan:
        safe_root(args.plan,args.plan_sha)
    config = profile()
    env = Path(config["environment"])
    runtime = json_read(env)
    require(runtime["status"]=="PASS" and Path(sys.prefix)==Path(runtime["layout"]) and
            sha256(config["coco_path"])==config["coco_sha256"] and not config["test_authorized"], "Base protocol")
    prefix = None
    if args.prefix:
        require(args.prefix.parent==BASE/"b05_distill_formal_01" and args.prefix.resolve(strict=True)==args.prefix
                and sha256(args.prefix)==args.prefix_sha, "Formal prefix")
        prefix = dict(path=str(args.prefix),sha256=args.prefix_sha)
    else:
        require(args.prefix_sha is None, "No unbound transfer")
    # Recompute native and auxiliary budgets from the full ledger before admission.
    native, total, n, active = [], [0]*6, 0, 0
    for epoch, entry in enumerate(header["epochs"]):
        rows = read_member(args.root,header,entry)
        native.extend((row["native"]["augmented_tensors_sha256"],row["trace_sha256"]) for row in rows)
        if args.plan:
            plans = plan_rows(args.plan,args.plan_sha,epoch,header,args.manifest)
            for row, item in zip(rows,plans,strict=True):
                b, c = row["b04"], item["classes"]
                require(len(c)==7 and c[5]==0 and len(b["historical"])==len(item["selected"])==sum(c)
                        and item["b04_sha256"]==row["b04_sha256"],"Strict supervision budget")
                total = [x+y for x,y in zip(total,c[:5]+c[6:],strict=True)]
                active += int(bool(sum(c)))
                n += b["slots"]
    require(len(native)==4200 and (not args.plan or 0<active<=4200), "Incomplete TRAIN")
    cfg = dict(config,seed=seed,decoder_seed=seed,recipe=recipe,prefix=prefix,
               frozen_class_exposures=total,frozen_active_aux_steps=active,frozen_normal_slots=n)
    return dict(task=args.task, arm=args.arm, config=cfg, code_commit=args.commit,
                decision_sha256=args.decision, environment=sha256(env), implementation=sources(),
                root=str(args.root),manifest=args.manifest,native_sha256=digest(native),
                recipe_sha256=header["recipe_sha256"],plan=str(args.plan) if args.plan else None,
                plan_sha=args.plan_sha,workers=args.workers,architecture="yolo26n-seg",schedule="H200")


def budget(done):
    checkpoint = (math.ceil(done["endpoint"]["checkpoint"]["bytes"]/MIB)+2)*MIB
    predictions = math.ceil(done["prediction_bytes"]*1.35/MIB)*MIB
    return 10*GIB+768*MIB+44*checkpoint+40*predictions


def claim(args, policy):
    home = BASE/args.task
    arm = args.arm
    gate = home/args.trial/arm
    finished = gate/"DONE.json"
    require(gate.resolve(strict=True)==gate and sha256(finished)==args.gate, "Untrusted smoke")
    done = json_read(finished)
    require(done["stage"]=="smoke" and done["status"]=="TRAIN_COMPLETE" and done["effective_updates"]==105
            and done["val_passes"]==4 and done["TEST"]==done["amp_skips"]==0 and done["arm"]==arm
            and done["policy_sha256"]==digest(policy) and json_read(gate/"POLICY.json")==policy
            and sha256(gate/"RESUME.json")==done["resume_sha256"] and json_read(gate/"RESUME.json")["status"]=="PASS"
            and sha256(gate/"steps.jsonl")==done["steps_sha256"] and sha256(gate/"epochs.jsonl")==done["epochs_sha256"]
            and sha256(gate/"START.json")==done["start_sha256"],"Same-source Smoke and restore required")
    verify_file(gate,done["endpoint"]["checkpoint"])
    for job in done["endpoint"]["val"].values():
        verify_file(gate,job)
    minimum = budget(done)
    free = shutil.disk_usage(BASE).free
    require(free>=minimum, f"Capacity requires {minimum}, available {free}")
    with (BASE/"downstream.lock").open("ab") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        used = [name for name in SLOTS if (BASE/name/"CLAIM.json").exists()]
        i = SLOTS.index(args.task)
        require(used==list(SLOTS[:i]) and not (home/"formal").exists(), "Nonsequential or repeated slot")
        for task in used:
            prev = BASE/task
            record = json_read(prev/"CLAIM.json")
            require((prev/"formal"/record["arm"]/"DONE.json").is_file() or
                    (prev/"CLOSED_UNRECOVERABLE.json").is_file(), "An earlier arm is still open")
        charge = dict(task=args.task,arm=arm,seed=policy["config"]["seed"],policy_sha256=digest(policy),
                      trial=args.trial,gate=args.gate,minimum_bytes=minimum,free_bytes=free,
                      previous=used,remaining=7-i,formal_ordinal=i+1)
        write_json_exclusive(home/"CLAIM.json",charge)
        fsync_directory(home)
    return done


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("smoke","formal","resume"))
    p.add_argument("--task",choices=SLOTS,required=True)
    p.add_argument("--arm",choices=("j0","j1","pcss"),required=True)
    p.add_argument("--trial",required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--decision",required=True)
    p.add_argument("--workers",type=int,choices=(1,2,3,4,5),required=True)
    for name in ("root","plan","prefix"):
        p.add_argument("--"+name,type=Path,required=name=="root")
        p.add_argument("--"+("manifest" if name=="root" else name+"-sha"),required=name=="root")
    p.add_argument("--gate")
    p.add_argument("--resume-pin")
    args = p.parse_args()
    require(re.fullmatch("smoke[0-9]{2}",args.trial) and (args.stage=="smoke")== (args.gate is None)
            and (args.stage=="resume")==bool(args.resume_pin), "Stage contract")
    return args
