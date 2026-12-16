"""Metered Phase 7 entry to the original locked worker. Only explicitly implemented tasks can be claimed."""
import argparse
import json
from pathlib import Path
import re
import shutil
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory
from tools.pcss_v04.pilot_run import json_read, verify_file
from tools.pcss_phase5.run import source_sha256
from scripts.pcss_phase6b.engine import worker, admission
from scripts.pcss_phase7.stages.inputs import REPLAY,PREFIX,P6
from .supervise import BASE,SRC,PLAN,PIN
from .native import install, check_lease, configure

from scripts.pcss_phase7.replication import slots

SLOTS=slots.X|slots.SLOTS
RUNTIME="4d0369be83cccbcdebb5be19694d16439bbd249f886b0c900bad0db348b5e072"


def sources():
    require(source_sha256()==RUNTIME and sha256(PLAN)==PIN,"Runtime changed")
    modules={str(p.relative_to(SRC)):sha256(p) for p in sorted((SRC/"scripts").rglob("*.py"))}
    return dict(runtime=RUNTIME,bundle=sha256(SRC/"source.tgz"),modules=modules,protocol=PIN)


def parser():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("smoke","formal","resume"))
    p.add_argument("--task",required=True,choices=["B01","B02","S01","S02","S03","S04","B04","B05","B03","D01","D02A","D02N","D03","R01","R02","R03","R04","F01","F02","F03","F04"])
    p.add_argument("--trial",required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--decision",required=True)
    p.add_argument("--l1",type=int,choices=range(1,100),required=True)
    p.add_argument("--gate")
    p.add_argument("--resume-pin")
    args=p.parse_args()
    require(re.fullmatch("smoke[0-9]{2}",args.trial) and (args.stage=="smoke")== (args.gate is None)
            and (args.stage=="resume")==bool(args.resume_pin), "Stage contract")
    spec=SLOTS[args.task]
    seed=spec["seed"]
    args.arm=spec["arm"]
    args.workers=0 if args.task in ("B02","R01") else 5
    args.root=P6/f"rs_a0_{seed}_merged01"
    args.manifest=REPLAY[seed][0]
    args.prefix,args.prefix_sha=Path(PREFIX["path"]),PREFIX["sha256"]
    if args.task in ("B04","B05"):
        args.workers=2
    if args.task in ("B03","B04"):
        args.prefix=args.prefix_sha=None
    args.plan=None
    args.plan_sha=None
    if args.task=="D01":
        args.plan=P6/"rs_plan_a0_42_01"
        args.plan_sha=REPLAY[seed][1]
    return args


def prepare(args):
    check_lease()
    spec=SLOTS[args.task]
    path=BASE/args.task/f"l1_{args.l1:02d}"/"L1.json"
    require(path.resolve(strict=True)==path and sha256(path)==args.decision,"Pinned L1 receipt")
    doc=json_read(path)
    require(doc["status"]=="PASS_L1" and doc["task"]==args.task and doc["TEST"]==doc["VAL"]==0,"Invalid L1")
    with patch.object(admission,"SLOTS",tuple(SLOTS)),patch.object(admission,"sources",sources):
        policy=admission.prepare(args)
    cfg=policy["config"]
    require(cfg["seed"]==spec["seed"] and cfg["recipe"]=="A0" and policy["environment"]==
            "7e123028b75832b5f4e29fa3a0c4af5ae2032d91f91f6cb87acbb597ddf7f272","Environment or replay differs")
    if args.task in slots.SLOTS:
        policy["replication_sha256"]=slots.PINS[args.task]
    if args.task=="R01":
        from scripts.pcss_phase7.replication import official
        official.prepare_options(args,policy)
        worker.execute=official.execute
    elif spec["kind"]=="H200":
        require(policy["native_sha256"]=={42:"2475663720738ad9d499a3a4564f2be7be4aaf0a5f1777a93a76a47610f07b1b",
               142:"609c4312261fcd692424e3c973d4c591c72a72ade720245a7c6ef0d5c68c033c"}[cfg["seed"]],
                "T02/T06 replay drift")
    policy.update(assignment=spec,schedule=spec["kind"],architecture=spec["name"])
    configure(args.task,cfg)
    if spec["kind"]=="F50":
        from scripts.pcss_phase7.stages.checks import SUPPLY
        require(policy["native_sha256"]==SUPPLY[cfg["seed"]][4200],"Unexpected full A0 stream")
        policy["native_sha256"]=SUPPLY[cfg["seed"]][1050]
        from . import short
        worker.execute=short.execute
        worker.replay_start=short.replay_start
    install(cfg)
    if args.task=="R02":
        require(doc["identity"]["p7_bridge"]==cfg["p7_bridge"],"Bridge L1 changed")
    if args.task in ("D01","D03"):
        require(doc["supervision"]==digest(cfg["p7_supervision"]),"Paired L1 mismatch")
    if args.task in ("B03","D02A","D02N","R03","R04"):
        require(doc["identity"]["prefix"] is not None,"Missing transfer")
    if args.task in ("D02A","D02N","R03","R04"):
        require(doc["identity"]["prefix"]["d02"]["sha256"]==cfg["p7_transfer"]["sha256"],"Prefix mismatch")
    if args.task=="B02":
        from scripts.pcss_phase7.baselines import u32
        worker.execute=u32.execute
    if args.task not in ("B01","B02","B04") and args.task not in slots.SYSTEM_ONLY:
        from scripts.pcss_phase7.architectures import dual
        require(dual.enabled(args.task),"Missing physical route")
        worker.execute=dual.wrap_execute(worker.execute)
    return policy


def count(chosen):
    return slots.capacity(chosen)


def charge(args,policy,minimum):
    home=BASE/args.task
    require(home.resolve(strict=True)==home and not (home/"formal").exists() and not (home/"CLAIM.json").exists(),
            "Duplicate execution")
    previous=[]
    require(not any(p.parent.name not in SLOTS for p in BASE.glob("*/CLAIM.json")),"Unknown previous slot")
    for slot in SLOTS:
        path=BASE/slot/"CLAIM.json"
        if path.exists():
            prior=json_read(path)
            require(prior["task"]==slot and prior["assignment"]==SLOTS[slot] and prior["budget"]==PIN,"Unknown claim")
            if slot in slots.SLOTS:
                require(prior["replication_sha256"]==slots.PINS[slot],"Earlier replication decision")
            previous.append(slot)
    after=count(previous+[args.task])
    free=shutil.disk_usage(BASE).free
    require(free>=minimum,f"Need {minimum} bytes, available {free}")
    record=dict(task=args.task,arm=args.arm,trial=args.trial,gate=args.gate,policy_sha256=digest(policy),
                budget=PIN,assignment=SLOTS[args.task],previous=previous,after=after,minimum_bytes=minimum,free_bytes=free)
    if args.task in slots.SLOTS:
        require(slots.PINS[args.task]==policy["replication_sha256"],"Unbound replication")
        record["replication_sha256"]=slots.PINS[args.task]
    write_json_exclusive(home/"CLAIM.json",record)
    fsync_directory(home)


def claim(args,policy):
    gate=BASE/args.task/args.trial/args.arm
    require(gate.resolve(strict=True)==gate and sha256(gate/"DONE.json")==args.gate,"Untrusted smoke")
    d=json_read(gate/"DONE.json")
    require(d["stage"]=="smoke" and d["status"]=="TRAIN_COMPLETE" and d["effective_updates"]==105
            and d["val_passes"]==4 and d["TEST"]==d["amp_skips"]==0 and d["arm"]==args.arm
            and d["policy_sha256"]==digest(policy) and json_read(gate/"POLICY.json")==policy
            and sha256(gate/"RESUME.json")==d["resume_sha256"] and json_read(gate/"RESUME.json")["status"]=="PASS"
            and sha256(gate/"steps.jsonl")==d["steps_sha256"] and sha256(gate/"epochs.jsonl")==d["epochs_sha256"]
            and sha256(gate/"START.json")==d["start_sha256"],"Smoke or recovery gate failed")
    if args.task not in ("B01","B02") and args.task not in slots.SYSTEM_ONLY:
        from scripts.pcss_phase7.architectures import dual
        require(dual.enabled(args.task),"Not a dual volume arm")
        with dual.for_task(args.task):
            dual.verify_file(gate,d["endpoint"]["checkpoint"])
            capacity=dual.budget(d)
    else:
        verify_file(gate,d["endpoint"]["checkpoint"])
        if args.task in slots.SYSTEM_ONLY:
            sizes=slots.nano_capacity(d)
            require(shutil.disk_usage("/root/autodl-tmp").free>=sizes["data_required"],"Data reserve")
            capacity=sizes["system_required"]
        else:
            capacity=admission.budget(d)
    for job in d["endpoint"]["val"].values():
        verify_file(gate,job)
    from scripts.pcss_phase6b.engine.evaluation import verify_epoch
    require(verify_epoch(gate,5,deep=True)["status"]=="PASS","Smoke NPZ verification")
    charge(args,policy,capacity)
    return d


if __name__=="__main__":
    with patch.multiple(worker,BASE=BASE,parser=parser,prepare=prepare,claim=claim):
        worker.main()
