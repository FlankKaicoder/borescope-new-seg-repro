"""Windows controller. Reuse the framed P6 transport, two-table publication and R3 release protocol."""
import argparse
import csv
import json
import os
from pathlib import Path
from unittest.mock import patch

from scripts.pcss_phase6b.p00 import archive as p00
from scripts.pcss_phase6b.p00.archive import (BATCHES,COMMITTED,digest,encoded,exists,guarded,load_bytes,
                                             require,revisions,save_once,transaction)
from scripts.pcss_phase6b.rotation import indexing,windows
from scripts.pcss_phase6b.rotation.transfer import PLAN,RECEIPT
from ..local_archive import RUN
from ..publish import env,PY
from . import member,scope,pre


def command(args,action):
    extra=""
    if args.arm=="pre":
        pre.identity(args.task,args.trial,args.l1)
        extra=f" --trial {args.trial} --l1 {args.l1}"
    else:
        scope.address(args.task,args.arm)
    require(action in ("freeze","stream","apply","audit"),"Arm command")
    return (f"set -eu; umask 077; {env(args.source)}; export CUDA_VISIBLE_DEVICES='' "
            "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; "
            f"exec {PY} -B -u -m scripts.pcss_phase7.storage.server {args.task} {args.arm} {action}{extra}")


def replay_gate(task,plan,out,inp):
    ref={m["relative"]:m for m in plan["members"]}
    for n,row in ref.items():
        if not n.endswith(".pt"):
            require(digest(load_bytes(inp/n))==row["sha256"],"Restored evidence changed")
    report=json.loads(load_bytes(out/"REPLAY.json"))
    require(report["status"]=="PASS" and report["split"]=="VAL" and report["inputs"]==[task] and
            report["done"]=={task:ref["DONE.json"]["sha256"]},"Replay does not match formal arm")
    require({"native.csv","aps.csv"}<=set(report["tables"]),"Missing tables")
    for name,pin in report["tables"].items():
        require(Path(name).name==name and name.endswith(".csv") and digest(load_bytes(out/name))==pin,
                "Published analysis changed")
    with (out/"native.csv").open(encoding="utf-8-sig",newline="") as f:
        native=list(csv.DictReader(f))
    require(len(native)==scope.horizon(task)//5*4 and all(row["task"]==task for row in native),
            "Native evaluation coverage")
    return digest(load_bytes(out/"REPLAY.json"))


def publish(root,dest,plan,receipt,pin):
    package,items=indexing.entries(root,dest,plan,receipt)
    indexing.conflicts(root,package,plan)
    transaction(root,dest,package,items,pin)
    require(all(a==b for a,b in revisions(root,package,items).values()),"Missing rows after index transaction")


def dispatch(args):
    upstream=args.task in pre.TASKS
    if upstream:
        require(args.action in ("archive","verify"),"Pretraining retention locked")
        pre.identity(args.task,args.trial,args.l1)
    args.arm=(pre.TASKS if upstream else scope.TASKS)[args.task]["arm"]
    args.tag=args.task.lower()+"-formal"+args.number
    private=Path(os.environ["P7_ARCH"])
    args.index_root=root=private.parent.parent
    require(root/RUN==private,"Private drive")
    new=args.action=="archive" and not exists(private/BATCHES/args.tag)
    _,dest=p00.paths(root,args.tag,create=new)
    inp=private/args.task/("input"+args.number)
    if args.action=="archive":
        require(new or exists(dest/PLAN) or not any(dest.iterdir()),"Conflicting publication")
        report=windows.archive(args,dest)
        raw=load_bytes(dest/RECEIPT)
        plan=json.loads(load_bytes(dest/PLAN))
        receipt=json.loads(raw)
        if upstream:
            require(plan["trial"]==args.trial and plan["l1"]==args.l1,"Unexpected gate")
        require(digest(raw)==report["receipt_sha256"] and digest(encoded(plan))==receipt["remote_inventory_sha256"],
                "Publication identity")
        with indexing.exclusive(root,dest):
            publish(root,dest,plan,receipt,digest(raw))
        report["restored"]=len(member.recover(dest,plan,receipt,inp))
        return report
    require(scope.is_sha(args.pin),"Explicit receipt or permit identity required")
    if args.action=="verify":
        plan,receipt=indexing.verified(dest,args.task,args.arm,args.pin)
        return dict(verified=receipt["sha256"],protected=plan["protection"])
    with indexing.exclusive(root,dest):
        if args.action=="permit":
            plan=json.loads(load_bytes(dest/PLAN))
            out=Path(__file__).resolve().parents[3]/"results/pcss_phase7"/args.task.lower()/("formal"+args.number)
            proof=replay_gate(args.task,plan,out,inp)
            require(args.dependencies_closed,"No release before dependency closure")
            save_once(dest/"ANALYSIS.json",encoded(dict(task=args.task,replay_sha256=proof,keep=sorted(args.keep))))
            return indexing.authorize(root,dest,args.task,args.arm,args.pin,args.keep,True)
        applying=args.action=="apply"
        args.permit_sha256=args.pin
        plan,permit,receipt=indexing.approved(root,dest,args.task,args.arm,args.pin,applying)
        event=windows.remote_check(args,dest,plan,permit,applying)
        if applying:
            if not exists(dest/indexing.PROOF):
                save_once(dest/indexing.PROOF,encoded(event))
            indexing.expected(json.loads(load_bytes(dest/indexing.PROOF)),permit,plan,"ROTATED")
            return dict(deleted=len(event["deleted"]),logical_bytes=event["logical_bytes"],
                        disk_before=event["disk_before"],disk_after=event["disk_after"])
        return indexing.confirm(root,dest,plan,receipt,permit,event)


def execute(args):
    if args.task=="B04":
        from scripts.pcss_phase7.architectures import dual
        with dual.storage():
            return controlled(args)
    return controlled(args)


def controlled(args):
    with patch.object(p00,"RUN",RUN),patch.multiple(indexing,RUN=RUN,SCHEMA=scope.SCHEMA,
            check_permit=scope.check_permit,choices=scope.choices,verify_archive=member.verify),patch.multiple(
            windows,command=command,inventory_check=member.expected,verify_archive=member.verify):
        return dispatch(args)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=list(scope.TASKS)+list(pre.TASKS))
    p.add_argument("source")
    p.add_argument("action",choices=("archive","verify","permit","apply","confirm"))
    p.add_argument("--number",default="01",choices=[f"{n:02d}" for n in range(1,100)])
    p.add_argument("--pin")
    p.add_argument("--trial",default="smoke01")
    p.add_argument("--l1",type=int,default=1)
    p.add_argument("--keep",type=int,action="append",default=[])
    p.add_argument("--dependencies-closed",action="store_true")
    print(json.dumps(execute(p.parse_args()),sort_keys=True),flush=True)
