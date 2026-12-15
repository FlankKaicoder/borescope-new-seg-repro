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
from ..local_archive import RUN,allowed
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
    from ..a04.bootstrap import verify
    report=verify(out)
    require(report["status"]=="PASS" and report["split"]=="VAL" and report["inputs"]==[task] and
            report["done"]=={task:ref["DONE.json"]["sha256"]},"Replay does not match formal arm")
    with (out/"native.csv").open(encoding="utf-8-sig",newline="") as f:
        native=list(csv.DictReader(f))
    require(len(native)==scope.horizon(task)//5*4 and all(row["task"]==task for row in native),
            "Native evaluation coverage")
    return digest(load_bytes(out/"REPLAY.json"))


def closure(task,num,root,dest,plan,pin,keep):
    """Bind both completed publications before issuing or exercising a release."""
    require(len(num)==2 and num.isascii() and num.isdigit(),"Invalid publication number")
    member.expected(plan,task,plan["arm"])
    folder=root/RUN/task
    out=Path(__file__).resolve().parents[3]/"results/pcss_phase7"/task.lower()/("formal"+num)
    seal=load_bytes(out/"ARCHIVE.json")
    raw=load_bytes(dest/RECEIPT)
    receipt=json.loads(raw)
    require(digest(raw)==pin and receipt["remote_inventory_sha256"]==digest(encoded(plan)),
            "Formal receipt mismatch")
    done=next(m["sha256"] for m in plan["members"] if m["relative"]=="DONE.json")
    proof=replay_gate(task,plan,out,folder/("input"+num))
    sessions=folder/("sessions"+num)
    journal=digest(load_bytes(sessions/"SHA256SUMS"))
    expected=dict(status="PASS_FORMAL_ARCHIVE",task=task,receipt_sha256=pin,done_sha256=done,
                  replay_sha256=proof,archive_sha256=receipt["sha256"],protection=plan["protection"],
                  sessions=journal,members=len(plan["members"]),archive_bytes=receipt["archive_bytes"],
                  non_weight_readback=sum(not m["relative"].endswith(".pt") for m in plan["members"]),
                  cpu_sample_epochs=plan["torch_cpu_epochs"])
    require(seal==encoded(expected),"Formal closure does not match the verified archive and replay")

    tag=task.lower()+"-val"+num
    val=root/RUN/BATCHES/tag
    sources=sorted(task+"/"+k+num for k in ("order","summary","sessions"))
    val_pin=digest(load_bytes(val/p00.RECEIPT))
    with patch.multiple(p00,RUN=RUN,allowed=allowed):
        checked,inventory=p00.verify(root,tag,val_pin)
        require(inventory["sources"]==sources and not inventory["exclusions"] and
                inventory==p00.freeze(root/RUN,tag,sources),"Changed VAL sources")
        package,items=p00.rows(root,val,inventory,checked)
    marker=load_bytes(val/COMMITTED)
    committed=json.loads(marker)
    require(committed["status"]=="PUBLISHED" and committed["archive"]==package and
            committed["verified_receipt_sha256"]==val_pin and
            committed["indexed_source_files"]==len(inventory["members"]) and
            load_bytes(val/p00.JOURNAL)==encoded(dict(committed,status="PREPARED")) and
            all(a==b for a,b in revisions(root,package,items).values()),"Incomplete VAL index transaction")
    refs={m["member"]:m["sha256"] for m in inventory["members"]}
    prefix=task+"/sessions"+num+"/"
    require(refs[prefix+"SHA256SUMS"]==journal and refs[prefix+task+"/CLAIM.json"]==plan["claim_sha256"],
            "Training claim or sessions differ")
    from scripts.pcss_phase6b.analysis import native_order
    native_order.validate(folder/("order"+num),done,scope.horizon(task)//5)
    samples={task+"/summary"+num+f"/{task}_{r}_{e:03d}.npz"
             for k in ("best","last") for r,e in plan["protection"][k].items()}
    with (out/"identities.csv").open(encoding="utf-8-sig",newline="") as f:
        replay={task+"/summary"+num+f"/{task}_{r['role']}_{int(r['epoch']):03d}.npz":r["sample"]
                for r in csv.DictReader(f) if r["sample"] and r["task"]==task}
    require(samples==set(replay) and all(refs[n]==v for n,v in replay.items()),"Best/Last sample mismatch")
    return encoded(dict(task=task,keep=sorted(set(keep)),replay_sha256=proof,closure_sha256=digest(seal),
                        val_receipt_sha256=val_pin,val_publication_sha256=digest(marker)))


def publish(root,dest,plan,receipt,pin):
    package,items=indexing.entries(root,dest,plan,receipt)
    if plan.get("arm")=="pre":
        items[1][2][0]["original_roots"]=pre.original_roots(plan)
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
            require(args.dependencies_closed,"No release before dependency closure")
            plan=json.loads(load_bytes(dest/PLAN))
            scope.choices(plan,args.keep)
            proof=closure(args.task,args.number,root,dest,plan,args.pin,args.keep)
            save_once(dest/"ANALYSIS.json",proof)
            return indexing.authorize(root,dest,args.task,args.arm,args.pin,args.keep,True)
        applying=args.action=="apply"
        args.permit_sha256=args.pin
        plan,permit,receipt=indexing.approved(root,dest,args.task,args.arm,args.pin,applying)
        if applying:
            proof=closure(args.task,args.number,root,dest,plan,permit["receipt_sha256"],permit["keep"])
            require(load_bytes(dest/"ANALYSIS.json")==proof,"Release evidence changed since permit")
        event=windows.remote_check(args,dest,plan,permit,applying)
        if applying:
            if not exists(dest/indexing.PROOF):
                save_once(dest/indexing.PROOF,encoded(event))
            indexing.expected(json.loads(load_bytes(dest/indexing.PROOF)),permit,plan,"ROTATED")
            return dict(deleted=len(event["deleted"]),logical_bytes=event["logical_bytes"],
                        disk_before=event["disk_before"],disk_after=event["disk_after"])
        return indexing.confirm(root,dest,plan,receipt,permit,event)


def execute(args):
    from scripts.pcss_phase7.architectures import dual
    if dual.enabled(args.task):
        with dual.for_task(args.task), dual.storage():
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
