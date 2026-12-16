"""Audit downstream L1 and smoke on Windows without using any AP value for admission."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

from tools.exp18.common import digest as identity
from scripts.pcss_phase6b.p00.archive import digest,load_bytes,save_once,encoded,require
from .publish import P7,remote
from .receive import receive,smoke,SLOTS
from .preflight import OUT
from .account import local
from .local_archive import seal

MIB=2**20
GIB=2**30
T02="2e972d1055f7ab703d9cd428e2c25faf81f98f04be1023bed7723e000777d71f"


def lease(job,task,stage):
    require(re.fullmatch("[a-z][a-z0-9_]{1,44}",job),"Job identity")
    raw=remote(f"set -eu;cd {P7}/log_{job};cat BEGIN.json;echo '---';cat END.json")
    first,end=raw.split(b"---\n")
    b,e=json.loads(first),json.loads(end)
    argv=b["command"]
    require(e["status"]=="PASS" and e["exit"]==0 and b["job"]==e["job"]==job and digest(first)==e["begin"]
          and str(SLOTS[task]["seed"])==b["seed"] and task in argv and b["used_ns"]+e["elapsed_ns"]==e["total_ns"]
          and ((stage=="l1" and argv[4] in ("scripts.pcss_phase7.engine.probe","scripts.pcss_phase7.paired.probe"))
            or (stage=="smoke" and argv[4:6]==["scripts.pcss_phase7.engine.downstream","smoke"])),"Wrong lease")
    return b,dict(job=job,source=b["source"],begin=e["begin"],end=digest(end),elapsed_ns=e["elapsed_ns"],
                  start=local(b["utc_ns"]),finish=local(e["utc_ns"]),total_ns=e["total_ns"])


def check_architecture(task,start):
    if task not in ("B04","B05"):
        return
    from .architectures import SPEC,OFFLOAD,PREFIX
    graph=start["architecture"]
    require(graph["spec"]==SPEC[task] and graph["missing"]==SPEC[task]["transfer_misses"]
            and graph["compatible"]+graph["missing"]==844 and start["activation_offload"]==OFFLOAD,
            "Architecture topology or transfer drift")
    if task=="B05":
        require(graph["inherited_sha256"]==T02 and graph["extra_states"]==120 and start["prefix"]==dict(
            transfer_sha256=PREFIX["sha256"],transferred_keys=126,retained_other_tensors=True,
            source_prefix_sha256="d298bb37b403248a2d798318694dbc49a1bae82b377ff255f0779f0d95a770f7",
            prefix_sha256="1e2ed5d08bc614582b6a2637948d9a0ec41516ed4e49c71c1e5e9df0f0777b98"),
            "P2 must preserve every T02 inherited tensor and prefix")
    else:
        require(start["prefix"] is None,"Small must use COCO only")


def audit_one(task,path,proof,pin):
    data=load_bytes(path/"L1.json")
    d=json.loads(data)
    u=d["update"]
    require(digest(data)==pin and d["task"]==task and d["status"]=="PASS_L1" and d["VAL"]==d["TEST"]==0
            and u["step"]==u["ema_updates"]==u["adamw_calls"]==1 and u["amp_skips"]==0 and
            u["epoch"]==1 and u["batch_index"]==0 and u["images"]==32 and d["peak"]>0,"L1 check")
    seed=SLOTS[task]["seed"]
    check_architecture(task,d["identity"])
    native=d["identity"]["initial_native_state_sha256"]
    require(seed==d["identity"]["seed"],"Seed mismatch")
    if task in ("B02","D01","D03","R02"):
        require(native==T02,"T02 native initialization changed")
    if task=="R01":
        from .replication import official
        require(native==official.T06 and d["identity"]["r01"]==official.specification(),"U32 Seed142 identity")
    if task=="R02":
        from .replication import bridge
        require(d["identity"]["p7_bridge"]==bridge.specification(),"Bridge identity")
        bridge.verify_steps([u])
    return dict(task=task,status=d["status"],sha256=pin,seed=seed,formal_updates=0,TEST=0,VAL=0,steps=len(
        d.get("summary",{}).get("prefix",[u])),peak_allocated_bytes=d["peak"],native=native,
        first_update=identity(u),input=u["native_batch_sha256"],trace=u["trace_sha256"],lease=proof)


def capacity(d,task):
    size=(math.ceil(d["endpoint"]["checkpoint"]["bytes"]/MIB)+2)*MIB
    pred=math.ceil(d["prediction_bytes"]*1.35/MIB)*MIB
    base=10*GIB+768*MIB
    extra=44*size+40*pred
    from .architectures import dual
    if dual.enabled(task):
        with dual.for_task(task):
            required=dual._capacity(50*GIB,50*GIB,d["prediction_bytes"],d["endpoint"]["checkpoint"]["bytes"],
                                    1+dual.STOP//5)
            return {k:required[k] for k in ("system_required","data_required")}
    from .replication import slots
    if task in slots.SYSTEM_ONLY:
        return slots.nano_capacity(d)
    require(task in ("B01","B02"),"Unregistered physical route")
    return dict(system_required=base+extra,data_required=0)


def audit_smoke(task,path,proof,pin,first):
    def read(name):
        return json.loads(load_bytes(path/name))
    d,start,policy,resume=[read(n+".json") for n in ["DONE","START","POLICY","RESUME"]]
    rows=[json.loads(r) for r in load_bytes(path/"steps.jsonl").splitlines()]
    require(digest(load_bytes(path/"DONE.json"))==pin and d["status"]=="TRAIN_COMPLETE" and
            d["seed"]==SLOTS[task]["seed"] and d["arm"]==SLOTS[task]["arm"] and d["stage"]=="smoke"
            and d["effective_updates"]==105==len(rows) and d["val_passes"]==4 and d["TEST"]==d["amp_skips"]==0
            and all(u["step"]==i==u["ema_updates"] and u["adamw_calls"]==1 and u["amp_skips"]==0
                    for i,u in enumerate(rows,1)) and resume["status"]=="PASS" and resume["TEST"]==0
            and resume["continuous"]==resume["reloaded"] and d["resume_sha256"]==digest(load_bytes(path/"RESUME.json"))
            and d["steps_sha256"]==digest(load_bytes(path/"steps.jsonl"))
            and d["epochs_sha256"]==digest(load_bytes(path/"epochs.jsonl")),"Smoke closure")
    require(start["bindings"]["execution_id"]==policy["task"]==task and
            start["bindings"]["approval_sha256"]==d["policy_sha256"]==identity(policy) and
            policy["implementation"]["bundle"]==proof["source"] and policy["decision_sha256"]==first["sha256"] and
            start["initial_native_state_sha256"]==first["native"] and
            digest(load_bytes(path/"START.json"))==d["start_sha256"],"Initial or source identity")
    check_architecture(task,start)
    u={k:v for k,v in rows[0].items() if k not in ("seconds","peak_allocated_bytes","peak_reserved_bytes")}
    require(first["input"]==u["native_batch_sha256"] and first["trace"]==u["trace_sha256"],"L1 supply drift")
    sizing=capacity(d,task)
    return dict(task=task,status="PASS_SMOKE",gate=pin,steps=105,formal_updates=0,TEST=0,amp_skips=0,val_passes=4,
        seed=d["seed"],source_commit=policy["code_commit"],decision=first["sha256"],identical_u1=identity(u)==first["first_update"],
        policy=d["policy_sha256"],resume=d["resume_sha256"],peak_allocated_bytes=d["peak_allocated_bytes"],
        peak_reserved_bytes=d["peak_reserved_bytes"],checkpoint_bytes=d["endpoint"]["checkpoint"]["bytes"],
        prediction_bytes=d["prediction_bytes"],system_required=sizing["system_required"],data_required=sizing["data_required"],
        lease=proof)


def verify(task,stage,job,pin,number,l1):
    require(re.fullmatch("[a-f0-9]{64}",pin) and SLOTS[task]["arm"]!="pre","Invalid gate pin")
    env=Path(os.environ["P7_ARCH"])
    b,proof=lease(job,task,stage)
    target=OUT/task.lower()
    target.mkdir(exist_ok=True,parents=True)
    if stage=="l1":
        folder=f"{task}/l1_{number:02d}"
        require(b["command"][-2]==task and int(b["command"][-1])==number,"L1 attempt mismatch")
        receive(folder,env/folder,["L1.json"],"L1.json",pin)
        report=audit_one(task,env/folder,proof,pin)
        seal(f"{task.lower()}-l1-{number:02d}",[folder])
    else:
        trial=f"smoke{number:02d}"
        require(trial in b["command"],"Smoke attempt mismatch")
        first=json.loads(load_bytes(target/f"l1_{l1:02d}.json"))
        smoke(task,trial,pin)
        report=audit_smoke(task,env/task/trial/SLOTS[task]["arm"],proof,pin,first)
    save_once(target/f"{stage}_{number:02d}.json",encoded(report))
    print(json.dumps(report,sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=SLOTS)
    p.add_argument("stage",choices=("l1","smoke"))
    p.add_argument("job")
    p.add_argument("pin")
    for n in ("number","l1"):
        p.add_argument("--"+n,type=int,choices=range(1,100),default=1)
    verify(**vars(p.parse_args()))
