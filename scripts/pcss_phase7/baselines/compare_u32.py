"""Validate the complete U32 treatment and the matched T02 start using archived journals only."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean,median

from scripts.pcss_phase6b.p00.archive import load_bytes,digest,encoded,save_once,require
from tools.exp18.common import digest as identity
from ..preflight import OUT
from . import u32

REF="70aa8e42b0f7061213eab98e308ab9eaa9e8b1bdbd65071bd12f8363e80b1bb5"


def read(path):
    return json.loads(load_bytes(path))


def read_arm(directory,receipt,smoke):
    stamp=digest(load_bytes(directory/"DONE.json"))
    policy,start,done=[read(directory/(k+".json")) for k in ("POLICY","START","DONE")]
    n=5 if smoke else 200
    raw=load_bytes(directory/"steps.jsonl")
    rows=[json.loads(r) for r in raw.splitlines()]
    require(stamp==receipt and digest(load_bytes(directory/"START.json"))==done["start_sha256"] and
            identity(policy)==done["policy_sha256"]==start["bindings"]["approval_sha256"] and
            digest(raw)==done["steps_sha256"] and done["stage"]==("smoke" if smoke else "formal") and
            done["effective_updates"]==21*n==len(rows) and done["val_passes"]==4*n//5 and
            done["status"]=="TRAIN_COMPLETE" and done["TEST"]==done["amp_skips"]==done["active"]==0 and
            done["seed"]==42 and done["arm"]=="j0" and start["initial_native_state_sha256"]==u32.T02 and
            start["e0_checkpoint"]["role_state_sha256"]==dict(MASTER=u32.T02,EMA=u32.T02),"Unmatched execution")
    for i,row in enumerate(rows,1):
        require(i==row["step"]==row["ema_updates"] and row["adamw_calls"]==1 and row["amp_skips"]==0
                and row["images"]==(28 if i%21==0 else 32) and row["epoch"]==(i-1)//21+1
                and row["criterion"]["updates"]==row["epoch"]-1 and 0<row["postclip"]["joint"]<=10.001,
                "Invalid step")
    return start,done,rows


def period(rows):
    pre=[r["preclip"]["joint"] for r in rows]
    return dict(first=rows[0]["step"],last=rows[-1]["step"],
                primary=sum(r["images"] for r in rows),
                lr_sum_by_group=[math.fsum(r["lr"][j] for r in rows) for j in range(3)],
                clipped_fraction=fmean(float(g>10.) for g in pre),preclip_median=median(pre),
                postclip_median=median(r["postclip"]["joint"] for r in rows),
                median_step_s=median(r["seconds"] for r in rows),
                peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows))


def compare(smoke):
    root=Path(os.environ["P7_ARCH"])
    ref=root.parent/"pcss-phase6-final-20261214/c02/input01"
    candidate=root/"B02"/("smoke01/j0" if smoke else "input01")
    public=OUT/"b02"
    receipt=read(public/"smoke_01.json")["gate"] if smoke else read(public/"formal01/ARCHIVE.json")["done_sha256"]
    a,da,x=read_arm(ref,REF,False)
    b,db,y=read_arm(candidate,receipt,smoke)
    n=5 if smoke else 200
    setup=b["u32"]
    require(a["recipe"]=="A0" and b["recipe"]=="U32" and a["evaluator_sha256"]==b["evaluator_sha256"]
            and a["adamw_group_parameter_tensors"]==b["adamw_group_parameter_tensors"] and
            setup["runtime"]=="8.4.117" and setup["warmup_steps"]==63 and setup["effective_lr0"]==u32.LR0 and
            setup["options"]["batch"]==setup["options"]["nbs"]==32 and setup["warmup_bias_lr"]==0. and
            setup["options"]["mosaic"]==1. and setup["options"]["close_mosaic"]==10,
            "Treatment or initial model differs")
    observed=u32.supply.audit(y,n)
    require(observed["primary_images"]==668*n and observed["mosaic_donors"]==3*min(n,190)*668 and
            all(db[k]==v for k,v in observed.items()),"Unexpected U32 exposure")
    for i,(r,s) in enumerate(zip(x[:n*21],y,strict=True),1):
        require(s["accumulate"]==1 and s["criterion"]==r["criterion"] and
                s["betas"]==[.9,.999] and s["weight_decay"]==[.0005,0.,0.] and len(s["lr"])==3 and
                all(math.isclose(t,u32.lr(i),abs_tol=1e-13) for t in s["lr"]),"Budget or clock")
    slices=[(1,63),(64,105)] if smoke else [(1,63),(64,1680),(1681,3990),(3991,4200)]
    records={k:dict(total=period(v[:n*21]),periods=[period(v[lo-1:hi]) for lo,hi in slices],
                    journal=d["steps_sha256"],warmup_start=v[0]["lr"],first_postwarmup=v[63]["lr"],
                    endpoint=v[n*21-1]["lr"]) for k,v,d in (("T02",x,da),("B02",y,db))}
    same=sum(r["native_batch_sha256"]==s["native_batch_sha256"] for r,s in zip(x[:n*21],y,strict=True))
    return dict(status="PASS_U32_FULL_BUDGET" if not smoke else "SMOKE_IN_MEMORY_ONLY",reference=REF,candidate=receipt,
                common_native=u32.T02,evaluator=b["evaluator_sha256"],updates_each=21*n,matched_tensor_batches=same,
                u32_supply=observed,arms=records,TEST=0,notes=["JOINT_RECIPE_PIPELINE_IMPLEMENTATION",
                    "DONORS_ARE_RAW_DRAWS_NOT_VISIBLE_INSTANCES","LR_SUM_IS_NOT_PARAMETER_DISPLACEMENT"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    report=compare(args.check)
    if not args.check:
        save_once(OUT/"b02/formal01/U32.json",encoded(report))
    print(report["status"],report["updates_each"],report["matched_tensor_batches"],report["u32_supply"])
