"""Pin the transferred state and all matched updates at both Smoke and full closure."""
import json
import math
import os
from pathlib import Path

from tools.exp18.common import digest, require, sha256
from scripts.pcss_phase6b.p00.archive import load_bytes
from ..stages import checks
from . import slots

D02 = {"R03":"D02A","R04":"D02N"}
PROTECTED = "f8962ab0fbc062885d1c7e289bc0f937982ea47e08364813bd09af692ea0fca3"
NATIVE = "8326460c96ff8b0c73e0f8a1df6dd6fa77db0135de4d9faeb58651f1f26707a7"
EVALUATOR = "7332fdfe473f44ba9cb51e9958fcf5995d613b4d816409d39286548664f8596c"


def arm(path, pin, task, n):
    require(path.resolve(strict=True)==path and sha256(path/"DONE.json")==pin, "DONE changed")
    def read(name):
        return json.loads(load_bytes(path/name))
    done=read("DONE.json")
    policy=read("POLICY.json")
    start=read("START.json")
    cfg=policy["config"]
    spec=(slots.SLOTS|slots.X).get(task,dict(arm="j0",seed=142))
    require(done["TEST"]==done["amp_skips"]==done["active"]==done["normal_slots"]==0 and
            done["status"]=="TRAIN_COMPLETE" and done["stage"]==("smoke" if n==105 else "formal")
            and done["effective_updates"]==n and done["val_passes"]==n//105*4
            and spec["seed"]==done["seed"]==start["seed"]==cfg["seed"]
            and spec["arm"]==done["arm"]==policy["arm"]==start["arm"]
            and start["evaluator_sha256"]==EVALUATOR and policy["task"]==task
            and start["bindings"]["approval_sha256"]==done["policy_sha256"]==digest(policy)
            and start["bindings"]["execution_id"]==task and cfg["recipe"]=="A0"
            and start["recipe"]=="A0" and cfg["test_authorized"] is False
            and start["e0_checkpoint"]["role_state_sha256"]==dict.fromkeys(("MASTER","EMA"),
                start["initial_model_state_sha256"]), "Control, role, policy or E000 differs")
    for file,key in (("START.json","start"),("epochs.jsonl","epochs"),("steps.jsonl","steps")):
        require(sha256(path/file)==done[key+"_sha256"],"Journal changed")
    if task in slots.SLOTS:
        require(policy["assignment"]==spec and policy["replication_sha256"]==slots.PINS[task]
                and cfg["p7_task"]==task,"Changed assignment")
    rows=[json.loads(x) for x in load_bytes(path/"steps.jsonl").splitlines()]
    require(len(rows)==n and all(r["step"]==r["ema_updates"]==i and not r["amp_skips"]
            and r["adamw_calls"]==1 and r["normal_images"]==0 for i,r in enumerate(rows,1)),
            "Incomplete updates")
    trace=digest([(r["native_batch_sha256"],r["trace_sha256"]) for r in rows])
    require(trace==checks.SUPPLY[spec["seed"]][n] and
            policy["native_sha256"]==checks.SUPPLY[spec["seed"]][1050 if task.startswith("F") else 4200],
            "Frozen replay differs")
    return policy,start,rows


def compare(reference,rows):
    keys=("native_batch_sha256","trace_sha256","step","epoch","batch_index","images","criterion","lr",
          "ema_updates","class_exposures","selected_class_exposures","active_rois","normal_images")
    for a,b in zip(reference[:len(rows)],rows,strict=True):
        require(all(a[k]==b[k] for k in keys),"Mismatched treatment clock or input")


def transfer(t, policy, start, evidence, base):
    old=D02[t]
    p,s,_=arm(base/old/"input01",evidence["controls"][old],old,4200)
    proof=start["prefix"]["d02"]
    source=s["prefix"]["d02"]
    require(proof==dict(source,protected=PROTECTED) and proof["tensors"]==500
            and proof["stage"]=="formal" and proof["task"]==old+"P" and proof["updates"]==2000
            and proof["sha256"]==policy["config"]["p7_transfer"]["sha256"]
            and policy["config"]["p7_transfer"]==p["config"]["p7_transfer"]
            and start["initial_native_state_sha256"]==start["initial_model_state_sha256"]!=NATIVE
            and start["initial_projection_sha256"] is start["initial_decoder_sha256"] is None,
            "Transfer must reuse the same 500 trained tensors and protect the other 344")
    return dict(upstream=old+"P",prefix=proof["sha256"],moved=500,retained=344,
                subset=proof["result"],head=proof["protected"],independent_pretraining=False)


def stage(t,policy,start,rows):
    from . import new_stage as fresh
    fresh.clock_context()
    seed,branch=start["seed"],start["arm"]
    gate=slots.ROOT/"results/pcss_phase7/a02/calibration01/S_GATE.json"
    meta=start["p7_stage_identity"]
    init=meta["start"]
    expected=json.loads(load_bytes(gate))["starts"][str(seed)]
    new=expected["source"]["new_tensors"] if branch=="j1" else []
    require(meta["task"]==t and meta["gate"]==sha256(gate)==policy["config"]["p7_stage"]["sha256"]==fresh.GATE
            and init==dict(slots.EVIDENCE[t]["starts"][str(seed)],new_tensors=new)
            and meta["calibration"]==fresh.CAL and meta["initial_scale"]==1 and meta["fresh_ema"]
            and meta["horizon"]==50 and meta["native_moments"] and start["pcss_weight"]==0
            and start["initial_projection_sha256"]==(expected["projection"] if new else None)
            and start["initial_native_state_sha256"]==init["source_master"]
            and start["e0_checkpoint"]["criterion_state_sha256"]==digest(checks.gains(seed,0)),
            "Incorrect U32 or projection source")
    ledger=checks.verify_steps(t,rows,seed,fresh.CAL)
    coeff=[r["loss_weights"]["supcon"] for r in rows]
    return dict(parent=init["parent"],checkpoint=init["sha256"],moments=meta["native_moments"],
                betas=[.9,.999],native_adamw=start["native_adamw_signature_sha256"],lr=digest([r["lr"] for r in rows]),
                clock=ledger["last"],peak=max(coeff),sum_weight=math.fsum(coeff),
                weighted_steps=sum(x>0 for x in coeff),mean_supcon=math.fsum(r["supcon_loss"] or 0 for r in rows)/len(rows))


def audit(task,path,pin,smoke):
    evidence=slots.EVIDENCE[task]
    root=Path(os.environ["P7_ARCH"])
    n=105 if smoke else (4200 if task in D02 else 1050)
    policy,start,rows=arm(path,pin,task,n)
    matched=evidence["paired"].get(task)
    result=dict(candidate=pin,task=task,seed=start["seed"],updates=n,TEST=0,
                initial=start["initial_native_state_sha256"],evaluator=EVALUATOR,
                trace=checks.SUPPLY[start["seed"]][n],decision=slots.PINS[task])
    if task in D02:
        control=evidence["controls"]["T06"]
        p,s,r=arm(root.parent/"pcss-phase6-final-20261214/d06/input01",control,"T06",4200)
        compare(r,rows)
        require({k:v for k,v in policy["config"].items() if k not in ("p7_task","p7_transfer")}==p["config"]
                and policy["recipe_sha256"]==p["recipe_sha256"] and s["initial_native_state_sha256"]==NATIVE
                and start["post_native_cpu_rng_sha256"]==s["post_native_cpu_rng_sha256"]
                and s["native_adamw_signature_sha256"]==start["native_adamw_signature_sha256"]
                and {k:v for k,v in start["prefix"].items() if k!="d02"}==s["prefix"]
                and all(a["loss_weights"]==b["loss_weights"] for a,b in zip(r,rows)),
                "T06 A0 policy or optimizer mismatch")
        result.update(transfer(task,policy,start,evidence,root),baseline=control,status="PASS_D02_REPEAT")
    else:
        result.update(stage(task,policy,start,rows),status="PASS_U32_F50")
    if matched:
        ref=evidence["controls"][matched]
        count=4200 if task in D02 else 1050
        p,s,r=arm(root/matched/"input01",ref,matched,count)
        compare(r,rows)
        require(all(p[k]==policy[k] for k in ("recipe_sha256","manifest","native_sha256","environment"))
                and s["native_adamw_signature_sha256"]==start["native_adamw_signature_sha256"]
                and s["post_native_cpu_rng_sha256"]==start["post_native_cpu_rng_sha256"],
                "Unmatched initialization")
        if task in D02:
            other=transfer(matched,p,s,evidence,root)
            require(result["head"]==other["head"] and result["subset"]!=other["subset"],"D02 pair identity")
        else:
            other=stage(matched,p,s,r)
            require(all(other[k]==result[k] for k in ("moments","parent","checkpoint","betas"))
                    and s["initial_native_state_sha256"]==result["initial"] and result["weighted_steps"]==n
                    and not other["weighted_steps"],"F50 pairing")
        result.update(matched=matched,matched_done=ref,matched_updates=n)
    return result
