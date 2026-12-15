"""Reuse the P6 receipt chain with variable H200/F50 horizons and explicit Phase 7 claims."""
import json
import math
from pathlib import Path,PurePosixPath
from unittest.mock import patch

from scripts.pcss_phase6b.p00.archive import digest, encoded, guarded, load_bytes, require
from scripts.pcss_phase6b.rotation import scope as previous
from scripts.pcss_phase6b.rotation.scope import entry,weight,layout,is_sha,ROLES,JOBS,LOGS
from tools.exp18.common import digest as semantic

ROOT="/root/p7_20261215"
SCHEMA="P7_DOWNSTREAM_V1"
BUDGET=Path(__file__).resolve().parents[3]/"configs/pcss_phase7/budget.json"
PIN="055ae705f55e749162e58d2ab07390618b8314bcfb40c2a767649edf1f304dca"
require(digest(load_bytes(BUDGET))==PIN,"Budget pin")
from scripts.pcss_phase7.replication import slots
TASKS={t:s for t,s in (slots.X|slots.SLOTS).items() if s["arm"]!="pre"}
SMALL_CLAIM="0c50a067daf610c5ea6c8b4de16bb8db92db30d0cfca669e4925057d12331bda"
SMALL_POLICY="a16c8a0821d9cb91cabcca7cf01503823af2b9346b0aa0d0f1a08ce658b322f8"
EXTENSION="run/s03/EXTENSION.json"


def recovery(task, doc):
    """A completed B04 must explain its interrupted parent. No other arm admits this extension."""
    require(("semantic_recovery" in doc) == (task == "B04"), "Wrong recovery scope")
    if task != "B04":
        return None
    from ..architectures import lineage
    extension=doc["semantic_recovery"]
    require(isinstance(extension,dict),"Missing B04 recovery identity")
    return lineage.validate(extension)


def epoch_binding(parent, extension, epoch):
    require("semantic_recovery" not in parent and
            (extension is None or parent["execution_id"]=="B04"), "Changed parent binding")
    return dict(parent,semantic_recovery=extension) if extension is not None and epoch>=150 else parent


def recovery_files(owned, extension):
    require(load_bytes(owned/EXTENSION)==encoded(extension) and
            digest(load_bytes(owned/"run/s02/HOLD.json"))==extension["journal"]["run/s02/HOLD.json"],
            "B04 HOLD or extension changed")


def check_val_binding(parent, extension, epoch, actual):
    expected=epoch_binding(parent,extension,epoch)
    if "semantic_recovery" in expected:
        require(recovery("B04",actual)==extension,"Changed B04 VAL recovery")
    require(("semantic_recovery" in actual)==("semantic_recovery" in expected) and
            all(actual.get(k)==v and k in actual for k,v in expected.items()),"Wrong VAL lineage")


def check_repair(row):
    """Check the exact post-context receipt emitted by finite_semantic.protect, without importing Torch."""
    step=row["step"]
    require(type(step) is int and 1<=step<=4200 and
            ("semantic_repair" in row)==(step>=3072), "Wrong repair window")
    if step<3072:
        return False
    info=row["semantic_repair"]
    require(isinstance(info,dict) and type(info.get("step")) is int and info["step"]==step and
            type(info.get("applied")) is bool and type(info.get("bad")) is int, "Invalid repair receipt")
    if not info["applied"]:
        require(step!=3072 and info==dict(step=step,applied=False,bad=0,fp32_min=None,fp32_max=None),
                "Missing first retry or unexpected native fields")
        return False
    require(set(info)=={"step","applied","bad","fp32_min","fp32_max","outside_fp16_range","bn_updates",
                        "gradients","cast_gradients_equal"}, "Incomplete retry evidence")
    lo,hi=info["fp32_min"],info["fp32_max"]
    n=(28 if step%21==0 else 32)*128*80*80
    outside=info["outside_fp16_range"]
    require(0<info["bad"]<=n and (step!=3072 or info["bad"]==3) and
            all(type(v) in (float,int) and math.isfinite(v) for v in (lo,hi)) and lo<=hi and
            type(outside) is int and 0<=outside<=n and bool(outside)==(lo < -65504 or hi > 65504) and
            (not (hi < -65504 or lo > 65504) or outside==n) and
            type(info["bn_updates"]) is int and info["bn_updates"]==1 and
            info["gradients"]==["activated","beta","conv","gamma","input","lifted","output","weight"] and
            info["cast_gradients_equal"] is True, "Invalid FP32 retry, gradients or BN clock")
    return True


def address(task,arm):
    require(task in TASKS and arm==TASKS[task]["arm"],"Unexpected arm")
    return f"{ROOT}/{task}/formal/{arm}"


def horizon(task):
    return 50 if TASKS[task]["kind"]=="F50" else 200


def points(task):
    return tuple(range(0,horizon(task)+1,5))


def names(task):
    with patch.object(previous,"EPOCHS",points(task)):
        return previous.names([])


def retained(p):
    return {0,*p["recovery"],*p["best"].values(),*p["last"].values(),*p.get("semantic_boundaries",[])}


def samples(p):
    # Every new-source checkpoint must carry the extension, not only the final and selected states.
    return sorted(retained(p)|{5}|(set(range(150,201,5)) if "semantic_boundaries" in p else set()))


def inventory_check(plan, task, arm):
    base=address(task,arm)
    stop=horizon(task)
    p=plan["protection"]
    if "semantic_recovery" in plan or "semantic_boundaries" in p or plan["claim_sha256"]==SMALL_CLAIM:
        extension=recovery(task,plan)
        require(extension is not None and p.get("semantic_boundaries")==[145,150] and
                plan["claim_sha256"]==SMALL_CLAIM, "Invalid protected B04 lineage")
        pins={m["relative"]:m["sha256"] for m in plan["members"]}
        require(pins.get(weight(145))==extension["checkpoint"] and
                all(pins.get(k)==extension["journal"][k] for k in ("POLICY.json","START.json")),
                "Changed B04 parent members")
    require(plan["schema"]==SCHEMA and plan["seed"]==TASKS[task]["seed"] and plan["base"]==base and
            is_sha(plan["claim_sha256"]) and not plan["e2e"] and p["initial"]==0 and
            p["recovery"]==[stop-5,stop] and p["last"]=={r:stop for r in ROLES} and set(p["best"])==set(ROLES)
            and all(i in points(task)[1:] for i in p["best"].values())
            and plan["torch_cpu_epochs"]==samples(p),"Protected endpoints")
    require([m["relative"] for m in plan["members"]]==names(task),"Wrong members")
    seen=set()
    for m in plan["members"]:
        key=m["device"],m["inode"]
        require(m["server_path"]==base+"/"+m["relative"]=="/"+m["member"] and m["nlink"]==1
                and m["bytes"]>0 and is_sha(m["sha256"]) and key not in seen and 0<=int(m["mode"],8)<=0o777,
                "Member stamp")
        seen.add(key)


def verify_clock(raw, epochs, policy=None, done=None):
    require(raw.endswith(b"\n"), "Uncommitted ledger suffix")
    rows = raw.splitlines()
    stop=horizon(policy["task"])
    require(len(rows) == (stop if epochs else 21*stop), "Missing or duplicate ledger row")
    extension=recovery(policy["task"],done or {})
    if extension is not None:
        name,count=("epochs.jsonl",146) if epochs else ("steps.jsonl",3071)
        prefix=b"".join(raw.splitlines(keepends=True)[:count])
        require(digest(prefix)==extension["journal"][name],"B04 prefix changed")
    result, native, counts, active, normal = {}, [], [0]*6, 0, 0
    for i, raw_row in enumerate(rows, 1):
        row = json.loads(raw_row)
        if epochs:
            require("semantic_repair" not in row,"Repair evidence belongs to update rows")
            require(row["epoch"] == i and row["step"] == i*21, "Invalid epoch clock")
            if i in points(policy["task"]):
                result[i] = row
            else:
                require("checkpoint" not in row and "val" not in row, "Unexpected checkpoint beyond cadence")
        else:
            if extension is not None:
                check_repair(row)
            else:
                require("semantic_repair" not in row,"Unauthorized repair")
            require((row["step"], row["epoch"], row["batch_index"], row["adamw_calls"], row["amp_skips"],
                     row["ema_updates"]) == (i, (i-1)//21+1, (i-1)%21, 1, 0, i), "Invalid committed step")
            require(row["images"] == (28 if i%21 == 0 else 32)
                    and row["selected_class_exposures"] == row["class_exposures"]
                    and sum(row["class_exposures"]) == row["active_rois"], "Invalid TRAIN credit")
            native.append((row["native_batch_sha256"], row["trace_sha256"]))
            counts = [x+y for x,y in zip(counts,row["class_exposures"],strict=True)]
            normal += row["normal_images"]
            active += int(row["active_rois"] > 0)
            require(row["decoder_updates"] == active, "Decoder credit mismatch")
    if not epochs:
        cfg = policy["config"]
        require(semantic(native) == (done["observed_native_sha256"] if policy["task"] in ("B02","R01") else policy["native_sha256"]) and counts == cfg["frozen_class_exposures"]
                == done["frozen_class_exposures"] == done["actual_class_exposures"]
                and normal == cfg["frozen_normal_slots"] == done["normal_slots"]
                and active == cfg["frozen_active_aux_steps"] == done["active"], "TRAIN totals mismatch")
    return result


def freeze(owned, task, arm, probe):
    base = address(task, arm)
    stop = horizon(task)
    rows = {}

    def read(name):
        rows[name], raw = entry(owned, name, base, True)
        return json.loads(raw)

    def verify_ref(ref, name):
        require((ref["file"], ref["bytes"], ref["sha256"]) ==
                (name, rows[name]["bytes"], rows[name]["sha256"]), "Bound member digest differs")

    start, done = read("START.json"), read("DONE.json")
    seed, binding = done["seed"], start["bindings"]
    policy = read("POLICY.json")
    claim_raw = load_bytes(owned.parents[1]/"CLAIM.json")
    claim = json.loads(claim_raw)
    extension=recovery(task,done)
    if extension is not None:
        require(digest(claim_raw)==SMALL_CLAIM and semantic(policy)==SMALL_POLICY and
                policy["implementation"]["bundle"]==extension["parent_bundle"] and
                policy["code_commit"]==extension["parent_commit"] and
                all(rows[k]["sha256"]==extension["journal"][k] for k in ("START.json","POLICY.json")),
                "Changed original B04 policy, claim or START")
        recovery_files(owned,extension)
    if task in slots.SLOTS:
        require(policy["replication_sha256"]==claim["replication_sha256"]==slots.PINS[task],
                "Replication receipt mismatch")
    require(claim["trial"] in [f"smoke{n:02d}" for n in range(1,100)],"Bad Smoke reference")
    require((claim["task"],claim["arm"],claim["assignment"],claim["budget"])==(task,arm,TASKS[task],PIN)
            and claim["gate"]==digest(load_bytes(owned.parents[1]/claim["trial"]/arm/"DONE.json"))
            and (policy["task"], policy["arm"], policy["config"]["seed"]) == (task,arm,seed)
            and claim["policy_sha256"] == semantic(policy) == binding["approval_sha256"] == done["policy_sha256"]
            and semantic(policy["config"]) == binding["config_sha256"] and binding["execution_id"] == task
            and binding["source_sha256"] == semantic(policy["implementation"])
            and binding["replay_summary_sha256"] == policy["manifest"] and binding["plan_sha256"] == policy["plan_sha"]
            and start["code_commit"] == policy["code_commit"] == binding["code_commit"]
            and done["start_sha256"] == rows["START.json"]["sha256"], "Claim or policy binding changed")
    for doc in (start, done):
        require((doc["arm"], doc["stage"], doc["seed"]) == (arm, "formal", seed), "Wrong arm or stage")
    require((binding["arm_id"], binding["stage"], binding["seed"]) == (arm, "formal", seed)
            and binding["config_sha256"] == start["config_sha256"] and seed in (42, 142)
            and (done["status"], done["effective_updates"], done["val_passes"], done["TEST"], done["amp_skips"])
            == ("TRAIN_COMPLETE", 21*stop, 4*stop//5, 0, 0), "Incomplete or invalid downstream arm")
    for key in ("steps", "epochs"):
        path = key+".jsonl"
        rows[path], raw = entry(owned, path, base, True)
        require(rows[path]["sha256"] == done[key+"_sha256"], "Ledger identity mismatch")
        epochs = verify_clock(raw, key == "epochs", policy, done)
    end = done["endpoint"]
    require(set(end["best"]) == set(ROLES) and end["checkpoint"] == epochs[stop]["checkpoint"]
            and end["val"] == epochs[stop]["val"], "Endpoint identity mismatch")
    protection = dict(initial=0, recovery=[stop-5, stop], last={r: stop for r in ROLES},
                      best={r: end["best"][r]["epoch"] for r in ROLES})
    if extension is not None:
        require(epochs[145]["checkpoint"]["sha256"]==extension["checkpoint"],"B04 resume point changed")
        protection["semantic_boundaries"]=[145,150]
    require(all(e in points(task)[1:] for e in protection["best"].values()), "Invalid best epoch")
    e2e = done.get("e2e_endpoints", {})
    require(not e2e, "Unexpected unscheduled runs")
    layout(owned,names(task))
    saved = {0: start["e0_checkpoint"], **{e: r["checkpoint"] for e, r in epochs.items()}}
    winners = {}
    for e, ref in saved.items():
        name = weight(e)
        rows[name], _ = entry(owned, name, base)
        verify_ref(ref, name)
        require(read(f"checkpoints/E{e:03d}.receipt.json") == ref and (ref["epoch"], ref["step"]) == (e, 21*e)
                and set(ref["role_state_sha256"]) == set(ROLES)
                and all(is_sha(v) for v in ref["role_state_sha256"].values())
                and all(is_sha(ref[k+"_sha256"]) for k in ("criterion_state", "policy", "payload_state")),
                "Checkpoint receipt changed")
        if not e:
            continue
        jobs = epochs[e]["val"]
        prediction = epochs[e]["predictions"]
        require(prediction["status"] == "PASS" and prediction["epoch"] == e and set(prediction["roles"]) == set(ROLES)
                and prediction["checkpoint_sha256"] == ref["sha256"], "Uncommitted prediction")
        marker = read(f"val/epoch_{e:03d}.json")
        require(set(jobs) == set(JOBS) and marker == dict(epoch=e, checkpoint_sha256=ref["sha256"],
                                                         split="VAL", jobs=jobs), "Incorrect VAL marker")
        for job, val in jobs.items():
            role, mode = job.split("_")
            tail = f"{e:03d}_{job}.json"
            path = "val/validation_"+tail
            result = read(path)
            verify_ref(val, path)
            b = result["binding"]
            check_val_binding(binding,extension,e,b)
            require(read("val/begin_"+tail) == b
                    and (b["epoch"], b["step"], b["role"], b["mode"], b["split"]) == (e, e*21, role, mode, "VAL")
                    and b["checkpoint_sha256"] == ref["sha256"]
                    and b["evaluation_state_sha256"] == ref["role_state_sha256"][role]
                    and result["evaluation_sha256"] == semantic(result["evaluation"]), "VAL binding mismatch")
            if mode != "STANDARD":
                continue
            score = sum(float(result["evaluation"][k+"_map"]) for k in ("box", "mask"))
            require(math.isfinite(score), "Nonfinite selection score")
            if role not in winners or score >= winners[role]["fitness"]:
                winners[role] = dict(epoch=e, checkpoint=ref, val_receipt=val, fitness=score)
            prefix = f"predictions/{e:03d}_{role}"
            npz = prefix+".npz"
            rows[npz], _ = entry(owned, npz, base)
            inv = read(prefix+".json")
            pred = inv["receipt"]
            images = inv["images"]
            bound = prediction["roles"][role]
            require(bound["npz"] == inv["archive"]
                    and bound["receipt"] == dict(file=PurePosixPath(prefix+".json").name,
                        **{k:rows[prefix+".json"][k] for k in ("bytes","sha256")}), "Prediction clock mismatch")
            require(len(images) == len({r["image_id"] for r in images}) == 154 and sum(x["gt"] for x in images) == 296
                    and pred["schema"] == "PCSS_PHASE6_DENSE_STANDARD_V1"
                    and (pred["status"], pred["split"], pred["TEST"], pred["epoch"], pred["role"], pred["arm"],
                         pred["mode"], pred["prediction_view"]) == ("PASS","VAL",0,e,role,arm,"STANDARD","one_to_many")
                    and pred["checkpoint_sha256"] == ref["sha256"] and pred["binding_sha256"] == semantic(b)
                    and pred["role_state_sha256"] == ref["role_state_sha256"][role]
                    and pred["formal_standard_val_receipt_sha256"] == val["sha256"]
                    and pred["image_index_sha256"] == semantic(images)
                    and pred["evaluation_sha256"] == result["evaluation_sha256"]
                    and inv["archive"] == dict(file=PurePosixPath(npz).name, sha256=rows[npz]["sha256"],
                                               bytes=rows[npz]["bytes"]), "Prediction binding mismatch")
    require(end["best"] == winners, "Best identities do not match committed STANDARD history")
    require(sum(r["predictions"]["bytes"] for r in epochs.values()) == done["prediction_bytes"]
            == sum(m["bytes"] for k,m in rows.items() if k.startswith("predictions/")), "Prediction size mismatch")
    for e in samples(protection):
        probe(owned, epoch_binding(binding,extension,e), saved[e])
    data = dict(schema=SCHEMA, base=base, seed=seed, claim_sha256=digest(claim_raw),
                protection=protection, e2e=False,
                torch_cpu_epochs=samples(protection), members=[rows[k] for k in sorted(rows)])
    if extension is not None:
        data["semantic_recovery"]=extension
    inventory_check(data, task, arm)
    return data

def choices(plan,keep):
    require(plan["type"]=="complete" and plan["budget"]==PIN and plan["base"]==address(plan["task"],plan["arm"]),
            "Incomplete arm or unknown budget")
    require(all(type(i) is int and i in points(plan["task"]) for i in keep),"Invalid additional protections")
    allowed=set(points(plan["task"]))-retained(plan["protection"])-set(keep)
    require(allowed and 0 not in allowed,"No intermediate members")
    result=[weight(e) for e in allowed]
    result.extend(f"predictions/{e:03d}_{r}.npz" for e in allowed for r in ROLES)
    return sorted(result)


def check_permit(permit,plan,task,arm):
    inventory_check(plan,task,arm)
    require(permit["schema"]==SCHEMA and permit["base"]==plan["base"] and permit["dependencies_closed"] is True
            and permit["plan_sha256"]==digest(encoded(plan)) and plan["arm"]==arm and plan["task"]==task
            and all(is_sha(permit[k]) for k in ("receipt_sha256","package_sha256","index_update_sha256"))
            and permit["candidates"]==choices(plan,permit["keep"]),"Invalid authorization")
