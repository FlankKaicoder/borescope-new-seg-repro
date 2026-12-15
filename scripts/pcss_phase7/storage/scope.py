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
    return {0,*p["recovery"],*p["best"].values(),*p["last"].values()}


def samples(p):
    return sorted(retained(p)|{5})


def inventory_check(plan, task, arm):
    base=address(task,arm)
    stop=horizon(task)
    p=plan["protection"]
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
    result, native, counts, active, normal = {}, [], [0]*6, 0, 0
    for i, raw_row in enumerate(rows, 1):
        row = json.loads(raw_row)
        if epochs:
            require(row["epoch"] == i and row["step"] == i*21, "Invalid epoch clock")
            if i in points(policy["task"]):
                result[i] = row
            else:
                require("checkpoint" not in row and "val" not in row, "Unexpected checkpoint beyond cadence")
        else:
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
            require(read("val/begin_"+tail) == b and all(b[k] == v for k,v in binding.items())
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
        probe(owned, binding, saved[e])
    data = dict(schema=SCHEMA, base=base, seed=seed, claim_sha256=digest(claim_raw),
                protection=protection, e2e=False,
                torch_cpu_epochs=samples(protection), members=[rows[k] for k in sorted(rows)])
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
