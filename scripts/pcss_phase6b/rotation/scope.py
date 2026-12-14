"""One closed H200 arm. All paths are derived from role, epoch and the fixed round."""
import hashlib
import json
import math
from pathlib import PurePosixPath
import re

from scripts.pcss_phase6b.p00.archive import digest, encoded, exists, guarded, load_bytes, require, stable
from tools.exp18.common import digest as semantic

ROOT = "/root/p6final_20261214"
SCHEMA = "P6_CLOSED_ARM_V1"
EPOCHS = tuple(range(0, 201, 5))
ROLES = ("MASTER", "EMA")
JOBS = tuple(role + "_" + mode for role in ROLES for mode in ("STANDARD", "FIXED"))
LOGS = ("START.json", "DONE.json", "POLICY.json", "epochs.jsonl", "steps.jsonl")
ARCHIVE = "ARM.tar.gz"


def address(task, arm):
    require(re.fullmatch(r"T0[1-8]", task) and arm in ("j0", "j1", "pcss"), "Outside formal scope")
    return f"{ROOT}/{task}/formal/{arm}"


def is_sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def weight(epoch):
    return f"checkpoints/E{epoch:03d}.pt"


def names(e2e):
    leaves = set(LOGS)
    for e in EPOCHS:
        leaves.update((weight(e), f"checkpoints/E{e:03d}.receipt.json"))
        if e:
            leaves.add(f"val/epoch_{e:03d}.json")
            leaves.update(f"val/{p}_{e:03d}_{j}.json" for j in JOBS for p in ("begin", "validation"))
            leaves.update(f"predictions/{e:03d}_{r}.{suffix}" for r in ROLES for suffix in ("json", "npz"))
    for e, r in e2e:
        leaves.update(f"val_e2e/{p}_{e:03d}_{r}_{m}.json" for m in ("STANDARD", "FIXED")
                      for p in ("begin", "validation"))
    return sorted(leaves)


def inventory_check(plan, task, arm):
    base = address(task, arm)
    p = plan["protection"]
    require(plan["schema"] == SCHEMA and plan["base"] == base and plan["seed"] in (42, 142)
            and is_sha(plan["claim_sha256"])
            and set(p["best"]) == set(ROLES) and set(p["last"]) == set(ROLES)
            and all(e in EPOCHS[1:] for e in p["best"].values()) and set(p["last"].values()) == {200}
            and p["recovery"] == [195, 200] and p["initial"] == 0, "Protection semantics changed")
    e2e = sorted({(e, r) for r in ROLES for e in (p["best"][r], 200)}) if plan["e2e"] else []
    refs = names(e2e)
    require(refs == [m["relative"] for m in plan["members"]], "Missing, duplicate or foreign members")
    keys = set()
    for m in plan["members"]:
        require(m["server_path"] == base+"/"+m["relative"] == "/"+m["member"] and is_sha(m["sha256"])
                and m["bytes"] > 0 and m["nlink"] == 1 and 0 <= int(m["mode"], 8) <= 0o777
                and (m["device"], m["inode"]) not in keys, "Unsafe file or member identity")
        keys.add((m["device"], m["inode"]))
    require(plan["torch_cpu_epochs"] == samples(p), "CPU state readback missing")


def retained(protection):
    return {0, 195, 200, *protection["best"].values(), *protection["last"].values()}


def samples(protection):
    return sorted(retained(protection) | {min(set(EPOCHS)-retained(protection))})


def choices(plan, keep):
    require(all(type(i) is int and i in EPOCHS for i in keep), "Invalid additional protected epoch")
    approved = sorted(set(EPOCHS)-retained(plan["protection"])-set(keep))
    require(approved, "No candidate after protection")
    return [weight(e) for e in approved]


def check_permit(permit, plan, task, arm):
    inventory_check(plan, task, arm)
    require(permit["schema"] == SCHEMA and permit["base"] == plan["base"]
            and permit["dependencies_closed"] is True and permit["plan_sha256"] == digest(encoded(plan))
            and all(is_sha(permit[k]) for k in ("receipt_sha256", "package_sha256", "index_update_sha256"))
            and permit["candidates"] == choices(plan, permit["keep"]), "Invalid authorization")


def entry(owned, relative, base, need_bytes=False):
    path = owned / relative
    with stable(path) as (stream, meta):
        stamp = guarded(path)
        if need_bytes:
            data = stream.read()
            pin = digest(data)
        else:
            data = None
            pin = hashlib.file_digest(stream, "sha256").hexdigest()
        require(guarded(path).st_ctime_ns == stamp.st_ctime_ns, "Member changed during freeze")
    name = base + "/" + relative
    return (dict(server_path=name, member=name[1:], relative=relative, sha256=pin, **meta,
                 ctime_ns=stamp.st_ctime_ns, allocated_bytes=getattr(stamp, "st_blocks", 0)*512), data)


def verify_clock(raw, epochs, policy=None, done=None):
    require(raw.endswith(b"\n"), "Uncommitted ledger suffix")
    rows = raw.splitlines()
    require(len(rows) == (200 if epochs else 4200), "Missing or duplicate ledger row")
    result, native, counts, active, normal = {}, [], [0]*6, 0, 0
    for i, raw_row in enumerate(rows, 1):
        row = json.loads(raw_row)
        if epochs:
            require(row["epoch"] == i and row["step"] == i*21, "Invalid epoch clock")
            if i in EPOCHS:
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
        require(semantic(native) == policy["native_sha256"] and counts == cfg["frozen_class_exposures"]
                == done["frozen_class_exposures"] == done["actual_class_exposures"]
                and normal == cfg["frozen_normal_slots"] == done["normal_slots"]
                and active == cfg["frozen_active_aux_steps"] == done["active"], "TRAIN totals mismatch")
    return result


def layout(owned, expected, removed=()):
    guarded(owned, True)
    require(not exists(owned / "HOLD.json"), "Conflicting terminal status")
    groups = {"checkpoints": set(), "val": set(), "predictions": set(), "val_e2e": set()}
    for relative in set(expected)-set(removed):
        if relative not in LOGS:
            parent, child = relative.split("/")
            groups[parent].add(child)
    for name, files in groups.items():
        folder = owned / name
        if files or exists(folder):
            guarded(folder, True)
            require({f.name for f in folder.iterdir()} == files, "Unplanned files or missing artifact in " + name)


def freeze(owned, task, arm, probe):
    base = address(task, arm)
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
    require((claim["task"], claim["arm"], claim["seed"], claim["formal_ordinal"]) == (task,arm,seed,int(task[1:]))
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
            == ("TRAIN_COMPLETE", 4200, 160, 0, 0), "Incomplete or invalid H200 arm")
    for key in ("steps", "epochs"):
        path = key+".jsonl"
        rows[path], raw = entry(owned, path, base, True)
        require(rows[path]["sha256"] == done[key+"_sha256"], "Ledger identity mismatch")
        epochs = verify_clock(raw, key == "epochs", policy, done)
    end = done["endpoint"]
    require(set(end["best"]) == set(ROLES) and end["checkpoint"] == epochs[200]["checkpoint"]
            and end["val"] == epochs[200]["val"], "Endpoint identity mismatch")
    protection = dict(initial=0, recovery=[195, 200], last={r: 200 for r in ROLES},
                      best={r: end["best"][r]["epoch"] for r in ROLES})
    require(all(e in EPOCHS[1:] for e in protection["best"].values()), "Invalid best epoch")
    e2e = done.get("e2e_endpoints", {})
    extra = sorted({(e, r) for r in ROLES for e in (protection["best"][r], 200)}) if e2e else []
    layout(owned, names(extra))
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
    if e2e:
        for e, role in extra:
            for mode in ("STANDARD", "FIXED"):
                job = role+"_"+mode
                tail = f"{e:03d}_{job}.json"
                name = "val_e2e/validation_"+tail
                result = read(name)
                for choice, boundary in (("BEST", protection["best"][role]), ("LAST", 200)):
                    if e == boundary:
                        verify_ref(e2e[role][choice][job], name)
                require(read("val_e2e/begin_"+tail) == result["binding"]
                        and result["binding"]["checkpoint_sha256"] == saved[e]["sha256"]
                        and result["binding"]["split"] == "VAL", "E2E identity mismatch")
    for e in samples(protection):
        probe(owned, binding, saved[e])
    data = dict(schema=SCHEMA, base=base, seed=seed, claim_sha256=digest(claim_raw),
                protection=protection, e2e=bool(extra),
                torch_cpu_epochs=samples(protection), members=[rows[k] for k in sorted(rows)])
    inventory_check(data, task, arm)
    return data
