"""Offline B04/B05 wall-time and quota scenarios. No model, score, lease, claim or remote operation."""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import re
from statistics import median

from scripts.pcss_phase6b.p00.archive import digest, encoded, guarded, load_bytes, require, save_once
from scripts.pcss_phase7.storage import scope
from scripts.pcss_phase7.storage.scope import BUDGET, PIN
from scripts.pcss_phase7.replication import slots
from tools.exp18.common import digest as identity
from . import OFFLOAD, SPEC, dual

HERE = Path(__file__).resolve().parents[3]
PUBLIC = HERE/"results/pcss_phase7"
HISTORY = HERE/"results/pcss_phase6b/b06/planning.json"
HISTORY_PIN = "0413e7bfeaca262ff90c45e722c8c1c63f69e5f4f1b5b594e06e7e1ffeeac9e9"
ARCH = {"B04": "small05", "B05": "p205"}
ENGINE = "scripts.pcss_phase7.engine.downstream"
RECOVER = "scripts.pcss_phase7.architectures.recover"
SMALL_JOBS = ("b04_formal01", "b04_resume01", "b04_resume02")
# Immutable BEGIN and END digests from published batch011 and batch012.
PARENT_ATTEMPTS = (
    ("f6f87528023f1d3679a77ab089a4f8adf995197608d75412cd8c8d58fc39df2d",
     "e123167c69adefabe72daa851fdd4b0009fc9b7b18d0cbc59019fbaa95ce2830"),
    ("da01ceb8a552ce7ece510068ac4732f5adaea9985343c0db482bd9fdca2bb4e1",
     "f8353cf9a02cf0ad044269147f98a8a3ac36a6485f6438c4a7d5a5fa5a1192f0"),
)
SCHEDULE = json.loads(load_bytes(BUDGET))
SLOTS = slots.X | slots.SLOTS
RESERVED = slots.capacity(SLOTS)
CAP = SCHEDULE["limit"]["seconds"]
HOUR = 3600
JOBS = {"MASTER_STANDARD", "MASTER_FIXED", "EMA_STANDARD", "EMA_FIXED"}
require(digest(load_bytes(BUDGET)) == PIN and SCHEDULE["interval_fields"] ==
        ["planning_typical", "low", "high"] and CAP == 162000, "Unexpected budget")


def read(path):
    raw = load_bytes(path)
    return json.loads(raw), digest(raw)


def option(argv, flag):
    require(argv.count(flag) == 1 and argv.index(flag)+1 < len(argv), "Missing or repeated lease option")
    return argv[argv.index(flag)+1]


def small_history(jobs, extension):
    """Validate the sole permitted source change, including both original interruptions."""
    from .lineage import validate
    validate(extension)
    require(tuple(j["job"] for j in jobs) == SMALL_JOBS
            and [(j["status"],j["exit"]) for j in jobs] == [("HOLD",-15),("HOLD",1),("PASS",0)]
            and [j["bundle"] for j in jobs] == [extension["parent_bundle"]]*2+[extension["bundle"]]
            and tuple((j["begin"],j["receipt"]) for j in jobs[:2]) == PARENT_ATTEMPTS
            and all(j["seed"]=="42" and scope.is_sha(j["begin"]) and scope.is_sha(j["receipt"])
                    and 0 < j["elapsed_ns"] <= j["total_ns"] <= CAP*10**9 for j in jobs)
            and all(b["total_ns"]-b["elapsed_ns"] >= a["total_ns"] for a,b in zip(jobs,jobs[1:])),
            "Changed B04 execution order or source")
    return [{k:j[k] for k in ("job","status","exit","bundle","begin","receipt","elapsed_ns","total_ns")}
            for j in jobs]


def small_lease(root, row, previous, jobs):
    """Validate the repair invocation against the original claim and sealed E145 boundary."""
    from ..preflight import PY
    require(row["job"] == SMALL_JOBS[-1] and row["argv"][:6] == [PY,"-u","-B","-m",RECOVER,"resume"]
            and tuple(previous["jobs"]) == SMALL_JOBS[:2] and previous["module"] == ENGINE,
            "Only s03 can run the B04 repair")
    private = root/"B04"
    inp = private/"input01"
    dest = private/"sessions01/B04"
    done, _ = read(inp/"DONE.json")
    extension = scope.recovery("B04",done)
    scope.recovery_files(dest/"formal/j0",extension)
    smoke,_ = read(PUBLIC/"b04/smoke_02.json")
    policy,stamp = read(inp/"POLICY.json")
    claim,token = read(dest/"CLAIM.json")
    require(previous["bundle"] == policy["implementation"]["bundle"] == extension["parent_bundle"]
            and policy["code_commit"] == extension["parent_commit"] == smoke["source_commit"]
            and stamp == extension["journal"]["POLICY.json"] and token == scope.SMALL_CLAIM
            and identity(policy) == done["policy_sha256"] == claim["policy_sha256"] == smoke["policy"] == scope.SMALL_POLICY
            and claim["gate"] == smoke["gate"] and claim["trial"] == "smoke02"
            and done["status"] == "TRAIN_COMPLETE" and done["stage"] == "formal"
            and done["seed"] == 42 and done["arm"] == "j0" and done["start_sha256"] == extension["journal"]["START.json"]
            and done["effective_updates"] == 4200 and done["val_passes"] == 160
            and done["amp_skips"] == done["TEST"] == 0, "Changed B04 parent policy or authorization")
    flags = {"--task":"B04", "--trial":"smoke02", "--l1":"2", "--commit":extension["code_commit"],
             "--decision":smoke["decision"], "--gate":smoke["gate"], "--resume-pin":extension["checkpoint"],
             "--repair-gate":extension["gate_sha256"], "--repair-reference":extension["reference_sha256"]}
    args = row["argv"]
    require(len(args) == 6+2*len(flags) and dict(zip(args[6::2],args[7::2],strict=True)) == flags,
            "Changed B04 repair command")
    history = [dict(j,bundle=j["source"],receipt=j["end"]) for j in (jobs[key] for key in SMALL_JOBS)]
    small_history(history,extension)
    return extension


def ledger(root):
    """Bind every published accounting row to both Windows lease receipts. Include HOLD and retries."""
    jobs, batches, passed, pending = {}, {}, {}, set()
    files = sorted((PUBLIC/"resources").glob("batch[0-9][0-9][0-9].csv"))
    for path in files:
        raw = load_bytes(path)
        batches[path.stem] = digest(raw)
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
            job = row["job"]
            require(re.fullmatch("[a-z][a-z0-9_]{1,44}", job) and job not in jobs, "Duplicate or invalid lease")
            home = root/"logs"/path.stem/("log_"+job)
            b, start = read(home/"BEGIN.json")
            e, stop = read(home/"END.json")
            require(e["job"] == b["job"] == job and b["budget"] == PIN and b["source"] == row["bundle"]
                    and start == e["begin"] == row["begin"] and stop == row["receipt"] and e["elapsed_ns"] > 0
                    and b["used_ns"]+e["elapsed_ns"] == e["total_ns"] and e["utc_ns"] > b["utc_ns"]
                    and all(str(e[k]) == row[k] for k in ("elapsed_ns", "total_ns", "status"))
                    and ("" if e["exit"] is None else str(e["exit"])) == row["exit"]
                    and b["seed"] == row["seed"], "Accounting row mismatch")
            jobs[job] = dict(**e, end=stop, source=b["source"], argv=b["command"], seed=b["seed"])
    total = 0
    attempts = {}
    for row in sorted(jobs.values(), key=lambda r: r["total_ns"]):
        total += row["elapsed_ns"]
        require(total == row["total_ns"] <= CAP*10**9, "Missing or overlapping lease")
        args = row["argv"]
        if len(args) < 6 or args[5] not in ("formal", "resume"):
            continue
        module = args[4]
        require(module in (ENGINE, RECOVER, "scripts.pcss_phase7.kd.run", "scripts.pcss_phase7.d02.run"), "Unknown arm")
        task = "B03P" if module.endswith(".kd.run") else option(args, "--task")
        require(task in SLOTS and task not in passed and row["seed"] == str(SLOTS[task]["seed"])
                and (module in (ENGINE,RECOVER)) == (SLOTS[task]["arm"] != "pre")
                and (args[5] == "formal") == (task not in pending), "Unresolved formal identity")
        first = attempts.setdefault(task,dict(bundle=row["source"],module=module,elapsed_ns=0,jobs=[]))
        if module == RECOVER:
            require(task == "B04", "Wrong recovery task")
            extension = small_lease(root,row,first,jobs)
            first.update(semantic_recovery=extension)
            row = dict(row,semantic_recovery=extension,supervised_ns=first["elapsed_ns"]+row["elapsed_ns"])
        else:
            require(row["source"]==first["bundle"] and module==first["module"],"Changed resume implementation")
            if task == "B04":
                i = len(first["jobs"])
                require(i < 2 and row["job"] == SMALL_JOBS[i] and row["status"] == "HOLD"
                        and (row["begin"],row["end"]) == PARENT_ATTEMPTS[i], "Unknown B04 parent attempt")
        first["elapsed_ns"]+=row["elapsed_ns"]
        first["jobs"].append(row["job"])
        pending.add(task)
        if row["status"] == "PASS":
            require(row["exit"] == 0, "Incomplete formal lease")
            passed[task] = row
            pending.remove(task)
    return dict(jobs=jobs, batches=batches, passed=passed, attempts=attempts, pending=sorted(pending), elapsed_ns=total)


def measured(root, task, lease, pin, formal=False):
    """The DONE hash binds the epoch and step journals. Never open any prediction or evaluation file."""
    n = 200 if formal else 5
    done, stamp = read(root/"DONE.json")
    cfg, _ = read(root/"POLICY.json")
    start, start_pin = read(root/"START.json")
    config = cfg["config"]
    extension = scope.recovery(task,done) if formal else None
    require(formal or "semantic_recovery" not in done, "Smoke cannot use recovery")
    source = lease["source"]
    if extension is not None:
        require(lease["job"] == SMALL_JOBS[-1] and lease["semantic_recovery"] == extension
                and lease["source"] == extension["bundle"] and done["policy_sha256"] == scope.SMALL_POLICY,
                "Unexpected repair lease")
        source = extension["parent_bundle"]
    require(stamp == pin and done["status"] == "TRAIN_COMPLETE" and done["TEST"] == done["amp_skips"] == 0
            and done["stage"] == ("formal" if formal else "smoke") and done["arm"] == cfg["arm"] == "j0"
            and done["seed"] == config["seed"] == 42 and done["effective_updates"] == n*21
            and done["val_passes"] == n//5*4 and start_pin == done["start_sha256"]
            and cfg["task"] == config["p7_task"] == start["bindings"]["execution_id"] == task
            and cfg["implementation"]["bundle"] == source
            and identity(cfg) == done["policy_sha256"] == start["bindings"]["approval_sha256"]
            and cfg["assignment"] == SLOTS[task] and cfg["schedule"] == "H200"
            and (config["batch_size"], config["last_batch_size"], config["batches_per_epoch"]) == (32, 28, 21),
            "Unbound H200 run")
    if task in ARCH:
        require(config["activation_offload"] == OFFLOAD and config["architecture_spec"] == SPEC[task],
                "Architecture or transport changed")

    def lines(key):
        raw = load_bytes(root/(key+".jsonl"))
        require(raw.endswith(b"\n") and done[key+"_sha256"] == digest(raw), "Timing journal mismatch")
        return [json.loads(line) for line in raw.splitlines()]

    ep, steps = lines("epochs"), lines("steps")
    require(len(ep) == n and len(steps) == n*21 and all(
        u["step"] == i == u["ema_updates"] and u["epoch"] == (i-1)//21+1 and u["adamw_calls"] == 1
        and u["amp_skips"] == 0 and u["images"] == (28 if i%21 == 0 else 32)
        and math.isfinite(u["seconds"]) and u["seconds"] > 0 for i, u in enumerate(steps, 1)), "Step clock")
    if extension is not None:
        for row in steps:
            scope.check_repair(row)
    for i, r in enumerate(ep, 1):
        require(r["epoch"] == i and r["step"] == 21*i and 0 < r["train_seconds"] <= r["input_and_train_seconds"]
                and math.isfinite(r["seconds"]) and r["seconds"] >= r["input_and_train_seconds"]+r.get("val_seconds", 0)
                # E116 and E147 replay 3 and 5 credited steps. Their original timings stay in steps.jsonl.
                and (math.isclose(r["train_seconds"], sum(x["seconds"] for x in steps[21*i-21:21*i]))
                     or extension is not None and i in (116,147) and
                     r["train_seconds"] > sum(x["seconds"] for x in steps[{116:2418,147:3071}[i]:21*i]))
                and (("val_seconds" not in r and "val" not in r) if i%5 else
                     (r["val_seconds"] > 0 and set(r["val"]) == JOBS)), "Epoch clock")
    elapsed = lease["supervised_ns" if extension is not None else "elapsed_ns"]/1e9
    within = sum(t["seconds"] for t in steps)
    train = sum(r["input_and_train_seconds"] for r in ep)
    val = sum(r.get("val_seconds", 0) for r in ep)
    wall = sum(r["seconds"] for r in ep)
    require(math.isclose(within, done["train_seconds"]) and wall <= done["seconds"] <= elapsed, "Lease clock")
    details = dict(lease_s=elapsed, worker_s=done["seconds"], step_s=within, input_and_other_s=train-within,
                   val_s=val, boundary_and_other_s=wall-train-val, outside_epochs_s=elapsed-wall,
                   first_input_train_s=ep[0]["input_and_train_seconds"], workers=cfg["workers"],
                   gate=stamp, policy=done["policy_sha256"], epochs=done["epochs_sha256"], job=lease["job"])
    if extension is not None:
        actual = sum(r["train_seconds"] for r in ep)
        details.update(input_and_other_s=train-actual,replayed_timing_delta_s=actual-within)
    if task in ARCH:
        items = [u["activation_offload"] for u in steps]
        require(all(x["calls"] == 1 and x["pin_memory"] is True and x["scope"] == OFFLOAD["scope"]
                    and min(x["packed"], x["unpacked"], x["device_to_host_bytes"], x["host_to_device_bytes"]) > 0
                    for x in items), "Unverified CPU offload")
        details["hook_bytes"] = {k: sum(x[k] for x in items) for k in
                                 ("device_to_host_bytes", "host_to_device_bytes")}
    return done, ep, details


def smoke(root, task, number, book):
    trial = f"smoke{number:02d}"
    key = trial if task == "B01" else f"smoke_{number:02d}"
    report, pin = read(PUBLIC/task.lower()/(key+".json"))
    proof = report["lease"]
    lease = book["jobs"][proof["job"]]
    argv = lease["argv"]
    require(lease["status"] == "PASS" and lease["exit"] == 0 and lease["seed"] == "42"
            and argv[4:6] == [ENGINE, "smoke"] and option(argv, "--task") == task and option(argv, "--trial") == trial
            and all(proof[k] == lease[k] for k in ("begin", "elapsed_ns", "total_ns"))
            and report["TEST"] == report["amp_skips"] == 0 and report["val_passes"] == 4, "Smoke lease")
    if task == "B01":
        require(report["status"] == "TRAIN_COMPLETE" and report["effective_updates"] == 105, "HP80 receipt")
    else:
        require(report["status"] == "PASS_SMOKE" and report["task"] == task and report["seed"] == 42
                and report["steps"] == 105 and report["formal_updates"] == 0
                and proof["end"] == lease["end"] and proof["source"] == lease["source"], "Unpassed Smoke")
    home = root/task/trial/"j0"
    done, ep, x = measured(home, task, lease, report["gate"])
    resume, resume_pin = read(home/"RESUME.json")
    require(resume_pin == done["resume_sha256"] == report.get("resume", report.get("resume_sha256"))
            and resume["status"] == "PASS" and resume["TEST"] == 0 and resume["continuous"] == resume["reloaded"]
            and x["policy"] == report.get("policy", report.get("policy_sha256"))
            and report["checkpoint_bytes"] == done["endpoint"]["checkpoint"]["bytes"]
            and all(report[k] == done[k] for k in ("prediction_bytes", "peak_allocated_bytes", "peak_reserved_bytes")),
            "Recovery, identity or payload mismatch")
    x.update(public=pin, trial=trial, **{k: report[k] for k in
             ("checkpoint_bytes", "prediction_bytes", "peak_allocated_bytes", "peak_reserved_bytes")})
    if task in ARCH:
        mount, ref = read(home/"run/s01/MOUNTS.json")
        sums = load_bytes(home/"SHA256SUMS").decode().splitlines()
        with dual.for_task(task):
            sizes = dual._capacity(50*dual.GiB, 50*dual.GiB, x["prediction_bytes"], x["checkpoint_bytes"], 41)
            require(ref+"  run/s01/MOUNTS.json" in sums and mount["stage"] == "smoke"
                    and mount["system_dev"] != mount["data_dev"] and mount["system"] == f"{dual.ROOT}/{trial}/j0"
                    and mount["checkpoints"] == f"{dual.DATA}/{trial}/j0/checkpoints"
                    and all(report[k] == sizes[k] for k in ("system_required", "data_required")), "Volume mismatch")
        x.update(mounts=ref, system_required=report["system_required"], data_required=report["data_required"],
                 l1=report["decision"], resume=resume_pin)
    x["hot_epoch_s"] = [r["input_and_train_seconds"] for r in ep[1:]]
    x["hot_step_totals_s"] = [r["train_seconds"] for r in ep[1:]]
    x["boundary_s"] = ep[-1]["seconds"]-ep[-1]["input_and_train_seconds"]
    return x


def raw(x, reducer=median):
    return x["lease_s"]+195*reducer(x["hot_epoch_s"])+39*x["boundary_s"]


def hp80(root, book):
    trial = smoke(root, "B01", 1, book)
    record, archive = read(PUBLIC/"b01/formal01/ARCHIVE.json")
    lease = book["passed"]["B01"]
    require(record["status"] == "PASS_FORMAL_ARCHIVE" and record["task"] == "B01"
            and lease["argv"][4:6] == [ENGINE, "formal"] and option(lease["argv"], "--gate") == trial["gate"],
            "HP80 reference identity")
    _, ep, actual = measured(root/"B01/input01", "B01", lease, record["done_sha256"], formal=True)
    require(actual["policy"] == trial["policy"], "HP80 policy drift")
    projected = raw(trial)
    error = actual["lease_s"]-projected
    # Only blocks 2..40 follow an evaluation boundary. Each residual combines
    # supply, compute, checkpoint and evaluation differences, not just GPU time.
    cycle = 5*median(trial["hot_epoch_s"])+trial["boundary_s"]
    deviations = [sum(r["seconds"] for r in ep[i:i+5])-cycle for i in range(5, 200, 5)]
    return dict(smoke=trial, formal=actual, archive=archive, projected_s=projected,
                actual_minus_estimate_s=error, signed_error_pct_of_actual=-100*error/actual["lease_s"],
                actual_over_estimate=actual["lease_s"]/projected, naive_40_smokes_s=40*trial["lease_s"],
                cycle_residual_s=dict(low=min(deviations), median=median(deviations), high=max(deviations)))


def hours(typical, low, high):
    require(0 <= low <= typical <= high and math.isfinite(high), "Invalid time envelope")
    return dict(typical=typical, low=low, high=high, midpoint=(low+high)/2)


def estimate(task, x, ref):
    plan = hours(*SLOTS[task]["hours"])
    uncorrected = raw(x)
    typical = (uncorrected+ref["actual_minus_estimate_s"])/HOUR
    residual = 39*max(abs(v) for v in ref["cycle_residual_s"].values())
    # Additive anchor is central. Also stress a multiplicative transfer of the
    # full observed bias, the first-boundary uncertainty and original planning.
    low = max(0, min(typical, plan["low"], (raw(x, min)-residual)/HOUR))
    high = max(typical, plan["high"], (raw(x, max)+residual)/HOUR,
               raw(x, max)*ref["actual_over_estimate"]/HOUR)
    return dict(frozen_h=plan, raw_s=uncorrected, additive_correction_s=ref["actual_minus_estimate_s"],
                multiplicative_s=uncorrected*ref["actual_over_estimate"], block_stress_s=residual,
                raw_low_s=raw(x, min), raw_high_s=raw(x, max), projected_h=hours(typical, low, high),
                raw_components_s=dict(first_five_and_fixed=x["lease_s"],
                                      other_195_input_train=195*median(x["hot_epoch_s"]),
                                      other_39_boundaries=39*x["boundary_s"]),
                step_only_s=x["step_s"]+195*median(x["hot_step_totals_s"]),
                planning_delta_h=typical-plan["typical"])


def six(task, one, history):
    previous = history["measurements"][ARCH[task]]
    steps = previous["reference_seconds"]
    prior = previous["arm_hours"]
    j0 = one["projected_h"]
    arms = {"j0": j0}
    for arm in ("j1", "pcss"):
        ratio = steps[arm]/steps["j0"]
        typical = j0["typical"]+(ratio-1)*one["step_only_s"]/HOUR
        high = max(typical, prior[arm], j0["high"]*max(ratio, prior[arm]/prior["j0"]))
        arms[arm] = hours(typical, j0["low"], high)
    full = hours(*(2*sum(x[k] for x in arms.values()) for k in ("typical", "low", "high")))
    extra = hours(*(full[k]-j0[k] for k in ("typical", "low", "high")))
    limits, targets = SCHEDULE["limit"], SCHEDULE["target"]
    return dict(legacy_plan=HISTORY_PIN, legacy_six_h=previous["six_arm_hours"], hot_step_s=steps,
                hours_by_role=arms, six_formal_h=full, extra_five_h=extra, seeds=SCHEDULE["seed_pair"],
                total_H200=6, extra_H200=5, pool_H200=limits["H200"]-targets["H200"],
                deficit_H200=targets["H200"]+5-limits["H200"], total_updates=6*4200,
                extra_updates=5*4200, updates_with_X=targets["updates"]+5*4200,
                assigned=dict(RESERVED), available_H200=limits["H200"]-RESERVED["H200"],
                deficit_after_assignments_H200=RESERVED["H200"]+5-limits["H200"],
                updates_with_assignments=RESERVED["updates"]+5*4200,
                authorized_by_this_estimate=False)


def budget(task, book, one, set6):
    prior = book["passed"]
    require(task not in prior and task not in book["pending"], "Not a pre-formal estimate")
    used = book["elapsed_ns"]/1e9/HOUR
    other = [k for k in slots.X if k not in prior and k != task]
    reserved = [k for k in slots.SLOTS if k not in prior]
    conditional = hours(*(sum(SLOTS[k]["hours"][i] for k in reserved) for i in range(3)))
    # For an interrupted slot retain its full residual allocation until closure.
    # Count its consumed lease as spent, without also charging a new slot.
    formal_h = sum(book["attempts"][k]["elapsed_ns"] for k in prior)/1e9/HOUR
    held_h = sum(book["attempts"][k]["elapsed_ns"] for k in book["pending"])/1e9/HOUR
    engineering = used-formal_h-held_h
    lo, hi = SCHEDULE["engineering_hours"]
    remaining = [max(0, cost-engineering) for cost in ((lo+hi)/2, lo, hi)]
    eng = hours(*remaining)
    others = hours(*(sum(SLOTS[k]["hours"][i] for k in other) for i in range(3)))
    current = one["projected_h"]
    total = hours(*(used+eng[k]+others[k]+current[k] for k in ("typical", "low", "high")))
    combined = hours(*(total[k]+conditional[k] for k in ("typical", "low", "high")))
    hard = CAP/HOUR
    spare = {k: hard-total[k] for k in total}
    debt = {k: spare[k]-set6["extra_five_h"][k] for k in total}
    session = min(36000, (CAP*10**9-book["elapsed_ns"])//10**9-30)
    return dict(cap_h=hard, elapsed_h=used, passed_formal_h=formal_h, pending_formal_h=held_h,
                formal_sessions=book["attempts"], other_spent_h=engineering,
                remaining_engineering_h=eng, remaining_other_X=other, remaining_other_X_h=others,
                X_with_candidate_h=total, headroom_h_by_cost=spare, headroom_after_extra_five_h_by_cost=debt,
                remaining_conditional=reserved, remaining_conditional_h=conditional,
                committed_h=combined, committed_headroom_h={k: hard-combined[k] for k in combined},
                committed_headroom_after_extra_five_h={k: debt[k]-conditional[k] for k in combined},
                conditional_pins=slots.PINS, stress_exceeds_committed_ceiling=combined["high"] > hard,
                raw_unspent_h=hard-used, candidate_available_after_reserves_h={
                    k: hard-used-eng[k]-others[k] for k in total},
                headroom_if_full_engineering_reserved_h=hard-used-others["high"]-current["high"]-hi,
                unverified_or_interrupted=book["pending"], passed=sorted(prior), accounted_jobs=len(book["jobs"]),
                spent_ns=book["elapsed_ns"], batch_sha256=book["batches"], lease_ceiling_now_s=session,
                candidate_high_within_lease_ceiling=session >= math.ceil(current["high"]*HOUR),
                stress_exceeds_X_ceiling=spare["high"] < 0,
                stress_exceeds_frozen_arm=current["high"] > one["frozen_h"]["high"],
                typical_exceeds_frozen_arm=current["typical"] > one["frozen_h"]["high"])


def build(root, task, number=1, check=False):
    require(root.is_absolute() and root.parts[-2:] == ("exp18", "pcss-phase7-20261215")
            and root.resolve(strict=True) == root and 1 <= number <= 99, "Windows archive or trial")
    guarded(root, True)
    book = ledger(root)
    ref = hp80(root, book)
    if check:
        require(task is None, "Test mode has no candidate")
        candidate = smoke(root, "B02", 1, book)
        return dict(status="TIMING_SIGNATURES_ONLY", hp80=ref, u32_smoke=candidate, u32_raw_s=raw(candidate),
                    spent_ns=book["elapsed_ns"], jobs=len(book["jobs"]), claim=False)
    require(task in ARCH, "B04/B05 only")
    x = smoke(root, task, number, book)
    history, stamp = read(HISTORY)
    require(stamp == HISTORY_PIN, "B06 timing prior changed")
    one = estimate(task, x, ref)
    set6 = six(task, one, history)
    account = budget(task, book, one, set6)
    require(ledger(root) == book, "Accounting changed during projection")
    return dict(schema="P7_ARCH_COST_V2", status="ESTIMATE_ONLY", task=task, trial=x["trial"],
                budget=PIN, code=digest(load_bytes(Path(__file__).resolve())), smoke=x, hp80=ref, formal=one,
                two_seed_three_arm=set6, accounting=account, claim=False, formal_updates=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", nargs="?", choices=tuple(ARCH))
    cli.add_argument("--number", type=int, default=1)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    require((args.task is not None) != args.check and (not args.check or not args.out and args.number == 1),
            "Choose B04/B05 or read-only --check")
    report = build(Path(os.environ["P7_ARCH"]), args.task, args.number, args.check)
    if args.out:
        target = args.out.absolute()
        require(target.parent == PUBLIC/args.task.lower() and target.resolve() == target and
                re.fullmatch(r"cost_[0-9]{2}(?:_[0-9]{2})?\.json", target.name)
                and target.name.startswith(f"cost_{args.number:02d}"), "Expected new task cost_NN.json")
        save_once(target, encoded(report))
        require(load_bytes(target) == encoded(report), "Cost publication mismatch")
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
