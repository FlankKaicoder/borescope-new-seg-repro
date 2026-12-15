"""Windows audit of sealed Phase 7 S01–04, D01 and D03 journals. No model or image I/O."""
import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, median
from types import SimpleNamespace

from tools.exp18.common import digest, require, sha256
from tools.exp18.schedule import point
from scripts.pcss_phase6b.analysis import common as c
from scripts.pcss_phase7.a04 import contrast as val
from scripts.pcss_phase7.a03.identity import PIN
from scripts.pcss_phase7.stages import checks as stage
from scripts.pcss_phase7.stages.inputs import PREFIX, REPLAY, SEEDS
from scripts.pcss_phase7.stages.state import weights
from . import calibrate, install, receipts, window_review
from .checks import Historical

TASKS = (*stage.SLOTS, "D01", "D03")
CONTROL = {"S02": "S01", "S04": "S03"}
PUBLIC = val.PUBLIC
S_GATE = "6548580c232356720e01af9ecefc7a6fc797c298657e7332dfc4f850a400591a"
D_GATE = "3a99886d4568fccb43bf993bbef032b33421b5239311265512b29df6c58d3788"
RUNTIME = "4d0369be83cccbcdebb5be19694d16439bbd249f886b0c900bad0db348b5e072"
CLASS_IDS = (0, 1, 2, 3, 4, 6)
ZERO = [0] * 6
AUX = ("supcon", "pcss", "local")
METRICS = (*val.MEASURES, "mask_tp", "mask_fp", "mask_fn")


def hashes(*pins):
    return all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in pins)


def collect(private, task):
    proof = val.frozen(private, task)
    track = val.trajectory(private, task, proof)
    if task in val.HIST:
        folder = ("c" if task == "T02" else "d") + task[1:]
        root = private.parent/"pcss-phase6-final-20261214"/folder/"input01"
    else:
        root = private/task/"input01"
    files = {n: c.safe(root/n) for n in ("DONE.json", "POLICY.json", "START.json", "steps.jsonl", "epochs.jsonl")}
    d, p, s = [c.read(files[k+".json"]) for k in ("DONE", "POLICY", "START")]
    n, seed = proof["horizon"], proof["seed"]
    cfg = p["config"]
    require(sha256(files["DONE.json"]) == proof["done"] and d["start_sha256"] == sha256(files["START.json"])
            and sha256(files["steps.jsonl"]) == d["steps_sha256"]
            and sha256(files["epochs.jsonl"]) == d["epochs_sha256"]
            and d["policy_sha256"] == digest(p) == s["bindings"]["approval_sha256"]
            and digest(cfg) == s["config_sha256"] == s["bindings"]["config_sha256"]
            and s["bindings"]["source_sha256"] == digest(p["implementation"])
            and s["bindings"]["execution_id"] == p["task"] == task
            and d["arm"] == p["arm"] == s["arm"] == s["bindings"]["arm_id"]
            and s["seed"] == d["seed"] == cfg["seed"] == seed == cfg["decoder_seed"]
            and d["stage"] == s["stage"] == "formal" and d["status"] == "TRAIN_COMPLETE"
            and d["effective_updates"] == 21*n and d["val_passes"] == 4*n//5
            and d["amp_skips"] == d["TEST"] == 0 and cfg["test_authorized"] is False
            and s["evaluator_sha256"] == val.run.val.EVALUATOR_SHA256
            and s["bindings"]["prediction_view"] == "one_to_many", "Receipt chain or evaluation identity")
    if task not in val.HIST:
        require(p["assignment"] == val.TASKS[task] and cfg["p7_task"] == task
                and p["schedule"] == p["assignment"]["kind"] and p["code_commit"] == s["code_commit"]
                and p["implementation"]["protocol"] == val.PINS["budget"]
                and p["implementation"]["runtime"] == RUNTIME, "Formal allocation or runtime")
    rows, epochs = [[json.loads(line) for line in files[k+".jsonl"].read_bytes().splitlines()]
                    for k in ("steps", "epochs")]
    require(len(rows) == 21*n and len(epochs) == n and d["endpoint"]["checkpoint"] == epochs[-1]["checkpoint"]
            and all(d["endpoint"]["best"][role]["epoch"] == track["best"][role] for role in c.ROLES),
            "Missing steps, checkpoints or wrong endpoint")
    return SimpleNamespace(task=task, proof=proof, track=track, n=n, seed=seed, cfg=cfg, policy=p, start=s,
                           done=d, rows=rows, epochs=epochs)


def criterion(arm, closed):
    if arm.n == 50:
        return stage.gains(arm.seed, closed)
    many = weights(closed)
    return dict(updates=closed, o2m=many, o2o=1.-many, o2m_copy=.8, final_o2m=.1, total=1.)


def verify_base(a):
    s, p, cfg, seed, d = a.start, a.policy, a.cfg, a.seed, a.done
    # The archived supplier path is a POSIX string even on Windows.
    require(cfg["prefix"] == dict(PREFIX, path=Path(PREFIX["path"]).as_posix())
            and s["prefix"]["transfer_sha256"] == PREFIX["sha256"]
            and p["manifest"] == REPLAY[seed][0] == s["bindings"]["replay_summary_sha256"]
            and p["plan_sha"] == s["bindings"]["plan_sha256"]
            and cfg["recipe"] == s["recipe"] == "A0" and cfg["clip_global_norm"] == 10
            and cfg["supcon"] == 8 and cfg["schedule_epochs"] == 200
            and p["environment"] == "7e123028b75832b5f4e29fa3a0c4af5ae2032d91f91f6cb87acbb597ddf7f272"
            and hashes(s["initial_native_state_sha256"], s["initial_model_state_sha256"],
                       s["post_native_cpu_rng_sha256"], s["native_adamw_signature_sha256"]), "A0 policy")
    trace = digest([(r["native_batch_sha256"], r["trace_sha256"]) for r in a.rows])
    require(trace == stage.SUPPLY[seed][21*a.n] == p["native_sha256"], "TRAIN supply order drift")
    e0 = s["e0_checkpoint"]
    require(e0["role_state_sha256"]["EMA"] == e0["role_state_sha256"]["MASTER"]
            == s["initial_model_state_sha256"] and e0["epoch"] == e0["step"] == 0
            and e0["criterion_state_sha256"] == digest(criterion(a, 0)), "E000 receipt")
    for e, q in enumerate(a.epochs, 1):
        require(q["epoch"] == e and q["step"] == 21*e, "Epoch clock")
        if e % 5 == 0:
            ck = q["checkpoint"]
            require(ck["epoch"] == e and ck["step"] == 21*e and len(q["val"]) == 4
                    and ck["criterion_state_sha256"] == digest(criterion(a, e)), "Checkpoint clock")
    for u, r in enumerate(a.rows, 1):
        e, i = divmod(u-1, 21)
        require(r["step"] == r["ema_updates"] == u and r["epoch"] == e+1 and r["batch_index"] == i
                and r["images"] == (28 if i == 20 else 32) and r["amp_scale"] == 2**((u-1)//2000)
                and r["amp_skips"] == 0 and r["adamw_calls"] == 1 and r["criterion"] == criterion(a, e)
                and (a.n == 50 or r["lr"] == point(u, 200)["lr"])
                and 0 < r["postclip"]["joint"] <= 10.001 and r["preclip"]["joint"] > 0
                and r["class_exposures"] == r["eligible_class_exposures"] == r["selected_class_exposures"]
                and r["active_rois"] == r["selected_rois"] == sum(r["class_exposures"])
                and all(math.isclose(r["native_loss_parts"][x+"_weight"], r["criterion"][x], abs_tol=1e-7)
                        for x in ("o2m", "o2o")), f"Invalid update {u}")
        loss_parts(r)
    counts = [sum(r["class_exposures"][i] for r in a.rows) for i in range(6)]
    require(d["active"] == sum(bool(r["active_rois"]) for r in a.rows) == a.rows[-1]["decoder_updates"]
            and counts == d["actual_class_exposures"] == d["frozen_class_exposures"]
            and d["normal_slots"] == sum(r["normal_images"] for r in a.rows)
            and d["train_seconds"] == sum(r["seconds"] for r in a.rows)
            and all(d[k] == max(r[k] for r in a.rows) for k in ("peak_allocated_bytes", "peak_reserved_bytes")),
            "Training budget closure")


def loss_parts(r):
    w = r["loss_weights"]
    raw = [r["supcon_loss"], r["pcss_loss"], r.get("local", {}).get("loss")]
    require(w["yolo"] == 1 and r["yolo_loss"] > 0 and all(x is None or math.isfinite(x) for x in raw),
            "Loss values")
    terms = {k: w.get(k, 0.) * (x or 0.) for k, x in zip(AUX, raw, strict=True)}
    require(math.isclose(r["loss"], r["yolo_loss"] + sum(terms.values()), rel_tol=2e-6, abs_tol=1e-6),
            "Joint loss identity")
    return terms


def verify_s(a, path, gate):
    value = stage.verify_gate(gate)
    s, cfg = a.start, a.cfg
    seed, arm = stage.SLOTS[a.task]
    expected = gate["starts"][str(seed)]
    stage_info = s["p7_stage_identity"]
    source = dict(expected["source"], new_tensors=expected["source"]["new_tensors"] if arm == "j1" else [])
    require(seed == a.seed and s["arm"] == arm and s["pcss_weight"] == 0 and a.policy["plan_sha"] is None
            and cfg["p7_stage"]["sha256"] == stage_info["gate"] == sha256(path)
            and stage_info["task"] == a.task and stage_info["horizon"] == a.n == 50
            and stage_info["calibration"] == value and stage_info["initial_scale"] == 1
            and stage_info["fresh_ema"] is True and stage_info["start"] == source
            and hashes(stage_info["native_moments"], stage_info["optimizer"])
            and s["initial_native_state_sha256"] == source["source_master"]
            and s["initial_projection_sha256"] == (expected["projection"] if arm == "j1" else None)
            and s["supcon_weight"] == (value if arm == "j1" else 0)
            and s["initial_decoder_sha256"] is None and a.done["active"] == 0
            and cfg["frozen_active_aux_steps"] == cfg["frozen_normal_slots"] == 0
            and cfg["frozen_class_exposures"] == ZERO
            and all("local" not in r for r in a.rows), "S initialization or branch identity")
    stage.verify_steps(a.task, a.rows, seed, value)
    return dict(native=source["source_master"], source=source["sha256"], moments=stage_info["native_moments"],
                native_adamw=s["native_adamw_signature_sha256"], rng=s["post_native_cpu_rng_sha256"],
                evaluator=s["evaluator_sha256"], replay=a.policy["native_sha256"], gate=stage_info["gate"],
                native_schedule=digest([[r[k] for k in ("criterion", "lr", "images", "amp_scale")] for r in a.rows]),
                factory=digest({k: v for k, v in cfg.items() if k != "p7_task"}))


def verify_pair(c0, treatment, gate_path, gate):
    require(CONTROL[treatment.task] == c0.task and verify_s(c0, gate_path, gate) == verify_s(treatment, gate_path, gate)
            and c0.rows[0]["yolo_loss"] == treatment.rows[0]["yolo_loss"]
            and c0.rows[0]["native_loss_parts"] == treatment.rows[0]["native_loss_parts"],
            "Different F50 shared clocks, initial native forward or moments")


def audit_s(a, parent, control):
    path = c.safe(PUBLIC/"a02/calibration01/S_GATE.json")
    gate = c.read(path)
    require(digest(gate) == S_GATE, "Different two-seed S calibration")
    shared = verify_s(a, path, gate)
    ref, e0 = SEEDS[a.seed]
    checkpoint = parent.epochs[e0-1]["checkpoint"]
    require(parent.task == ref and parent.track["best"]["MASTER"] == e0 and checkpoint["sha256"] == shared["source"]
            and checkpoint["role_state_sha256"]["MASTER"] == shared["native"], "Source MASTER mismatch")
    if control:
        verify_pair(control, a, path, gate)
    return dict(status="PASS_MATCHED_F50" if control else "PASS_CONTROL_ONLY", shared=shared,
                parent=ref, epoch=e0, optimizer_start=21*e0, ema_from_master=True, projection_from_scratch=bool(control),
                calibration_R=gate["R"], calibrated_lambda=gate["lambda"], actual_lambda=a.start["supcon_weight"],
                final_clocks=a.rows[-1]["stage_clocks"], formal_gradient_ratio_bound=False)

def bind_identity(data, u, level, raw):
    """Reconstruct Qualification.bind metadata from SHA-pinned, tensor-free A03 records."""
    subset = data.selection(u, level)
    proof = data.local[u-1]
    require(raw[:2] == [proof["native"], proof["trace"]] and hashes(*raw), "Native/trace mismatch")
    if level == "Q0":
        require(subset["keys"] == data.plan(u)["selected"], "Q0 subset changed")
        slots = list(range(len(proof["slots"])))
    else:
        slots = sorted({v["n"] for v in subset["local"]})
        require(all(proof["slots"][v["n"]] == v["a"] for v in subset["local"]), "Q2 N slot")
    require(len(slots) == len({data.rows[k]["source"] for k in subset["keys"]}), "N source multiplicity")
    subset.update(n_slots=slots, n_count=len(slots), source_replay=raw[2], trace=raw[1],
                  native=raw[0], matching=raw[3])
    subset["sha256"] = digest(subset)
    return subset


def verify_d01(row, expected, wt):
    active = bool(expected and expected["keys"])
    classes = expected["classes"] if expected else ZERO
    require(row["loss_weights"] == dict(yolo=1., pcss=wt, supcon=8.) and row["supcon_loss"] is not None
            and "local" not in row and row["class_exposures"] == classes and row["active_rois"] == sum(classes)
            and row["normal_images"] == (expected["n_count"] if expected else 0)
            and row["pair_identity"] == (expected["sha256"] if expected else None)
            and row["n_bn_unchanged"] is (True if active else None)
            and row["inactive_decoder_bitwise_unchanged"] is (None if active else True)
            and row["pcss_loss"] is not None and row["pcss_loss"] >= 0, "PCSS routing or pair identity")
    if not active:
        require(row["preclip"]["decoder"] == row["postclip"]["decoder"] == row["pcss_loss"] == 0,
                "Nonzero inactive decoder")
    if not wt:
        require(all(row[k] is None for k in receipts.FIELDS[2:]), "Dormant N stream")


def verify_d03(row, subset, wt):
    q = row["local"]
    cells = [(v["n"], v["cls"], j) for v in subset["local"] for j in v["pixels"]]
    sizes = [v["changed"] for v in subset["local"]]
    require(q["sha256"] == subset["sha256"] and q["classes"] == subset["classes"]
            and q["n"] == subset["n_count"] and q["rois"] == len(sizes) == sum(q["classes"])
            and q["cells"] == len(cells) == sum(sizes) == len(set(cells))
            and q["single"] == sizes.count(1) and all(v > 0 for v in sizes)
            and q["weight"] == wt and q["n_bn_unchanged"] is (True if sizes else None),
            "Duplicate, zero or incorrect Q2 denominator")
    if sizes:
        require(math.isfinite(q["loss"]) and q["loss"] >= 0 and math.isfinite(q["mean_logit"]), "Q2 scalar")
    else:
        require(q["loss"] is q["mean_logit"] is None, "Unsupervised Q2 step has a local objective")
    require(row["loss_weights"] == dict(yolo=1., pcss=0., supcon=0., local=wt)
            and row["supcon_loss"] is row["pcss_loss"] is row["n_bn_unchanged"] is None
            and row["class_exposures"] == ZERO and row["normal_images"] == row["decoder_updates"] == 0
            and all(row[k] is None for k in receipts.FIELDS[2:]), "D03 beyond J0 plus local")


def audit_d(a, controls, private):
    first = a.task == "D01"
    ledger = c.safe(PUBLIC/"a03/PAIRED.json")
    require(sha256(ledger) == window_review.LEDGER, "Changed A03 ledger")
    plan = c.read(ledger)
    proof = c.safe(private/"a03/support01/SUPPORT.json")
    data = Historical(c.safe(private.parent/"pcss-phase6-final-20261214"),
                      c.safe(private/"a03/QUALIFICATION.json"), proof)
    gate_path = c.safe(PUBLIC/"a02/history01/D01_REVIEW.json" if first else private/"d03/cal01/GATE.json")
    doc = c.read(gate_path)
    expected = dict(task=a.task, gate=sha256(gate_path), qualification=PIN, plan=REPLAY[42][1])
    if first:
        require(digest(doc) == D_GATE and c.read(PUBLIC/"a02/history01/D01_GATE.json") == doc["history"],
                "Independent D01 review missing or different")
        window = window_review.validate(doc)
        expected.update(arm="pcss", window=window, coefficient=24., level="Q0")
        ref = controls["T05"]
        forecast = next(r for r in plan["windows"] if r["window"] == window)
    else:
        coefficient = receipts.d03(doc)
        require(a.cfg["p7_stage"]["support_sha"] == calibrate.SUPPORT_SHA, "Different Q2 ledger")
        expected.update(arm="j0", window=None, coefficient=coefficient, level="Q2",
                        start=receipts.START, support=calibrate.SUPPORT_SHA)
        ref = controls["T02"]
        forecast = plan["d03_unit_scale"]
    s, cfg, d = a.start, a.cfg, a.done
    require(a.policy["plan_sha"] == (REPLAY[42][1] if first else None)
            and cfg["p7_stage"]["sha256"] == expected["gate"] and s["arm"] == expected["arm"]
            and s["initial_native_state_sha256"] == receipts.START
            and a.rows[0]["native_loss_parts"] == ref.rows[0]["native_loss_parts"]
            and a.rows[0]["yolo_loss"] == ref.rows[0]["yolo_loss"]
            and all(s[key] == ref.start[key] for key in ("initial_model_state_sha256", "initial_decoder_sha256",
                    "initial_projection_sha256", "adamw_signature_sha256", "supcon_weight", "pcss_weight"))
            and all(s[key] == b.start[key] for b in controls.values() for key in ("native_adamw_signature_sha256",
                    "initial_native_state_sha256", "post_native_cpu_rng_sha256", "evaluator_sha256"))
            and s["supcon_weight"] == (8 if first else 0) and s["pcss_weight"] == (24 if first else 0),
            "Paired init, moments or branch drift")
    actual = install.validate(a.rows, expected, data)
    require(cfg["p7_supervision"] == s["p7_paired"] == dict(**expected, budget=actual)
            and d["effective_paired"] == actual and d["active"] == cfg["frozen_active_aux_steps"]
            and d["actual_class_exposures"] == cfg["frozen_class_exposures"]
            and d["normal_slots"] == cfg["frozen_normal_slots"]
            and all(forecast[k] == x for k, x in actual.items() if k != "coefficient_times_roi")
            and math.isclose(actual["coefficient_times_roi"], forecast["coefficient_times_roi"] *
                             (1 if first else coefficient), rel_tol=1e-12), "A03 budget drift")
    entries, unique, flags, schedule = [], set(), 0, []
    slots = cumulative = roi_count = n_count = 0
    cumulative_weight = 0.
    for u, r in enumerate(a.rows, 1):
        e = r["epoch"]
        if first:
            wt = install.coefficient(window, e)
            raw = [r[k] for k in receipts.FIELDS]
            selection = bind_identity(data, u, "Q0", raw) if wt else None
            verify_d01(r, selection, wt)
            candidates = len(data.plan(u)["selected"]) if e <= window[1] else 0
        else:
            wt = coefficient*min(1., u/105)
            selection = bind_identity(data, u, "Q2", r["local"]["raw"])
            verify_d03(r, selection, wt)
            candidates = len(data.local[u-1]["instances"])
            if u in calibrate.PROBES:
                require(all(v["local"]["sha256"] == selection["sha256"] for v in doc["probes"] if v["step"] == u),
                        "Calibration support changed")
        keys = selection["keys"] if selection else []
        unique.update(keys)
        flagged = sum(bool(data.rows[k]["risk"]) for k in keys)
        flags += flagged
        count = selection["n_count"] if selection else 0
        cells = [v["changed"] for v in selection["local"]] if selection else []
        slots += len(data.local[u-1]["slots"]) if wt else 0
        cumulative += int(bool(keys))
        n_count += count
        roi_count += len(keys)
        cumulative_weight += wt*len(keys)
        branch_loss = r["pcss_loss"] if first else r["local"]["loss"]
        bn = r["n_bn_unchanged"] if first else r["local"]["n_bn_unchanged"]
        entries.append(dict(task=a.task, step=u, epoch=e, weight=wt, candidates=candidates,
                            active=int(bool(keys)), roi=len(keys), n=count, flagged=flagged, cells=sum(cells),
                            single=cells.count(1), min_cells=min(cells, default=None), max_cells=max(cells, default=None),
                            weight_x_roi=wt*len(keys), active_cumulative=cumulative,
                            roi_cumulative=roi_count, n_cumulative=n_count, weight_x_roi_cumulative=cumulative_weight,
                            nonzero_weighted_loss=int(bool(wt*float(branch_loss or 0.))), n_bn_unchanged=bn,
                            decoder_preclip_nonzero=int(r["preclip"]["decoder"] > 0) if first else None,
                            inactive_verified=r["inactive_decoder_bitwise_unchanged"] if first else None,
                            zero_cell_polygons=None if first else candidates-len(keys),
                            **{"class_"+str(k): selection["classes"][i] if selection else 0
                               for i,k in enumerate(CLASS_IDS)}))
        schedule.append(wt)
    groups = len({data.rows[k]["group"] for k in unique})
    total = sum(v["candidates"] for v in entries)
    require(sum(v["roi"] for v in entries) == actual["rois"] and sum(v["n"] for v in entries) == actual["n"]
            and cumulative == actual["active"] and cumulative_weight == actual["coefficient_times_roi"],
            "Exposure clock")
    details = dict(**expected, actual=actual, cpu_n_supply_slots=slots, candidate_rois=total, flagged=flags,
                   polygons=len(unique), groups=groups, scheduled_positive_steps=sum(w > 0 for w in schedule),
                   positive_weight_empty_steps=sum(w > 0 and not v["active"] for w,v in zip(schedule, entries, strict=True)),
                   weight_sum_scheduled=math.fsum(schedule), weight_sum_nonempty=math.fsum(v["weight"] for v in entries
                                                                                       if v["active"]))
    if first:
        require(flags == forecast["flagged_exposures"] and len(unique) == forecast["polygons"]
                and groups == forecast["groups"] and slots == actual["n"]
                and total == sum(r["active_rois"] for r in ref.rows[:window[1]*21]),
                "Q0 population or automatic risk flags changed")
        prefix = [(r["loss"], r["yolo_loss"], r["supcon_loss"], r["pcss_loss"])
                  for r in a.rows[:60*21]]
        equal = [x == (r["loss"], r["yolo_loss"], r["supcon_loss"], r["pcss_loss"])
                 for x,r in zip(prefix, ref.rows[:60*21], strict=True)]
        details.update(original_status=doc["history"]["status"], review=doc["status"], risk=doc["cautions"],
                       T05_first60_exact_loss_steps=sum(equal),
                       T05_first60_first_loss_difference=equal.index(False)+1 if not all(equal) else None,
                       T05_first60_exact_role_states=sum(a.epochs[e-1]["checkpoint"]["role_state_sha256"] ==
                          ref.epochs[e-1]["checkpoint"]["role_state_sha256"] for e in range(5, 61, 5)),
                       zero_endpoint_candidates=total-actual["rois"], dormant_steps=schedule.count(0.),
                       inactive_fingerprints=sum(r["inactive_decoder_bitwise_unchanged"] is True for r in a.rows),
                       decoder_nonzero_gradient_steps=sum(r["preclip"]["decoder"] > 0 for r in a.rows),
                       nonzero_weighted_loss_steps=sum(r["pcss_loss"]*w > 0 for r,w in zip(a.rows, schedule, strict=True)),
                       full_T05=dict(active=ref.done["active"], n=ref.done["normal_slots"],
                                     roi=sum(ref.done["actual_class_exposures"]), classes=ref.done["actual_class_exposures"],
                                     weight_x_roi=sum(r["active_rois"]*r["loss_weights"]["pcss"] for r in ref.rows)))
    else:
        support = c.read(proof)["summary"]["overall"]
        changed = support["observations"]["changed"]
        require(flags == 0 and total == support["candidates"] and len(unique) == changed["polygons"]
                and groups == changed["groups"] and total-actual["rois"] == changed["zero"], "Q2 support totals")
        details.update(denominator="MEAN_OF_NONEMPTY_POLYGON_MEANS_PER_UPDATE", support_counts=support,
                       unit_R=doc["scale"]["unitR"], local_empty_steps=len(entries)-cumulative,
                       nonzero_weighted_loss_steps=sum((r["local"]["loss"] or 0.)*r["local"]["weight"] > 0 for r in a.rows),
                       logits_recomputed=False, background_control_verified=False)
    return details, entries

def slices(n):
    bands = [("all", 1, n), ("first5", 1, 5), ("last10", n-9, n)]
    if n == 50:
        return bands + [("post_ramp_to_last10", 6, 40)]
    return bands + [("window_constant", 1, 60), ("window_decay_positive", 61, 79),
                    ("window_zero", 80, 80), ("window_after", 81, 200)]


def describe(arm, label, lo, hi):
    rows = arm.rows[(lo-1)*21:hi*21]
    terms = [loss_parts(r) for r in rows]
    native = math.fsum(r["yolo_loss"] for r in rows)
    row = dict(task=arm.task, seed=arm.seed, period=label, first=lo, last=hi, steps=len(rows),
               images=sum(r["images"] for r in rows), native_loss_sum=native,
               joint_loss_sum=math.fsum(r["loss"] for r in rows),
               clip10_steps=sum(r["preclip"]["joint"] > 10 for r in rows),
               joint_preclip_median=median(r["preclip"]["joint"] for r in rows),
               joint_postclip_median=median(r["postclip"]["joint"] for r in rows),
               decoder_updates=sum(r["active_rois"] > 0 for r in rows),
               normal_slots=sum(r["normal_images"] + r.get("local", {}).get("n", 0) for r in rows),
               roi=sum(r["active_rois"] + r.get("local", {}).get("rois", 0) for r in rows),
               weight_times_roi=math.fsum(r["active_rois"]*r["loss_weights"]["pcss"]
                   + r.get("local", {}).get("rois", 0)*r["loss_weights"].get("local", 0.) for r in rows),
               local_cells=sum(r.get("local", {}).get("cells", 0) for r in rows),
               local_single=sum(r.get("local", {}).get("single", 0) for r in rows),
               unchanged_fingerprints=sum(r["inactive_decoder_bitwise_unchanged"] is True for r in rows),
               vjp_records=sum(r["gradient_diagnostic"] is not None for r in rows))
    for k in AUX:
        w = [r["loss_weights"].get(k, 0.) for r in rows]
        total = math.fsum(t[k] for t in terms)
        row[k+"_weight_sum"] = math.fsum(w)
        row[k+"_nonzero_weight_steps"] = sum(v != 0 for v in w)
        row[k+"_nonzero_loss_steps"] = sum(t[k] != 0 for t in terms)
        row[k+"_contribution"] = total
        row[k+"_over_native_loss"] = total/native if any(w) else None
        row[k+"_median_step_over_native_loss"] = (median(t[k]/r["yolo_loss"]
            for t,r in zip(terms, rows, strict=True)) if any(w) else None)
        for domain in ("backbone", "p3"):
            ratios = [r["gradient_diagnostic"]["domains"].get(domain, {}).get("weighted_over_yolo", {}).get(k)
                      for r in rows if r["gradient_diagnostic"] is not None]
            valid = [x for x in ratios if x is not None]
            row[k+"_"+domain+"_vjp_n"] = len(valid)
            row[k+"_"+domain+"_vjp_median"] = median(valid) if valid else None
    return row


def resource(a):
    d = a.done
    return dict(task=a.task, seed=a.seed, steps=len(a.rows), epochs=a.n,
                images=sum(r["images"] for r in a.rows), val_jobs=d["val_passes"],
                train_seconds=d["train_seconds"], recorded_seconds=d["seconds"],
                recorded_hours=d["seconds"]/3600, session_seconds=d["seconds_this_session"],
                allocated_peak_bytes=d["peak_allocated_bytes"], reserved_peak_bytes=d["peak_reserved_bytes"],
                predictions_bytes=d["prediction_bytes"], amp_skips=d["amp_skips"])


def endpoint(a, b, role, label, points, refs):
    values, reference = a.track["values"], b.track["values"]
    row = dict(task=a.task, reference=b.task, seed=a.seed, role=role, span=label,
               first=points[0], last=points[-1], ref_first=refs[0], ref_last=refs[-1], evaluations=len(points))
    for metric in METRICS:
        x = fmean(values[role, e][metric] for e in points)
        # Both S roles start at the exact MASTER state. No EMA parent is imported.
        ref_role = "MASTER" if label.endswith("_vs_initial_MASTER") else role
        y = fmean(reference[ref_role, e][metric] for e in refs)
        counts = metric in ("mask_tp", "mask_fp", "mask_fn")
        row[metric+("_delta" if counts else "_delta_pp")] = (x-y)*(1 if counts else 100)
    row.update(ref_role=ref_role, mask_ap50_95=fmean(values[role, e]["mask_ap50_95"] for e in points),
               ref_mask_ap50_95=fmean(reference[ref_role, e]["mask_ap50_95"] for e in refs))
    return row


def contrasts(a, b):
    for role in c.ROLES:
        if a.n != b.n:
            require((b.task, b.track["best"]["MASTER"]) == SEEDS[a.seed], "Wrong F50 parent")
            start = b.track["best"]["MASTER"]
            for label, epochs in (("best", [a.track["best"][role]]), ("last", [a.n]),
                                  ("tail6", list(range(a.n-25, a.n+1, 5)))):
                yield endpoint(a, b, role, label+"_vs_initial_MASTER", epochs, [start])
            continue
        yield endpoint(a, b, role, "joint_best", [a.track["best"][role]], [b.track["best"][role]])
        yield endpoint(a, b, role, "last", [a.n], [b.n])
        tail = list(range(a.n-25, a.n+1, 5))
        yield endpoint(a, b, role, "tail6", tail, tail)
        for epoch in range(5, a.n+1, 5):
            yield endpoint(a, b, role, "same_epoch", [epoch], [epoch])


def execute(task, private, target):
    require(task in TASKS and sha256(c.safe(val.PLAN)) == val.PINS["budget"], "Changed Phase 7 assignment")
    require(private.parts[-2:] == ("exp18", "pcss-phase7-20261215"), "Use the private Phase 7 archive")
    out = target.absolute()
    require(out.resolve() == out and not out.exists() and out.parent == PUBLIC/task.lower()
            and re.fullmatch(r"aux[0-9]{2,}", out.name), "Use a fresh results/pcss_phase7/<task>/auxNN")
    names = [task]
    if task in stage.SLOTS:
        if task in CONTROL:
            names.append(CONTROL[task])
        names.append(SEEDS[stage.SLOTS[task][0]][0])
    else:
        names.extend(val.design(task, None))
    arms = {name: collect(private, name) for name in names}
    for arm in arms.values():
        verify_base(arm)
    a = arms[task]
    control = arms.get(CONTROL.get(task))
    exposure = []
    if task in stage.SLOTS:
        detail = audit_s(a, arms[names[-1]], control)
    else:
        detail, exposure = audit_d(a, arms, private)
    contrasts_rows = [v for name in names[1:] for v in contrasts(a, arms[name])]
    if control:
        contrasts_rows.extend(contrasts(control, arms[names[-1]]))
    tables = dict(resources=[resource(b) for b in arms.values()],
                  periods=[describe(b, *s) for b in arms.values() for s in slices(b.n)],
                  val_delta=contrasts_rows)
    if exposure:
        tables["exposure"] = exposure
    receipt = dict(schema="P7_ARM_AUDIT_V1", status="PASS_AUX_LEDGER", task=task, seed=a.seed,
                   protocol=val.PINS["budget"], implementation=sha256(Path(__file__)),
                   class_order=[c.LABELS[i] for i in CLASS_IDS],
                   sources={t: dict(**b.proof, policy=b.done["policy_sha256"], start=b.done["start_sha256"],
                                   steps=b.done["steps_sha256"], epochs=b.done["epochs_sha256"])
                            for t,b in arms.items()}, supervision=detail, training_started=False,
                   caveats=["VAL_JOINT_BEST_SELECTION", "CORRELATED_EPOCHS", "LOSS_RATIO_IS_NOT_GRADIENT_RATIO",
                            "NO_RECOMPUTED_LOGITS_OR_OPTIMIZER_STATE", "NOT_A_CAUSAL_OR_PROMOTION_GATE"])
    digest([receipt, tables])
    c.outdir(out)
    receipt["tables"] = {}
    for table, rows in tables.items():
        path = out/(table+".csv")
        c.csv_out(path, rows)
        require(len(val.run.csv_rows(path)) == len(rows), "Output readback failed")
        receipt["tables"][table] = dict(rows=len(rows), sha256=sha256(path))
    c.save_json(out/"AUDIT.json", receipt)
    require(c.read(out/"AUDIT.json") == receipt, "Receipt readback failed")
    print(receipt["status"], task, sha256(out/"AUDIT.json"))


def self_check():
    """Small in-memory fixtures. No archives, no results, no experiment authorization."""
    stage.synthetic()
    require(install.coefficient([1,80], 60) == 24 and install.coefficient([1,80], 80) == 0
            and sum(install.coefficient([1,80], e) > 0 for e in range(1,201)) == 79, "D01 endpoints")
    classes = [2,0,0,0,0,0]
    selection = dict(sha256="fixture", classes=classes, keys=[0, 1], n_count=1,
                     local=[dict(n=1, cls=0, pixels=[0], changed=1), dict(n=1, cls=0, pixels=[5, 9], changed=2)])
    empty = dict.fromkeys(receipts.FIELDS[2:])
    row = dict(**empty, n_bn_unchanged=None, class_exposures=ZERO, normal_images=0, decoder_updates=0,
               loss_weights=dict(pcss=0., yolo=1., local=2., supcon=0.), supcon_loss=None, pcss_loss=None,
               yolo_loss=10., loss=11., local=dict(sha256="fixture", classes=classes, n=1, cells=3,
                 rois=2, single=1, n_bn_unchanged=True, weight=2., loss=.5, mean_logit=0.))
    verify_d03(row, selection, 2.)
    require(loss_parts(row)["local"] == 1., "Weighted scalar")
    dormant = dict(**empty, n_bn_unchanged=None, class_exposures=ZERO, normal_images=0, active_rois=0,
                   inactive_decoder_bitwise_unchanged=True, pair_identity=None, supcon_loss=1., pcss_loss=0.,
                   preclip=dict(decoder=0), postclip=dict(decoder=0), loss_weights=dict(yolo=1., pcss=0., supcon=8.))
    verify_d01(dormant, None, 0.)
    malformed = [lambda: loss_parts(dict(row, loss=10.)),
                 lambda: verify_d03(dict(row, local=dict(row["local"], single=0)), selection, 2.),
                 lambda: verify_d03(row, dict(selection, local=[selection["local"][0],
                                    dict(selection["local"][1], pixels=[0, 9])]), 2.),
                 lambda: verify_d01(dict(dormant, normal_images=1), None, 0.),
                 lambda: verify_d01(dict(dormant, inactive_decoder_bitwise_unchanged=None), None, 0.)]
    for check in malformed:
        try:
            check()
        except ValueError:
            continue
        raise AssertionError("Invalid synthetic receipt accepted")
    print("PASS_AUX_SYNTHETIC", len(malformed), "negative checks, no archives or formal runs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()
    if args.self_check:
        require(args.task is None and args.out is None, "Self-check has no task or output")
        self_check()
        return
    require(args.task and args.out, "Need task and new output directory")
    archive = Path(os.environ.get("P7_ARCH", "E:/autodlwenjian/exp18/pcss-phase7-20261215"))
    execute(args.task, c.safe(archive), args.out)


if __name__ == "__main__":
    main()
