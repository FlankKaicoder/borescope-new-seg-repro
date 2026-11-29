"""Verify completed PCSS Pilot receipts and compare already-recorded outcomes."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from statistics import mean

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.schedule import point


ARMS = ("pilot_a", "pilot_an")
ARM_NAMES = dict(zip(ARMS, ("Pilot-A", "Pilot-AN"), strict=True))
ROLES = ("MASTER", "EMA")
MODES = ("STANDARD", "FIXED")
JOBS = tuple(f"{role}_{mode}" for role in ROLES for mode in MODES)
EPOCHS = 50
BATCHES = 21
UPDATES = EPOCHS * BATCHES
VAL_EPOCHS = tuple(range(5, EPOCHS + 1, 5))
VAL_PASSES = len(VAL_EPOCHS) * len(JOBS)
COEFFICIENT = 24.0
CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
AUX_CLASSES = tuple(name for name in CLASSES if name != "Tip curl")
AP = ("box_map50", "box_map", "mask_map50", "mask_map")
PR = ("box_precision", "box_recall", "mask_precision", "mask_recall")
AP_CLASS = ("box_ap50", "box_ap50_95", "mask_ap50", "mask_ap50_95")
COUNTS = ("box_tp", "box_fp", "box_fn", "mask_tp", "mask_fp", "mask_fn")
LOSS_KEYS = ("loss", "yolo_loss", "supcon_loss", "pcss_loss", "pcss_ce", "pcss_dice")
STEP_IDENTITIES = ("native_batch_sha256", "matching_sha256", "roi_target_sha256", "n_replay_sha256", "trace_sha256")
INITIAL_IDENTITIES = ("initial_decoder_sha256", "initial_native_sha256", "initial_projection_sha256", "coco_sha256")
FROZEN_CLASS_COUNTS = [430, 758, 1400, 1170, 557, 1328]


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def nonnegative(value):
    return numeric(value) and value >= 0


def count(value):
    return type(value) is int and value >= 0


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.utcoffset() is not None, "Pilot chronology requires a timezone-aware timestamp")
    return parsed


def read_json(path):
    return json.loads(path.read_bytes())


def read_jsonl(path, expected_sha):
    raw = path.read_bytes()
    require(is_sha(expected_sha) and hashlib.sha256(raw).hexdigest() == expected_sha, f"Ledger bytes differ: {path.name}")
    return [json.loads(line) for line in raw.splitlines()]


def receipt_path(arm_root, receipt):
    reference = receipt["file"]
    relative = PurePosixPath(reference)
    require(not relative.is_absolute() and ".." not in relative.parts and "\\" not in reference and ":" not in reference,
            f"Artifact receipt escaped arm root: {reference}")
    full = arm_root.joinpath(*relative.parts)
    require(full.resolve(strict=True).is_relative_to(arm_root) and full.is_file(), f"Missing or escaped artifact: {reference}")
    require(count(receipt["bytes"]) and receipt["bytes"] > 0 and full.stat().st_size == receipt["bytes"]
            and is_sha(receipt["sha256"]) and sha256(full) == receipt["sha256"], f"Artifact bytes changed: {reference}")
    return full


def endpoint_receipts(node):
    if isinstance(node, dict):
        if {"file", "bytes", "sha256"} <= set(node):
            yield node
        else:
            for value in node.values():
                yield from endpoint_receipts(value)
    elif isinstance(node, list):
        for value in node:
            yield from endpoint_receipts(value)


def validate_start_done(start, done, arm):
    require(start["arm"] == done["arm"] == arm and done["status"] == "TRAIN_COMPLETE", "Arm status or identity differs")
    require(start["from_fresh_coco"] is True and all(is_sha(start[key]) for key in (*INITIAL_IDENTITIES, "config_sha256")),
            "Unauditable fresh initialization or configuration")
    require(isinstance(start["code_commit"], str) and re.fullmatch(r"[0-9a-f]{40}", start["code_commit"]),
            "Pilot source commit missing")
    require(done["started_at"] == start["started_at"] and timestamp(start["started_at"]) <= timestamp(done["finished_at"]),
            "START and DONE chronology differs")
    require(start["prior_acceptance_sha256"] is None if arm == "pilot_a" else is_sha(start["prior_acceptance_sha256"]),
            "A prior acceptance must bind only the subsequent Pilot-AN launch")
    for key, value in (("effective_updates", UPDATES), ("val_passes", VAL_PASSES), ("TEST", 0), ("amp_skips", 0)):
        require(type(done[key]) is int and done[key] == value, f"Unexpected final {key}: {done[key]}")


def validate_config(root, start):
    path = root / "CONFIG.json"
    configuration = read_json(path)
    profile = configuration["profile"]
    bindings = start["bindings"]
    require(start["config_sha256"] == bindings["config_sha256"] == digest(profile)
            and start["code_commit"] == bindings["code_commit"] == configuration["code_commit"]
            and bindings["execution_id"] == configuration["execution_id"]
            and bindings["source_sha256"] == configuration["source_sha256"]
            and bindings["approval_sha256"] == sha256(path) and bindings["arm_id"] == start["arm"],
            "Pilot arm does not bind its run configuration")
    require(profile["arms_serial"] == list(ARMS) and profile["seed"] == 42 and profile["epochs_per_arm"] == EPOCHS
            and profile["schedule_epochs"] == 200 and profile["batches_per_epoch"] == BATCHES
            and profile["test_authorized"] is False and profile["formal_h200_authorized"] is False
            and profile["lambda"] == COEFFICIENT and profile["roi_size"] == [16, 16] and profile["roi_expansion"] == 1.3
            and profile["val_epochs"] == list(VAL_EPOCHS) and profile["val_jobs"] == list(JOBS), "Pilot frozen profile differs")


def validate_steps(rows, arm):
    require(len(rows) == UPDATES, "Incomplete TRAIN step ledger")
    decoder_updates = 0
    selected_totals = [0] * len(AUX_CLASSES)
    for index, row in enumerate(rows, start=1):
        expected = point(index)
        name = f"{arm} step {index}"
        require(row["step"] == index and row["epoch"] == expected["epoch"] and row["batch_index"] == expected["batch_index"]
                and row["images"] == expected["images"], f"TRAIN step or batch order differs: {name}")
        require(all(is_sha(row[key]) for key in STEP_IDENTITIES), f"Missing paired TRAIN identities: {name}")
        exposure = row["class_exposures"]
        active = row["active_rois"]
        require(count(active) and len(exposure) == len(AUX_CLASSES) and all(count(n) for n in exposure)
                and sum(exposure) == active, f"Class exposures do not sum to effective PCSS ROI count: {name}")
        selected = row["selected_class_exposures"]
        require(len(selected) == len(AUX_CLASSES) and all(count(n) for n in selected)
                and row["selected_rois"] == sum(selected) and all(a <= b for a, b in zip(exposure, selected, strict=True)),
                f"Active ROI exceeds the corresponding frozen selected class count: {name}")
        selected_totals = [a + b for a, b in zip(selected_totals, selected, strict=True)]
        normal = row["normal_images"]
        require(count(normal) and normal <= expected["images"] and (normal > 0) == (arm == "pilot_an" and active > 0),
                f"N forward count inconsistent with arm or pair availability: {name}")
        if normal > 0:
            require(row["n_bn_unchanged"] is True, f"N changed BN buffers: {name}")
        decoder_updates += active > 0
        require(row["ema_updates"] == index and row["amp_skips"] == 0 and row["decoder_updates"] == decoder_updates,
                f"AMP, EMA or PCSS Decoder step counters differ: {name}")
        require(all(nonnegative(row[key]) for key in (*LOSS_KEYS, "seconds")),
                f"Nonfinite or negative TRAIN diagnostic: {name}")
        before, after = row["preclip"], row["postclip"]
        require(before.keys() == after.keys() and "joint" in before
                and all(nonnegative(value) for value in (*before.values(), *after.values())),
                f"Invalid gradient norm receipt: {name}")
        require(math.isclose(row["pcss_loss"], row["pcss_ce"] + row["pcss_dice"], abs_tol=2e-6, rel_tol=2e-6),
                f"PCSS component losses differ: {name}")
        require(active > 0 or row["pcss_loss"] == 0., f"Empty PCSS step contributed auxiliary loss: {name}")
        joint = row["yolo_loss"] + 8. * row["supcon_loss"] + COEFFICIENT * row["pcss_loss"]
        require(math.isclose(row["loss"], joint, abs_tol=2e-5, rel_tol=2e-6), f"Joint TRAIN λ or objective differs: {name}")
        require(after["joint"] <= min(10., before["joint"]) + 2e-4, f"Global clipping limit differs: {name}")
        require(all(count(row[k]) for k in ("peak_allocated_bytes", "peak_reserved_bytes"))
                and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"], f"Invalid CUDA memory receipt: {name}")
        require(len(row["lr"]) == len(expected["lr"]) and all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                for a, b in zip(row["lr"], expected["lr"], strict=True)), f"H200-prefix learning rate differs: {name}")
    return selected_totals


def validate_val(document, checkpoint, epoch, job, arm_binding):
    binding, metrics = document["binding"], document["evaluation"]
    role, mode = job.split("_")
    require(all(binding.get(k) == v for k, v in arm_binding.items())
            and binding["split"].upper() == "VAL" and binding["epoch"] == epoch and binding["step"] == BATCHES * epoch
            and binding["role"] == role and binding["mode"] == mode and binding["checkpoint_sha256"] == checkpoint["sha256"],
            f"VAL binding differs: E{epoch}/{job}")
    require(all(is_sha(binding[key]) for key in ("evaluation_state_sha256", "evaluator_sha256", "val_files_sha256")),
            f"Incomplete VAL identity: E{epoch}/{job}")
    require(binding["evaluation_state_sha256"] == checkpoint["role_state_sha256"][role]
            and binding["evaluator_sha256"] == digest(document["evaluator"])
            and document["evaluation_sha256"] == digest(metrics), f"VAL saved state or evaluation digest differs: E{epoch}/{job}")
    config = metrics["configuration"]
    require(config["split"].lower() == "val" and config["conf"] == {"STANDARD": .001, "FIXED": .25}[mode]
            and config["iou"] == .70 and config["fixed_conf"] == .25 and config["matching_iou"] == .50
            and config["precision"] == "FP32" and config["quantize"] is None and config.get("half", False) is False,
            f"Frozen VAL evaluator configuration differs: E{epoch}/{job}")
    require(metrics["images"] == 154 and metrics["instances"] == 296, f"Frozen VAL population differs: E{epoch}/{job}")
    require(all(nonnegative(metrics[key]) and metrics[key] <= 1 for key in (*AP, *PR)), f"Invalid VAL metric: E{epoch}/{job}")
    per_class = metrics["per_class"]
    require(tuple(row["class"] for row in per_class) == CLASSES and sum(row["support"] for row in per_class) == 296,
            f"Validation per-class identities or supports differ: E{epoch}/{job}")
    require(all(count(row["support"]) and all(nonnegative(row[key]) and row[key] <= 1 for key in AP_CLASS) for row in per_class),
            f"Missing per-class AP50 or AP50–95: E{epoch}/{job}")
    fixed = metrics["fixed_counts"]["overall"]
    require(all(count(fixed[key]) for key in (*COUNTS, "gt", "detections")) and fixed["gt"] == 296,
            f"Invalid VAL fixed counts: E{epoch}/{job}")
    for domain in ("box", "mask"):
        true, false, missed = [fixed[f"{domain}_{measure}"] for measure in ("tp", "fp", "fn")]
        require(true + false == fixed["detections"] and true + missed == fixed["gt"], f"Fixed confusion counts inconsistent: E{epoch}/{job}")
    return metrics


def val_jobs(value):
    return value.get("jobs", value) if value else {}


def validate_checkpoint(checkpoint, arm_root, *, epoch, verify_binary):
    require(is_sha(checkpoint["sha256"]) and set(checkpoint["role_state_sha256"]) == set(ROLES)
            and all(is_sha(value) for value in checkpoint["role_state_sha256"].values()) and checkpoint["epoch"] == epoch
            and checkpoint["step"] == epoch * BATCHES, "Checkpoint role identity or logical step missing")
    if verify_binary:
        path = receipt_path(arm_root, checkpoint)
        require(read_json(path.with_suffix(".receipt.json")) == checkpoint, f"Standalone checkpoint receipt differs: E{epoch}")


def verify_epochs(rows, arm_root, arm_binding, *, verify_binary):
    require(len(rows) == EPOCHS, "Incomplete epoch ledger")
    result = {}
    val_bindings = set()
    validation_files = set()
    for epoch, row in enumerate(rows, start=1):
        require(row["epoch"] == epoch and row["step"] == epoch * BATCHES, f"Epoch order differs: E{epoch}")
        checkpoint = row["checkpoint"]
        validate_checkpoint(checkpoint, arm_root, epoch=epoch, verify_binary=verify_binary)
        refs = val_jobs(row.get("val"))
        require(set(refs) == (set(JOBS) if epoch in VAL_EPOCHS else set()), f"Unscheduled or incomplete VAL jobs: E{epoch}")
        if not refs:
            continue
        boundary = {"epoch": epoch, "checkpoint_sha256": checkpoint["sha256"], "split": "VAL", "jobs": refs}
        require(read_json(arm_root / "val" / f"epoch_{epoch:03}.json") == boundary, f"VAL commit marker differs: E{epoch}")
        result[epoch] = {}
        evaluation_states = {}
        for job, reference in refs.items():
            path = receipt_path(arm_root, reference)
            require(path not in validation_files, f"Validation file reused: {path.name}")
            validation_files.add(path)
            document = read_json(path)
            metrics = validate_val(document, checkpoint, epoch, job, arm_binding)
            binding = document["binding"]
            val_bindings.add((binding["val_files_sha256"], binding["evaluator_sha256"]))
            role = binding["role"]
            digest = binding["evaluation_state_sha256"]
            require(evaluation_states.setdefault(role, digest) == digest, f"MASTER/EMA state changed between modes: E{epoch} {role}")
            result[epoch][job] = {"reference": reference, "metrics": metrics}
    require(len(val_bindings) == 1 and len(validation_files) == VAL_PASSES, "Frozen VAL identity or pass count changed within arm")
    val_files, evaluator = val_bindings.pop()
    return result, {"val_files_sha256": val_files, "evaluator_sha256": evaluator}


def best_epoch(evaluations, role):
    job = f"{role}_STANDARD"
    def score(epoch):
        metrics = evaluations[epoch][job]["metrics"]
        return metrics["box_map"] + metrics["mask_map"], epoch
    epoch = max(evaluations, key=score)
    return epoch, score(epoch)[0]


def validate_endpoint(endpoint, evaluations, epochs):
    last = epochs[-1]
    require(endpoint["checkpoint"] == last["checkpoint"] and val_jobs(endpoint["val"]) == val_jobs(last["val"]),
            "E50 endpoint is not bound to the final checkpoint and epoch evaluation")
    require(set(endpoint["best"]) == set(ROLES), "Missing Best role selections")
    for role, selected in endpoint["best"].items():
        epoch, fitness = best_epoch(evaluations, role)
        require(selected["epoch"] == epoch and math.isclose(selected["fitness"], fitness, abs_tol=1e-12, rel_tol=1e-12)
                and selected["checkpoint"] == epochs[epoch - 1]["checkpoint"]
                and selected["val_receipt"] == evaluations[epoch][f"{role}_STANDARD"]["reference"],
                f"Best checkpoint does not match the frozen selection rule: {role}")


def load_arm(root, arm, *, verify_binary):
    require(arm in ARMS, "Unknown Pilot arm")
    directory = (root / arm).resolve(strict=True)
    require(directory.parent == root, "Pilot arm escaped its run root")
    start, done = read_json(directory / "START.json"), read_json(directory / "DONE.json")
    validate_start_done(start, done, arm)
    validate_config(root, start)
    validate_checkpoint(start["e0_checkpoint"], directory, epoch=0, verify_binary=verify_binary)
    steps = read_jsonl(directory / "steps.jsonl", done["steps_sha256"])
    selected_totals = validate_steps(steps, arm)
    require(selected_totals == done["frozen_class_exposures"] == FROZEN_CLASS_COUNTS, "Frozen Pilot class exposures do not reconcile")
    epochs = read_jsonl(directory / "epochs.jsonl", done["epochs_sha256"])
    evaluations, val_identity = verify_epochs(epochs, directory, start["bindings"], verify_binary=verify_binary)
    validate_endpoint(done["endpoint"], evaluations, epochs)
    artifacts = list(endpoint_receipts(done["endpoint"]))
    require(artifacts, "Completion is missing endpoint artifact references")
    if verify_binary:
        verified = {row["file"] for row in [start["e0_checkpoint"], *(epoch["checkpoint"] for epoch in epochs)]}
        for reference in {row["file"]: row for row in artifacts}.values():
            if reference["file"] not in verified and not reference["file"].startswith("val/"):
                receipt_path(directory, reference)
    return {"directory": directory, "start": start, "done": done, "steps": steps, "epochs": epochs,
            "evaluations": evaluations, "val_identity": val_identity}


def acceptance_fields(data):
    start, done, directory = data["start"], data["done"], data["directory"]
    return {"schema": "PCSS_V04_PILOT_ACCEPTANCE_V1", "status": "PASS", "arm": start["arm"],
            "started_at": start["started_at"], "finished_at": done["finished_at"],
            "effective_updates": UPDATES, "VAL": VAL_PASSES, "TEST": 0, "amp_skips": 0,
            "start_sha256": sha256(directory / "START.json"), "done_sha256": sha256(directory / "DONE.json"),
            "steps_sha256": done["steps_sha256"], "epochs_sha256": done["epochs_sha256"],
            "validated_checkpoint_count": 1 + len(data["epochs"]), "val_identity": data["val_identity"],
            "decoder_updates": data["steps"][-1]["decoder_updates"], "initial_decoder_sha256": start["initial_decoder_sha256"],
            "frozen_class_exposures": done["frozen_class_exposures"]}


def accepted(data):
    path = data["directory"] / "ACCEPTED.json"
    record = read_json(path)
    require(all(record.get(k) == v for k, v in acceptance_fields(data).items())
            and timestamp(record["accepted_at"]) >= timestamp(data["done"]["finished_at"]), "Arm acceptance receipt no longer matches")
    return record


def require_prior_acceptance(root, start):
    prior = root / "pilot_a" / "ACCEPTED.json"
    acceptance = read_json(prior)
    require(acceptance["status"] == "PASS" and acceptance["arm"] == "pilot_a"
            and acceptance["done_sha256"] == sha256(prior.with_name("DONE.json"))
            and timestamp(acceptance["finished_at"]) <= timestamp(acceptance["accepted_at"]) <= timestamp(start["started_at"]),
            "Pilot-AN started before Pilot-A evidence passed acceptance")
    require(start["prior_acceptance_sha256"] == sha256(prior), "Pilot-AN launch prior acceptance SHA differs")


def accept_arm(root, arm, *, write=True):
    """Verify all written artifacts and optionally seal an immutable PASS receipt."""
    root = Path(root).resolve(strict=True)
    data = load_arm(root, arm, verify_binary=True)
    if arm == "pilot_an":
        require_prior_acceptance(root, data["start"])
    path = data["directory"] / "ACCEPTED.json"
    if path.is_file():
        return accepted(data)
    fields = acceptance_fields(data)
    if write:
        fields["accepted_at"] = datetime.now(timezone.utc).isoformat()
        write_json_exclusive(path, fields)
    return fields


def verify_acceptance(root, arm):
    """Confirm the acceptance record, sealed ledgers, and existing evaluation summaries."""
    root = Path(root).resolve(strict=True)
    data = load_arm(root, arm, verify_binary=False)
    return accepted(data)


def compare_identity(a, an):
    for key in ("config_sha256", "code_commit", *INITIAL_IDENTITIES):
        require(a["start"][key] == an["start"][key], f"Pilot arms do not share the approved source/config/initial state: {key}")
    require(a["start"]["e0_checkpoint"]["role_state_sha256"] == an["start"]["e0_checkpoint"]["role_state_sha256"],
            "Initial MASTER or EMA state differs between arms")
    require(a["val_identity"] == an["val_identity"], "Pilot arms evaluated different VAL experiments")
    fields = (*STEP_IDENTITIES, "class_exposures", "selected_class_exposures", "active_rois", "lr")
    for a_step, an_step in zip(a["steps"], an["steps"], strict=True):
        for key in fields:
            require(a_step[key] == an_step[key], f"Paired TRAIN comparison failed at step {a_step['step']}: {key}")


def totals(rows):
    averages = {key: mean(row[key] for row in rows) for key in LOSS_KEYS}
    active = [row for row in rows if row["active_rois"] > 0]
    return {**averages, "steps": len(rows), "active_steps": len(active), "empty_steps": len(rows) - len(active),
            "active_rois": sum(row["active_rois"] for row in rows), "normal_images": sum(row["normal_images"] for row in rows),
            "pcss_loss_on_active_steps": mean(row["pcss_loss"] for row in active) if active else None,
            "class_exposures": [sum(row["class_exposures"][index] for row in rows) for index in range(len(AUX_CLASSES))],
            "clipped_steps": sum(row["preclip"]["joint"] > 10 for row in rows),
            "preclip_joint_mean": mean(row["preclip"]["joint"] for row in rows),
            "preclip_joint_max": max(row["preclip"]["joint"] for row in rows),
            "postclip_joint_mean": mean(row["postclip"]["joint"] for row in rows),
            "postclip_joint_max": max(row["postclip"]["joint"] for row in rows),
            "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
            "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
            "sum_step_seconds": sum(row["seconds"] for row in rows)}


def val_metrics(metrics):
    return {**{key: metrics[key] for key in (*AP, *PR)}, **{key: metrics["fixed_counts"]["overall"][key] for key in COUNTS}}


def delta_metrics(a, an):
    delta, relative = {}, {}
    for key in (*AP, *PR, *COUNTS):
        diff = an[key] - a[key]
        delta[key] = diff if key in COUNTS else 100. * diff
        relative[key] = 100. * diff / a[key] if a[key] else None
    return {"pilot_a": a, "pilot_an": an, "delta_pp_or_count": delta, "relative_pct": relative}


def summarize_arm(arm_data):
    evaluations = arm_data["evaluations"]
    endpoint = arm_data["done"]["endpoint"]
    elapsed = timestamp(arm_data["done"]["finished_at"]) - timestamp(arm_data["start"]["started_at"])
    return {"training": {**totals(arm_data["steps"]), "wall_seconds": elapsed.total_seconds(),
                         "first_5_epochs": totals(arm_data["steps"][:5 * BATCHES]),
                         "last_5_epochs": totals(arm_data["steps"][-5 * BATCHES:])},
            "last_e50": {job: val_metrics(evaluations[EPOCHS][job]["metrics"]) for job in JOBS},
            "best": {role: {**endpoint["best"][role], **{mode: val_metrics(evaluations[endpoint["best"][role]["epoch"]]
                         [f"{role}_{mode}"]["metrics"]) for mode in MODES}} for role in ROLES},
            "metric_peaks": {job: {key: max(({"epoch": epoch, "value": row[job]["metrics"][key]}
                              for epoch, row in evaluations.items()), key=lambda item: (item["value"], item["epoch"]))
                              for key in AP} for job in JOBS}}


def comparison(root):
    arms = {arm: load_arm(root, arm, verify_binary=False) for arm in ARMS}
    a, an = (arms[arm] for arm in ARMS)
    acceptances = {arm: accepted(data) for arm, data in arms.items()}
    require_prior_acceptance(root, an["start"])
    compare_identity(a, an)
    epoch_rows, val_rows, class_rows = [], [], []
    for arm, data in arms.items():
        for epoch in range(1, EPOCHS + 1):
            row = totals(data["steps"][(epoch - 1) * BATCHES:epoch * BATCHES])
            exposures = row.pop("class_exposures")
            epoch_rows.append({"arm": arm, "epoch": epoch, **row, **dict(zip(AUX_CLASSES, exposures, strict=True))})
        for epoch, jobs in data["evaluations"].items():
            for job in JOBS:
                metrics = jobs[job]["metrics"]
                val_rows.append({"arm": arm, "epoch": epoch, "job": job, **val_metrics(metrics)})
                class_rows.extend({"arm": arm, "epoch": epoch, "job": job, "class": row["class"],
                                   "support": row["support"], **{metric: row[metric] for metric in AP_CLASS}}
                                  for row in metrics["per_class"])
    pairwise_rows = []
    for epoch in VAL_EPOCHS:
        for job in JOBS:
            pair = delta_metrics(*(val_metrics(arm["evaluations"][epoch][job]["metrics"]) for arm in (a, an)))
            pairwise_rows.append({"epoch": epoch, "job": job,
                                  **{key + "_delta_pp_or_count": value for key, value in pair["delta_pp_or_count"].items()},
                                  **{key + "_relative_pct": value for key, value in pair["relative_pct"].items()}})
    summaries = {arm: summarize_arm(data) for arm, data in arms.items()}
    report = {"schema": "PCSS_V04_PILOT_COMPARISON_V1", "status": "BOTH_ARMS_ACCEPTED", "seed": 42,
              "epochs_per_arm": EPOCHS, "lambda": COEFFICIENT, "VAL_per_arm": VAL_PASSES, "TEST": 0,
              "step_identity_checks": UPDATES, "val_identity": a["val_identity"], "auxiliary_classes": AUX_CLASSES,
              "starts_from_same_fresh_coco": True, "H200_prefix": True,
              "acceptance": {arm: {**row, "accepted_sha256": sha256(arms[arm]["directory"] / "ACCEPTED.json")}
                             for arm, row in acceptances.items()},
              "arms": summaries, "E50_last_deltas": {job: delta_metrics(*(summaries[arm]["last_e50"][job] for arm in ARMS)) for job in JOBS}}
    return report, epoch_rows, val_rows, pairwise_rows, class_rows


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def percent(value):
    return "未记录" if value is None else f"{100. * value:.3f}%"


def mib(value):
    return f"{value / (1024 ** 2):.1f}"


def render(report, class_rows):
    primary = report["E50_last_deltas"]["MASTER_STANDARD"]["delta_pp_or_count"]
    lines = ["# PCSS v0.4 Pilot-A 与 Pilot-AN 对比", "",
             f"两臂各完成 {EPOCHS} Epoch、{UPDATES} 个有效更新及 {VAL_PASSES} 个计划内 VAL pass，AMP Skip 与 TEST 均为 0。"
             "Pilot-AN 在 Pilot-A 验收通过后独立从相同 Fresh COCO 和相同 Decoder 初值启动。"
             "两个臂逐步核对了 A 批、匹配、ROI 目标、类别曝光和学习率。", "",
             f"E50 MASTER Standard 下，Pilot-AN − Pilot-A 的 Box mAP50–95 为 **{primary['box_map']:+.3f} pp**，"
             f"Mask mAP50–95 为 **{primary['mask_map']:+.3f} pp**。"
             "两臂的差值用于评估同源 N 特征相减在这次单种子、50 Epoch 的增量效果。持续性与跨种子稳定性待后续实验。", "",
             "## E50 Last", "",
             "| 臂 | 评价 | Box mAP50 | Box mAP50–95 | Mask mAP50 | Mask mAP50–95 | Box P / R | Mask P / R | Box TP / FP / FN | Mask TP / FP / FN |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for job in JOBS:
        for arm in ARMS:
            row = report["arms"][arm]["last_e50"][job]
            ap = " | ".join(percent(row[key]) for key in AP)
            pr = " | ".join(" / ".join(percent(row[f"{kind}_{key}"]) for key in ("precision", "recall")) for kind in ("box", "mask"))
            counts = " | ".join(" / ".join(str(row[f"{kind}_{k}"]) for k in ("tp", "fp", "fn")) for kind in ("box", "mask"))
            lines.append(f"| {ARM_NAMES[arm]} | {job} | {ap} | {pr} | {counts} |")
    lines.extend(["", "P/R 取同一原生 VAL pass 的指标；TP/FP/FN 按固定置信度 0.25 和匹配 IoU 0.50 统计。", "",
                  "| 评价 | Box mAP50 Δ pp | Box mAP50–95 Δ pp | Mask mAP50 Δ pp | Mask mAP50–95 Δ pp |",
                  "|---|---:|---:|---:|---:|"])
    for job, row in report["E50_last_deltas"].items():
        cells = " | ".join(f"{row['delta_pp_or_count'][key]:+.3f}" for key in AP)
        lines.append(f"| {job} | {cells} |")
    lines.extend(["", "## Best 权重与各指标峰值", "",
                  "各角色按 Standard 的 Box 与 Mask mAP50–95 之和选 Best，并取并列时较晚的 Epoch。"
                  "Fixed 的结果来自同一个 Best Epoch。每一项的独立峰值另外保存在结构化报告中。", "",
                  "| 臂 | 角色 | Best Epoch | 评价 | Box mAP50 | Box mAP50–95 | Mask mAP50 | Mask mAP50–95 |",
                  "|---|---|---:|---|---:|---:|---:|---:|"])
    for arm in ARMS:
        for role in ROLES:
            row = report["arms"][arm]["best"][role]
            for mode in MODES:
                ap = " | ".join(percent(row[mode][key]) for key in AP)
                lines.append(f"| {ARM_NAMES[arm]} | {role} | {row['epoch']} | {mode} | {ap} |")
    lines.extend(["", "## E50 MASTER Standard 七类 AP", "",
                  "| 类别 | VAL GT | A Box AP50 / AP50–95 | AN Box AP50 / AP50–95 | A Mask AP50 / AP50–95 | AN Mask AP50 / AP50–95 | Mask AP50–95 Δ pp |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    primary_classes = {(row["arm"], row["class"]): row for row in class_rows if row["epoch"] == EPOCHS and row["job"] == "MASTER_STANDARD"}
    for name in CLASSES:
        a, an = (primary_classes[arm, name] for arm in ARMS)
        ap = " | ".join(" / ".join(percent(row[key]) for key in pair) for pair in (AP_CLASS[:2], AP_CLASS[2:]) for row in (a, an))
        diff = 100. * (an["mask_ap50_95"] - a["mask_ap50_95"])
        lines.append(f"| {name} | {a['support']} | {ap} | {diff:+.3f} |")
    lines.extend(["", "PCSS 辅助损失覆盖六类。Tip curl 的 VAL 指标保留，沿用原生 J1 监督。", "",
                  "## 训练和资源", "",
                  "| 臂 | 有效配对 ROI | 活跃 / 空步 | N 图像前向合计 | PCSS 损失前/后五轮 | 裁剪步 | 峰值 CUDA allocated / reserved MiB | 完成耗时 h |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        row = report["arms"][arm]["training"]
        first, last = (row[f"{end}_5_epochs"]["pcss_loss_on_active_steps"] for end in ("first", "last"))
        lines.append(f"| {ARM_NAMES[arm]} | {row['active_rois']} | {row['active_steps']} / {row['empty_steps']} | {row['normal_images']} | "
                     f"{fmt(first)} / {fmt(last)} | {row['clipped_steps']} | {mib(row['peak_allocated_bytes'])} / "
                     f"{mib(row['peak_reserved_bytes'])} | {row['wall_seconds'] / 3600.:.3f} |")
    class_exposures = report["arms"]["pilot_a"]["training"]["class_exposures"]
    exposures = "、".join(f"{name} {count_value}" for name, count_value in zip(AUX_CLASSES, class_exposures, strict=True))
    lines.extend(["", f"两臂的六类有效实例曝光均为 {exposures}。", "",
                  "[结构化结果](pilot_comparison.json) · [每轮损失、配对与资源](train_epochs.csv) · [VAL 指标曲线数据](validation_curves.csv) · "
                  "[同轮绝对和相对差值](validation_deltas.csv) · [逐类 AP](validation_per_class.csv)", ""])
    return "\n".join(lines)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_report(root, output):
    report, epochs, val, deltas, classes = comparison(Path(root).resolve(strict=True))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json_exclusive(output / "pilot_comparison.json", report)
    for filename, rows in (("train_epochs.csv", epochs), ("validation_curves.csv", val),
                           ("validation_deltas.csv", deltas), ("validation_per_class.csv", classes)):
        write_csv(output / filename, rows)
    with (output / "PILOT_REPORT.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render(report, classes))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    accept = subcommands.add_parser("accept", help="Verify one completed arm and write its immutable PASS receipt")
    accept.add_argument("--root", type=Path, required=True)
    accept.add_argument("--arm", choices=ARMS, required=True)
    compare = subcommands.add_parser("compare", help="Analyze the existing VAL and TRAIN results of both accepted arms")
    compare.add_argument("--root", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "accept":
        result = accept_arm(args.root, args.arm)
    else:
        comparison_result = compare_report(args.root, args.output)
        result = {"status": comparison_result["status"], "output": str(args.output)}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
