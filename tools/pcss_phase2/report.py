"""Audit committed Phase 2 H200 receipts and render the locked VAL comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.formal_preflight import VAL_FILES_SHA
from tools.pcss_v04 import pilot_report as pilot


ARMS = {"c0": "J1-FP32", "c1": "A-only-FP32", "c2": "AN-FP32", "c3": "MS-PCSS", "c4": "Dynamic-PCSS"}
CONTRASTS = (("c1", "c0"), ("c2", "c1"), ("c2", "c0"), ("c3", "c2"), ("c4", "c2"))
EPOCHS, BATCHES = 200, 21
UPDATES = EPOCHS * BATCHES
EVAL_EPOCHS = tuple(range(5, EPOCHS + 1, 5))
LATE_EPOCHS = tuple(range(175, EPOCHS + 1, 5))
EVAL_COUNT = len(EVAL_EPOCHS) * len(pilot.JOBS)
SUPPORT = (81, 24, 37, 32, 10, 3, 109)
AREA_BANDS = ("tiny", "small", "medium", "large")
AREA_THRESHOLDS = (0.0020196759259259256, 0.007364969135802469, 0.029209280303030303)
RATE_KEYS = tuple(f"{d}_{kind}" for d in ("box", "mask") for kind in ("precision", "recall"))
COUNT_KEYS = ("gt", "detections", *pilot.COUNTS)
ALIASES = {"box_ap50": "box_map50", "box_ap50_95": "box_map", "mask_ap50": "mask_map50", "mask_ap50_95": "mask_map"}
P3_LOSSES = ("pcss_p3_loss", "pcss_p3_ce", "pcss_p3_dice")
TRAIN_LOSSES = (*pilot.LOSS_KEYS, *P3_LOSSES)
NOTE = (
    "Support-weighted AP is the mean of the seven class APs weighted by frozen GT instances. "
    "E175–E200 is the mean of the six scheduled checkpoint measurements. "
    "Native AP/P/R use the named role and operating mode. Fixed TP/FP/FN and size recall use "
    "confidence at least 0.25 and matched IoU at least 0.50. Best uses Box + Mask AP50–95 in Standard mode "
    "for each role, with later epochs winning ties. E200 MASTER Standard is the primary endpoint."
)


@dataclass
class Arm:
    name: str
    status: str
    start: dict | None = None
    done: dict | None = None
    hold: dict | None = None
    steps: list[dict] = field(default_factory=list)
    epochs: list[dict] = field(default_factory=list)
    evaluations: dict = field(default_factory=dict)
    input_sha256: dict[str, str] = field(default_factory=dict)
    outside_epoch_ledger: list[str] = field(default_factory=list)


def jsonl(path, expected_sha=None):
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    require(expected_sha is None or (pilot.is_sha(expected_sha) and actual == expected_sha),
            f"Ledger hash differs: {path}")
    require(not raw or raw.endswith(b"\n"), f"Ledger has an unterminated record: {path}")
    return [json.loads(line) for line in raw.splitlines()], actual


def checkpoint(directory, ref, epoch, verify_binary):
    pilot.validate_checkpoint(ref, directory, epoch=epoch, verify_binary=False)
    expected = f"checkpoints/E{epoch:03d}.pt"
    require(ref["file"] == expected and type(ref["bytes"]) is int and ref["bytes"] > 0,
            f"Checkpoint path or size differs: {directory.name}/E{epoch:03d}")
    marker = directory / "checkpoints" / f"E{epoch:03d}.receipt.json"
    require(marker.resolve(strict=True) == marker and pilot.read_json(marker) == ref,
            f"Checkpoint commit differs: {directory.name}/E{epoch:03d}")
    if verify_binary:
        pilot.receipt_path(directory, ref)


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def close(observed, expected):
    return observed is None if expected is None else (
        pilot.nonnegative(observed) and math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12))


def fixed_values(node, expected_gt):
    result = {k: node[k] for k in COUNT_KEYS}
    require(all(pilot.count(n) for n in result.values()) and result["gt"] == expected_gt,
            "Invalid fixed-confidence populations or counts")
    for domain in ("box", "mask"):
        tp, fp, fn = [result[f"{domain}_{kind}"] for kind in ("tp", "fp", "fn")]
        require(tp + fp == result["detections"] and tp + fn == result["gt"], "Fixed TP/FP/FN do not reconcile")
        for key, value in (("precision", rate(tp, tp + fp)), ("recall", rate(tp, tp + fn))):
            name = f"{domain}_{key}"
            require(close(node[name], value), "Fixed P/R differs from the confusion counts")
            result[name] = value
    return {f"fixed_{k}": v for k, v in result.items()}


def reduce_sizes(metrics, fixed_class, fixed_overall):
    original = metrics["size_recall"]
    require(set(original["per_class"]) == set(pilot.CLASSES), "Size recall class coverage differs")
    sections = {**original["per_class"], "Overall": original["overall"]}
    rows = []
    keys = ("gt", "mask_tp", "mask_fn")
    for cls, values in sections.items():
        require(set(values) == set(AREA_BANDS), "VAL size recall bins differ")
        expected = fixed_overall if cls == "Overall" else fixed_class[cls]
        for bucket in AREA_BANDS:
            node = values[bucket]
            gt, tp, fn = [node[k] for k in keys]
            require(all(pilot.count(n) for n in (gt, tp, fn)) and tp + fn == gt
                    and close(node["mask_recall"], rate(tp, gt)), "Size recall support or rate differs")
            rows.append({"class": cls, "size_bin": bucket, **{k: node[k] for k in (*keys, "mask_recall")}})
        require(all(sum(values[bucket][k] for bucket in AREA_BANDS) == expected[f"fixed_{k}"] for k in keys),
                "Size recall totals differ from VAL fixed counts")
    for bucket in AREA_BANDS:
        require(all(sum(original["per_class"][cls][bucket][k] for cls in pilot.CLASSES)
                    == original["overall"][bucket][k] for k in keys), "Size recall classes do not sum to overall")
    return rows


def normalize_pass(arm, epoch, job, ref, document):
    metric, binding = document["evaluation"], document["binding"]
    require(tuple(metric["configuration"]["size_thresholds"]) == AREA_THRESHOLDS, "Frozen VAL scale thresholds differ")
    val_fixed = metric["fixed_counts"]
    fixed = fixed_values(val_fixed["overall"], sum(SUPPORT))
    base = {"arm": arm, "epoch": epoch, "step": epoch * BATCHES, "job": job,
            "role": binding["role"], "mode": binding["mode"]}
    class_rows, fixed_class = [], {}
    for class_id, (name, support, native, counts) in enumerate(zip(
            pilot.CLASSES, SUPPORT, metric["per_class"], val_fixed["per_class"], strict=True)):
        require(native["id"] == counts["id"] == class_id and native["class"] == counts["class"] == name
                and native["support"] == support, "Frozen per-class VAL support or order differs")
        require(all(pilot.nonnegative(native[k]) and native[k] <= 1 for k in RATE_KEYS),
                "Invalid native per-class precision or recall")
        fixed_class[name] = fixed_values(counts, support)
        class_rows.append({**base, "class": name, "class_id": class_id, "support": support,
                           **{f"native_{k}": native[k] for k in (*pilot.AP_CLASS, *RATE_KEYS)}, **fixed_class[name]})
    require(all(sum(r[f"fixed_{k}"] for r in class_rows) == fixed[f"fixed_{k}"] for k in COUNT_KEYS),
            "Fixed confusion classes do not sum to overall")
    ap = {}
    for key, old in ALIASES.items():
        values = [row[f"native_{key}"] for row in class_rows]
        label = dict(zip(pilot.CLASSES, values, strict=True))
        macro7, macro6 = mean(values), mean(v for name, v in label.items() if name != "Tip curl")
        require(close(metric[old], macro7), f"Native AP differs from the seven-class mean: {arm} E{epoch} {job} {key}")
        ap.update({
            f"native_{key}": metric[old], f"macro7_{key}": macro7, f"macro6_without_tip_curl_{key}": macro6,
            f"support_weighted_{key}": sum(n * v for n, v in zip(SUPPORT, values, strict=True)) / sum(SUPPORT),
            f"burn_{key}": label["Burn"], f"corrosion_{key}": label["corrosion"], f"tip_curl_{key}": label["Tip curl"],
        })
    require(close(metric["macro7_mask_map"], ap["macro7_mask_ap50_95"]), "Recorded macro7 mask AP differs")
    overall = {**base, "images": metric["images"], "instances": metric["instances"], **ap,
               **{f"native_{key}": metric[key] for key in RATE_KEYS}, **fixed,
               "checkpoint_sha256": binding["checkpoint_sha256"], "state_sha256": binding["evaluation_state_sha256"],
               "evaluator_sha256": binding["evaluator_sha256"], "val_files_sha256": binding["val_files_sha256"],
               "val_receipt_sha256": ref["sha256"]}
    sizes = [{**base, **row} for row in reduce_sizes(metric, fixed_class, fixed)]
    return {"reference": ref, "metrics": metric, "overall": overall, "classes": class_rows, "sizes": sizes}


def evaluations(arm, directory, verify_binary):
    result = {}
    for epoch, row in enumerate(arm.epochs, 1):
        require(row["epoch"] == epoch and row["step"] == epoch * BATCHES <= len(arm.steps),
                f"Epoch ledger positions differ: {arm.name}/E{epoch:03d}")
        jobs = pilot.val_jobs(row.get("val"))
        require(set(jobs) == (set(pilot.JOBS) if epoch in EVAL_EPOCHS else set()),
                f"Missing or unexpected VAL jobs at a committed boundary: {arm.name}/E{epoch:03d}")
        saved = row.get("checkpoint")
        if saved is not None:
            checkpoint(directory, saved, epoch, verify_binary)
        if not jobs:
            continue
        require(saved is not None, f"Missing evaluation checkpoint: {arm.name}/E{epoch:03d}")
        marker = directory / "val" / f"epoch_{epoch:03d}.json"
        expected = {"epoch": epoch, "checkpoint_sha256": saved["sha256"], "split": "VAL", "jobs": jobs}
        require(marker.resolve(strict=True) == marker and pilot.read_json(marker) == expected,
                f"VAL boundary marker differs: {arm.name}/E{epoch:03d}")
        result[epoch] = {}
        for job in pilot.JOBS:
            ref = jobs[job]
            suffix = f"{epoch:03d}_{job}.json"
            require(ref["file"] == "val/validation_" + suffix, f"Evaluation reference differs: {arm.name}/{suffix}")
            doc = pilot.read_json(pilot.receipt_path(directory, ref))
            begin = directory / "val" / ("begin_" + suffix)
            require(begin.resolve(strict=True) == begin and pilot.read_json(begin) == doc["binding"],
                    f"VAL begin binding differs: {arm.name}/{suffix}")
            pilot.validate_val(doc, saved, epoch, job, arm.start["bindings"])
            require(doc["binding"]["val_files_sha256"] == VAL_FILES_SHA,
                    f"Frozen VAL manifest identity differs: {arm.name}/{job}")
            result[epoch][job] = normalize_pass(arm.name, epoch, job, ref, doc)
    return result

def dynamic_weight(row, active):
    decision = row["dynamic"]
    require(isinstance(decision, dict) and decision["active"] is (active > 0)
            and decision["lambda_cap"] == 24.0 and decision["epsilon"] == 1e-12,
            f"Invalid C4 dynamic scope: U{row['step']}")
    if not active:
        require(decision["vjp_count"] == decision["lambda_eff"] == 0 and decision["triggered"] is False,
                f"C4 inactive path calculated a weight or VJP: U{row['step']}")
        return 0.
    yolo, pcss = decision["yolo_grad_l2"], decision["pcss_grad_l2"]
    require(all(pilot.nonnegative(v) for v in (yolo, pcss)), f"Invalid C4 VJP gradient norm: U{row['step']}")
    weight = min(24., yolo / (pcss + 1e-12))
    require(close(decision["lambda_eff"], weight) and decision["triggered"] is (weight < 24.)
            and decision["vjp_count"] == 2 and decision["vjp_bn_bitwise_unchanged"] is True
            and close(decision["weighted_pcss_grad_l2"], weight * pcss)
            and close(decision["weighted_pcss_over_yolo"], rate(weight * pcss, yolo))
            and close(decision["raw_pcss_over_yolo"], rate(pcss, yolo)),
            f"C4 weight, VJP accounting or state isolation differs: U{row['step']}")
    return weight


def validate_steps(arm, profile):
    decoder_updates = 0
    knobs = profile["arms"][arm.name]
    for step, row in enumerate(arm.steps, 1):
        epoch, batch = (step - 1) // BATCHES + 1, (step - 1) % BATCHES
        require((row["step"], row["epoch"], row["batch_index"]) == (step, epoch, batch)
                and row["images"] == (28 if batch == BATCHES - 1 else 32),
                f"TRAIN order or batch size differs: {arm.name}/U{step}")
        require(all(pilot.is_sha(row[key]) for key in pilot.STEP_IDENTITIES),
                f"Missing replay identity: {arm.name}/U{step}")
        selected, active = row["selected_class_exposures"], row["active_rois"]
        require(len(selected) == 6 and all(pilot.count(n) for n in selected)
                and pilot.count(active) and active <= sum(selected), f"Invalid TRAIN exposure: {arm.name}/U{step}")
        require(arm.name != "c0" or active == 0, f"C0 used auxiliary supervision: U{step}")
        normal = row["normal_images"]
        require(pilot.count(normal) and normal <= row["images"]
                and (normal > 0) == (arm.name in ("c2", "c3", "c4") and active > 0)
                and (not normal or row["n_bn_unchanged"] is True),
                f"N forward or BN path differs: {arm.name}/U{step}")
        require(row["amp_skips"] == 0 and row["ema_updates"] == step and row["adamw_calls"] == 1,
                f"AMP, AdamW or EMA clock differs: {arm.name}/U{step}")
        decoder_updates += active > 0
        require(row["decoder_updates"] == decoder_updates, f"Auxiliary optimizer clock differs: {arm.name}/U{step}")
        require(all(pilot.nonnegative(row[key]) for key in ("seconds", "loss", "yolo_loss", "supcon_loss")),
                f"Invalid TRAIN losses or time: {arm.name}/U{step}")
        require(all(row.get(key) is None or pilot.nonnegative(row[key]) for key in TRAIN_LOSSES),
                f"Invalid auxiliary loss: {arm.name}/U{step}")
        require(all(pilot.count(row[k]) for k in ("peak_allocated_bytes", "peak_reserved_bytes"))
                and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"],
                f"Invalid CUDA memory receipt: {arm.name}/U{step}")
        if arm.name == "c3" and active:
            require(all(pilot.nonnegative(row.get(key)) for key in P3_LOSSES), f"Active C3 P3 loss missing: U{step}")
        proto_weight = dynamic_weight(row, active) if knobs["dynamic"] else knobs["proto_weight"]
        objective = (row["yolo_loss"] + profile["supcon"] * row["supcon_loss"]
                     + proto_weight * (row["pcss_loss"] or 0.) + knobs["p3_weight"] * (row["pcss_p3_loss"] or 0.))
        require(math.isclose(row["loss"], objective, rel_tol=2e-6, abs_tol=2e-5),
                f"TRAIN joint objective differs: {arm.name}/U{step}")
    require(len(arm.steps) <= UPDATES, f"TRAIN updates exceed H200: {arm.name}")


def read_arm(root, name, config, config_sha, verify_binary):
    directory = root / name
    if not directory.exists():
        return Arm(name, "NOT_STARTED")
    require(directory.resolve(strict=True) == directory and directory.is_dir(), f"Arm escaped run root: {name}")
    present = {key: directory / key for key in ("START.json", "DONE.json", "HOLD.json", "steps.jsonl", "epochs.jsonl")}
    for path in present.values():
        require(not path.is_symlink(), f"Run ledger is a symlink: {path}")
    start_path, done_path, hold_path = (present[key] for key in ("START.json", "DONE.json", "HOLD.json"))
    start, done, hold = [pilot.read_json(p) if p.is_file() else None for p in (start_path, done_path, hold_path)]
    require(not (done and hold), f"Conflicting DONE and HOLD records: {name}")
    arm = Arm(name, "COMPLETE" if done else "HOLD" if hold else "INCOMPLETE", start, done, hold)
    arm.input_sha256 = {path.name: sha256(path) for path in (start_path, done_path, hold_path) if path.is_file()}
    require(not hold or hold.get("arm") == name, f"HOLD arm identity differs: {name}")
    if not start:
        require(not done and not any(present[k].exists() for k in ("steps.jsonl", "epochs.jsonl")),
                f"Training ledger has no START identity: {name}")
        return arm
    frozen = start["bindings"]
    require(start["arm"] == frozen["arm_id"] == name and start["from_fresh_coco"] is True
            and start["stage"] == frozen["stage"] == "formal" and frozen["approval_sha256"] == config_sha
            and all(frozen[key] == config[key] for key in ("execution_id", "code_commit", "source_sha256"))
            and frozen["config_sha256"] == digest(config["profile"]), f"Arm START identity differs: {name}")
    checkpoint(directory, start["e0_checkpoint"], 0, verify_binary)
    for key in ("steps", "epochs"):
        path = present[f"{key}.jsonl"]
        if done or path.is_file():
            rows, ledger_hash = jsonl(path, done[f"{key}_sha256"] if done else None)
            setattr(arm, key, rows)
            arm.input_sha256[path.name] = ledger_hash
    validate_steps(arm, config["profile"])
    require(len(arm.epochs) <= EPOCHS, f"Epochs exceed the planned H200 horizon: {name}")
    arm.evaluations = evaluations(arm, directory, verify_binary)
    seen_files = {f"validation_{epoch:03d}_{job}.json" for epoch, jobs in arm.evaluations.items() for job in jobs}
    arm.outside_epoch_ledger = sorted(path.name for path in (directory / "val").glob("validation_*.json")
                                      if path.name not in seen_files)
    if done:
        require(done["arm"] == name and done["status"] == "TRAIN_COMPLETE" and done["TEST"] == done["amp_skips"] == 0
                and done["stage"] == "formal" and not arm.outside_epoch_ledger
                and done["effective_updates"] == len(arm.steps) == UPDATES and len(arm.epochs) == EPOCHS
                and done["val_passes"] == sum(map(len, arm.evaluations.values())) == EVAL_COUNT
                and tuple(arm.evaluations) == EVAL_EPOCHS, f"Incomplete formal arm: {name}")
        profile = config["profile"]
        actual_exposure = [sum(column) for column in zip(*(r["selected_class_exposures"] for r in arm.steps))]
        require(actual_exposure == profile["frozen_class_exposures"] == done["frozen_class_exposures"]
                and arm.steps[-1]["decoder_updates"] == (0 if name == "c0" else profile["frozen_active_aux_steps"]),
                f"Formal frozen exposure or active auxiliary clock differs: {name}")
        pilot.validate_endpoint(done["endpoint"], arm.evaluations, arm.epochs)
    return arm


def verify_parity(arms):
    started = [arm for arm in arms if arm.start]
    for key in ("coco_sha256", "initial_native_sha256", "initial_projection_sha256"):
        values = [arm.start[key] for arm in started]
        require(all(pilot.is_sha(n) for n in values) and len(set(values)) <= 1, f"Common initialization differs: {key}")
    step_owners = sorted(arms, key=lambda a: len(a.steps), reverse=True)
    reference = step_owners[0]
    for arm in step_owners[1:]:
        for a, b in zip(reference.steps, arm.steps):
            keys = (*pilot.STEP_IDENTITIES, "selected_class_exposures", "eligible_class_exposures", "images", "lr")
            require(all(a[key] == b[key] for key in keys),
                    f"Frozen TRAIN replay or LR parity differs: {arm.name}/U{b['step']}")
    validators, config_by_job, scale_support = set(), {}, {}
    for arm in arms:
        for epoch, values in arm.evaluations.items():
            for job, item in values.items():
                require(item["overall"]["evaluator_sha256"] == arm.start["evaluator_sha256"],
                        f"VAL evaluator differs from the START binding: {arm.name}/E{epoch}/{job}")
                validators.add(item["overall"]["evaluator_sha256"])
                configuration = item["metrics"]["configuration"]
                require(config_by_job.setdefault(job, configuration) == configuration,
                        f"Evaluator config drift: {arm.name}/E{epoch}/{job}")
                for row in item["sizes"]:
                    key = (row["class"], row["size_bin"])
                    require(scale_support.setdefault(key, row["gt"]) == row["gt"],
                            "VAL scale population differs across arms")
    require(len(validators) <= 1, "More than one VAL evaluator identity present")
    return next(iter(validators), None)


def csv_rows(path, rows):
    if rows:
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def measured_rows(arms, name):
    return [row for arm in arms for jobs in arm.evaluations.values() for item in jobs.values()
            for row in ([item[name]] if name == "overall" else item[name])]


def windows(rows, keys, measures):
    groups = defaultdict(list)
    for row in rows:
        if row["epoch"] in LATE_EPOCHS:
            groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for group_key, group in groups.items():
        epochs = tuple(row["epoch"] for row in group)
        require(epochs == LATE_EPOCHS, f"Missing E175–E200 evaluation for {group_key}")
        avg = {key: mean(r[key] for r in group) if all(r[key] is not None for r in group) else None for key in measures}
        result.append({**dict(zip(keys, group_key, strict=True)), "window": "E175_E200_MEAN",
                       "epochs": "|".join(map(str, epochs)), "points": len(group), **avg})
    return result


def endpoints(arms):
    output = []
    for arm in arms:
        selected = arm.done["endpoint"]
        for role in pilot.ROLES:
            best = selected["best"][role]
            for endpoint, epoch in (("E200_LAST", EPOCHS), ("BEST_STANDARD_FITNESS", best["epoch"])):
                fitness = arm.evaluations[epoch][role + "_STANDARD"]["metrics"]
                for mode in pilot.MODES:
                    evaluation = arm.evaluations[epoch][role + "_" + mode]
                    output.append({"endpoint": endpoint,
                                   "role_standard_fitness": fitness["box_map"] + fitness["mask_map"],
                                   "checkpoint_file": arm.epochs[epoch - 1]["checkpoint"]["file"],
                                   "val_receipt_file": evaluation["reference"]["file"], **evaluation["overall"]})
    return output


def paired_changes(rows, span):
    keys = ("job", "class") if rows and "class" in rows[0] else ("job",)
    index = {(row["arm"], *(row[k] for k in keys)): row for row in rows}
    result = []
    count_keys = {f"fixed_{k}" for k in COUNT_KEYS}
    for left, right in CONTRASTS:
        for a in rows:
            if a["arm"] != left:
                continue
            b = index.get((right, *(a[k] for k in keys)))
            if b is None:
                continue
            delta = {f"{k}_delta_pp": 100 * (a[k] - b[k]) for k in a
                     if k.endswith(("_ap50", "_ap50_95", "_precision", "_recall")) and a[k] is not None and b[k] is not None}
            counts = {f"{k}_delta": a[k] - b[k] for k in a if k in count_keys}
            result.append({"span": span, "arm": left, "reference_arm": right, **{k: a[k] for k in keys},
                           **delta, **counts})
    return result


def numbers(node, prefix=""):
    flattened = {}
    for key, value in node.items():
        name = prefix + key
        if pilot.numeric(value) or isinstance(value, bool):
            flattened[name] = value
        elif isinstance(value, dict):
            flattened.update(numbers(value, name + "."))
    return flattened


def merge_c3_support(base, steps):
    receipts = [step["p3_validity"] for step in steps]
    for step, node in zip(steps, receipts, strict=True):
        require(node["targets_and_boxes_verified"] is node["targets_shared_and_unchanged"]
                is node["cpu_rng_unchanged"] is True and node["active_rois"] == step["active_rois"]
                and node["input_roi_target_sha256"] == step["roi_target_sha256"],
                f"C3 target/box validity receipt differs: U{step['step']}")
        require(set(node["strides"]) == ({"4", "8"} if node["active_rois"] else set()),
                f"C3 feature validity stride coverage differs: U{step['step']}")
        if node["strides"]:
            require(sum(node["cross_stride_support"].values()) == node["supervised_bins"],
                    f"C3 cross-stride support does not sum to supervised bins: U{step['step']}")
    active = [node for node in receipts if node["active_rois"]]
    if not active:
        return []
    totals = {key: sum(node[key] for node in active) for key in ("active_rois", "supervised_bins", "foreground_bins")}
    cross_keys = active[0]["cross_stride_support"]
    cross = {k: sum(node["cross_stride_support"][k] for node in active) for k in cross_keys}
    results = []
    for stride in ("4", "8"):
        values = [node["strides"][stride] for node in active]
        mean_key = "mean_valid_interpolation_mass_on_supervised_bins"
        counts = {k: sum(value[k] for value in values) for k in values[0] if k != mean_key}
        results.append({**base, **totals, "stride": int(stride), "audited_steps": len(receipts), "active_steps": len(active),
                        "audit_seconds": sum(node["elapsed_seconds"] for node in receipts), **counts, **cross,
                        "incomplete_supervised_fraction": rate(counts["supervised_bins_incompletely_supported"], totals["supervised_bins"]),
                        "incomplete_foreground_fraction": rate(counts["foreground_bins_incompletely_supported"], totals["foreground_bins"]),
                        mean_key: sum(v[mean_key] * node["supervised_bins"] for v, node in zip(values, active, strict=True))
                                  / totals["supervised_bins"]})
    return results


def training_tables(arms):
    rows, telemetry, trajectories, support_rows = [], [], [], []
    for arm in arms:
        groups = defaultdict(list)
        for row in arm.steps:
            groups[row["epoch"]].append(row)
        epoch_elapsed = {row["epoch"]: row.get("seconds") for row in arm.epochs}
        for epoch, steps in groups.items():
            base = {"arm": arm.name, "status": arm.status, "epoch": epoch, "updates": len(steps)}
            values = {k: [row[k] for row in steps if row.get(k) is not None] for k in TRAIN_LOSSES}
            rows.append({**base, "train_seconds": sum(row["seconds"] for row in steps),
                         "epoch_wall_seconds": epoch_elapsed.get(epoch),
                         "step_seconds_median": median(row["seconds"] for row in steps),
                         "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in steps),
                         "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in steps),
                         "candidate_rois": sum(sum(row["selected_class_exposures"]) for row in steps),
                         "active_rois": sum(row["active_rois"] for row in steps),
                         "normal_images": sum(row["normal_images"] for row in steps),
                         "auxiliary_active_updates": sum(row["active_rois"] > 0 for row in steps),
                         **{key + "_mean": mean(v) if v else None for key, v in values.items()}})
            if arm.name not in ("c3", "c4"):
                continue
            series = defaultdict(list)
            for step in steps:
                dynamic = numbers(step.get("dynamic") or {}, "dynamic.")
                extra = numbers({key: value for key, value in step.items()
                                 if key.startswith(("pcss_", "lambda_", "p3_", "proto_")) and key != "pcss_precision"})
                values = {**extra, **dynamic}
                telemetry.append({"arm": arm.name, "epoch": epoch, "step": step["step"], "active_rois": step["active_rois"],
                                  **values})
                if step["active_rois"]:
                    for key, value in values.items():
                        series[key].append(value)
            for key, values in series.items():
                trajectories.append({**base, "metric": key, "observations": len(values),
                                     "mean": mean(values), "median": median(values),
                                     "min": min(values), "max": max(values)})
            if arm.name == "c3":
                support_rows.extend(merge_c3_support(base, steps))
    return rows, telemetry, trajectories, support_rows

def arm_summary(arm):
    epochs = tuple(arm.evaluations)
    return {"arm": arm.name, "label": ARMS[arm.name], "status": arm.status,
            "committed_steps": len(arm.steps), "committed_epochs": len(arm.epochs), "val_passes": len(epochs) * len(pilot.JOBS),
            "latest_val_epoch": epochs[-1] if epochs else None, "hold": arm.hold, "input_sha256": arm.input_sha256,
            "validation_receipts_outside_committed_epochs": arm.outside_epoch_ledger,
            "started_at": arm.start.get("started_at") if arm.start else None,
            "finished_at": arm.done.get("finished_at") if arm.done else None,
            "wall_seconds": arm.done.get("seconds") if arm.done else None,
            "train_seconds": sum(row["seconds"] for row in arm.steps),
            "peak_allocated_bytes": max((row["peak_allocated_bytes"] for row in arm.steps), default=None),
            "peak_reserved_bytes": max((row["peak_reserved_bytes"] for row in arm.steps), default=None),
            "amp_skips": arm.steps[-1]["amp_skips"] if arm.steps else None}


def markdown(path, status, arms, last, late):
    top = ["# PCSS Phase 2 VAL 汇总", "",
           f"执行状态为 **{status}**。协议计划为 5 臂和 800 个原生 VAL pass。", "",
           "| 臂 | 状态 | 提交更新 | 提交 Epoch | 已提交 VAL pass |",
           "| --- | --- | ---: | ---: | ---: |"]
    top.extend(f"| {row['arm'].upper()} {row['label']} | {row['status']} | {row['committed_steps']} | "
               f"{row['committed_epochs']} | {row['val_passes']} |" for row in arms)
    keys = ("native_box_ap50_95", "macro7_mask_ap50_95", "macro6_without_tip_curl_mask_ap50_95",
            "support_weighted_mask_ap50_95", "burn_mask_ap50_95", "corrosion_mask_ap50_95")
    if last:
        top.extend(["", "## MASTER Standard", "",
                    "| 臂 | 区间 | Box AP50–95 | Mask AP50–95 七类 | 六类 | 支持度加权 | Burn | corrosion |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for label, values in (("E200 Last", last), ("E175–200 mean", late)):
            for row in values:
                if row["job"] == "MASTER_STANDARD":
                    values_text = " | ".join(f"{100 * row[key]:.2f}%" for key in keys)
                    top.append(f"| {row['arm'].upper()} | {label} | {values_text} |")
    top.extend(["", NOTE, "", "本汇总直接读取封存回执。科研解释与阶段决策以独立审计为准。"])
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(top) + "\n")


def report(root, output, *, partial=False, verify_binary=False):
    root, output = root.resolve(strict=True), output.resolve()
    base = root.parent if root.name == "formal" and not (root / "CONFIG.json").exists() else root
    formal = base / "formal"
    require(not output.exists() and not output.is_relative_to(formal), "Use a fresh directory outside the formal receipts")
    config_path = base / "CONFIG.json"
    config, config_sha = pilot.read_json(config_path), sha256(config_path)
    if formal.exists():
        smoke = pilot.read_json(base / "SMOKE_PASS.json")
        require(smoke["status"] == "PASS" and smoke["config_sha256"] == config_sha and
                smoke["source_sha256"] == config["source_sha256"], "Formal input lacks the matched smoke PASS")
    arms = [read_arm(formal, name, config, config_sha, verify_binary) for name in ARMS]
    completed = [arm for arm in arms if arm.status == "COMPLETE"]
    other = [arm for arm in arms if arm.status != "COMPLETE"]
    require(not other or partial, "Formal closeout needs five complete arms. Use --partial for interrupted arms.")
    evaluator_sha256 = verify_parity(arms)
    total = sum(len(arm.evaluations) * len(pilot.JOBS) for arm in arms)
    status = "COMPLETE" if not other else "PARTIAL"
    require(status != "COMPLETE" or total == 800, "Formal evaluation must contain 800 committed VAL receipts")
    output.mkdir(parents=True, exist_ok=False)
    overall, classes, sizes = [measured_rows(completed, name) for name in ("overall", "classes", "sizes")]
    keys = ("arm", "job", "role", "mode")
    cluster_keys = (*keys, "class", "class_id", "support")
    last_overall = [row for row in overall if row["epoch"] == EPOCHS]
    last_class = [row for row in classes if row["epoch"] == EPOCHS]
    overall_metrics = [key for key in (overall[0] if overall else {}) if key.startswith((
        "native_", "macro7_", "macro6_", "support_weighted_", "burn_", "corrosion_", "tip_curl_", "fixed_"))]
    class_metrics = [key for key in (classes[0] if classes else {}) if key.startswith(("native_", "fixed_"))]
    late_overall = windows(overall, keys, overall_metrics)
    late_class = windows(classes, cluster_keys, class_metrics)
    late_sizes = windows(sizes, (*keys, "class", "size_bin"), ("gt", "mask_tp", "mask_fn", "mask_recall"))
    training, telemetry, trajectories, support_rows = training_tables(arms)
    statuses = [arm_summary(arm) for arm in arms]
    tables = {
        "val_overall_by_epoch": overall, "val_per_class_by_epoch": classes, "val_size_recall_by_epoch": sizes,
        "val_best_and_last": endpoints(completed), "val_e175_e200_mean": late_overall,
        "val_per_class_e175_e200_mean": late_class, "val_size_recall_e175_e200_mean": late_sizes,
        "val_overall_contrasts": paired_changes(last_overall, "E200_LAST") + paired_changes(late_overall, "E175_E200_MEAN"),
        "val_class_contrasts": paired_changes(last_class, "E200_LAST") + paired_changes(late_class, "E175_E200_MEAN"),
        "training_by_epoch": training, "c3_c4_training_steps": telemetry, "c3_c4_trajectories": trajectories,
        "c3_validity_support_by_epoch": support_rows,
        "partial_committed_val_overall": measured_rows(other, "overall"),
        "partial_committed_val_per_class": measured_rows(other, "classes"),
        "partial_committed_val_size_recall": measured_rows(other, "sizes"),
    }
    for name, rows in tables.items():
        csv_rows(output / (name + ".csv"), rows)
    write_json_exclusive(output / "summary.json", {
        "schema": "PCSS_PHASE2_FIVE_ARM_REPORT_V1", "status": status, "arms": statuses,
        "run_config_sha256": config_sha, "scope": "Read-only authenticated TRAIN and VAL receipts",
        "planned_eval_passes": 800, "observed_committed_eval_passes": total,
        "complete_arm_eval_passes": len(overall), "partial_arm_eval_passes": total - len(overall),
        "expected_eval_epochs": EVAL_EPOCHS, "late_window_epochs": LATE_EPOCHS,
        "val_files_sha256": VAL_FILES_SHA, "evaluator_sha256": evaluator_sha256,
        "val_support": dict(zip(pilot.CLASSES, SUPPORT, strict=True)), "verify_checkpoint_binary_sha256": verify_binary,
        "overall_primary_e200": [row for row in last_overall if row["job"] == "MASTER_STANDARD"],
        "overall_primary_late_mean": [row for row in late_overall if row["job"] == "MASTER_STANDARD"],
        "measurement_notes": NOTE, "table_rows": {name: len(rows) for name, rows in tables.items()},
    })
    markdown(output / "REPORT.md", status, statuses, last_overall, late_overall)
    from .report_figures import render
    render(output, overall, late_overall, tables["val_class_contrasts"], sizes, training, trajectories)
    with (output / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        for path in sorted(p for p in output.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
            stream.write(f"{sha256(path)}  {path.name}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Execution base with CONFIG.json, or its formal/ directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--partial", action="store_true", help="Report committed evidence from HOLD and incomplete arms")
    parser.add_argument("--verify-checkpoints", action="store_true", help="Also rehash full checkpoint binaries")
    args = parser.parse_args()
    report(args.run, args.output, partial=args.partial, verify_binary=args.verify_checkpoints)


if __name__ == "__main__":
    main()
