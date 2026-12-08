"""Audit Phase 3 formal receipts and compare with accepted Phase 2 controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import tarfile

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.schedule import mathematical_lr
from tools.pcss_phase2 import report as p2
from tools.pcss_v04 import pilot_report as pilot


ARM_NAMES = {"j0": "YOLO11n-seg (J0)", "c0": "J1-FP32 (C0)", "c1": "A-only-FP32 (C1)",
             "c2": "AN-FP32 true pair (C2)", "c5": "AN-FP32 shuffled (C5)"}
CONTROL_ARMS = ("c0", "c1", "c2")
CONTRASTS = (
    ("c0", "j0", "SupCon increment"),
    ("c1", "c0", "A-only increment"),
    ("c2", "c1", "same-source N increment"),
    ("c2", "c5", "true N minus shuffled N"),
)
P2_ACCEPTANCE_SHA = "1e04c13305ec43e259854286db5d9151744e28fa68770d155651c1bdc3f69a8d"
KEYS = ("arm", "job", "role", "mode")
CLASS_KEYS = (*KEYS, "class", "class_id", "support")
SIZE_KEYS = (*KEYS, "class", "size_bin")
STRING_FIELDS = {"arm", "job", "role", "mode", "class", "size_bin", "endpoint", "source",
                 "checkpoint_file", "val_receipt_file", "epochs", "window", "status"}
PRIMARY = "MASTER_STANDARD"


def file_manifest(path):
    entries = {}
    for entry in path.read_text(encoding="utf-8-sig").splitlines():
        value, leaf = entry.split("  ", 1)
        require(pilot.is_sha(value) and leaf not in entries, f"Invalid evidence manifest entry: {leaf}")
        entries[leaf] = value
    return entries


def rows_csv(path):
    def value(key, field):
        if key in STRING_FIELDS or key.endswith("_sha256"):
            return field
        if field == "":
            return None
        try:
            return int(field)
        except ValueError:
            converted = float(field)
            require(math.isfinite(converted), f"Nonfinite accepted Phase 2 metric: {key}")
            return converted

    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{key: value(key, field) for key, field in row.items()}
                for row in csv.DictReader(stream) if row["arm"] in CONTROL_ARMS]


def read_starts(root, acceptance):
    evidence = root / "evidence"
    archive = evidence / "formal_receipts.tar.gz"
    index = evidence / "PUBLIC_EVIDENCE_SHA256SUMS"
    require(sha256(archive) == acceptance["formal_public_archive_sha256"]
            and sha256(index) == acceptance["formal_public_manifest_sha256"],
            "Published Phase 2 receipt archive identity changed")
    expected = file_manifest(index)
    starts = {}
    with tarfile.open(archive, "r|gz") as bundle:
        for item in bundle:
            for arm in CONTROL_ARMS:
                name = f"formal/{arm}/START.json"
                if item.name == name:
                    with bundle.extractfile(item) as member:
                        data = member.read()
                    require(arm not in starts and hashlib.sha256(data).hexdigest() == expected[name],
                            f"Phase 2 {arm} initialization identity changed")
                    starts[arm] = json.loads(data)
    require(set(starts) == set(CONTROL_ARMS), "Phase 2 historical initialization receipts are incomplete")
    return starts


def read_phase2(path):
    root = path.parent if path.name == "comparison" else path
    marker = root / "FINAL_ACCEPTANCE.json"
    require(sha256(marker) == P2_ACCEPTANCE_SHA, "Phase 2 acceptance differs from the frozen delivery")
    acceptance = json.loads(marker.read_bytes())
    comparison = root / "comparison"
    index = comparison / "SHA256SUMS"
    require(sha256(index) == acceptance["comparison_manifest_sha256"], "Phase 2 comparison manifest changed")
    expected = file_manifest(index)
    tables = {}
    leaves = ("val_overall_by_epoch", "val_per_class_by_epoch", "val_size_recall_by_epoch",
              "val_best_and_last", "training_by_epoch")
    for leaf in leaves:
        file = comparison / f"{leaf}.csv"
        require(sha256(file) == expected[file.name], f"Phase 2 comparison member changed: {file.name}")
        tables[leaf] = rows_csv(file)
    for arm in CONTROL_ARMS:
        present = [(r["epoch"], r["job"]) for r in tables["val_overall_by_epoch"] if r["arm"] == arm]
        require(len(present) == p2.EVAL_COUNT and set(present) == {
            (epoch, job) for epoch in p2.EVAL_EPOCHS for job in pilot.JOBS
        }, f"Incomplete Phase 2 frozen control: {arm}")
    return acceptance, tables, read_starts(root, acceptance)


def validate_train(arm):
    decoder_updates = 0
    for i, row in enumerate(arm.steps, 1):
        epoch0, batch0 = divmod(i - 1, p2.UPDATES // p2.EPOCHS)
        expected_lr = mathematical_lr(i, p2.EPOCHS)
        require((row["step"], row["epoch"], row["batch_index"], row["images"]) ==
                (i, epoch0 + 1, batch0, 32 if batch0 < 20 else 28)
                and len(row["lr"]) == len(expected_lr)
                and all(math.isclose(actual, expected, rel_tol=0., abs_tol=1e-14)
                        for actual, expected in zip(row["lr"], expected_lr)),
                f"Frozen TRAIN position or LR differs: {arm.name}/U{i}")
        native_keys = ("native_batch_sha256", "trace_sha256")
        require(all(pilot.is_sha(row[key]) if arm.name == "c5" or key in native_keys else row[key] is None
                    for key in pilot.STEP_IDENTITIES), f"Replay identities differ: {arm.name}/U{i}")
        require(row["amp_skips"] == 0 and row["adamw_calls"] == 1 and row["ema_updates"] == i,
                f"TRAIN AdamW/EMA/AMP clocks differ: {arm.name}/U{i}")
        require(all(pilot.nonnegative(row[key]) for key in ("loss", "yolo_loss", "seconds"))
                and all(pilot.count(row[key]) for key in ("active_rois", "normal_images", "peak_allocated_bytes",
                                                       "peak_reserved_bytes"))
                and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"],
                f"Nonfinite or malformed TRAIN loss, timing or memory evidence: {arm.name}/U{i}")
        active = row["active_rois"] > 0
        supcon, auxiliary = row.get("supcon_loss"), row.get("pcss_loss")
        if arm.name == "j0":
            require(not active and not row["normal_images"] and supcon in (None, 0.) and auxiliary in (None, 0.),
                    f"Native J0 used auxiliary supervision: U{i}")
            objective = row["yolo_loss"]
        else:
            replay = row["shuffled"]
            require((row["normal_images"] > 0) == active and (not active or row["n_bn_unchanged"] is True)
                    and pilot.nonnegative(supcon) and (auxiliary is None or pilot.nonnegative(auxiliary)),
                    f"C5 auxiliary route, loss or BN differs: U{i}")
            require(replay["n_images_identical_to_true"] is True and
                    all(replay[key] == row[other] for key, other in (
                        ("native_batch_sha256", "native_batch_sha256"), ("trace_sha256", "trace_sha256"),
                        ("target_bytes_sha256", "roi_target_sha256"), ("normal_replay_sha256", "n_replay_sha256")))
                    and all(pilot.is_sha(replay[key]) for key in (
                        "shuffled_boxes_n_bytes_sha256", "permutation_sha256", "donor_plan_sha256")),
                    f"C5 donor receipt no longer binds the canonical supervised replay: U{i}")
            objective = row["yolo_loss"] + 8 * supcon + 24 * (auxiliary or 0.)
        decoder_updates += active
        require(row["decoder_updates"] == decoder_updates
                and math.isclose(row["loss"], objective, rel_tol=2e-6, abs_tol=2e-5),
                f"TRAIN auxiliary clock or loss formula differs: {arm.name}/U{i}")


def read_phase3_arm(base, name, verify_checkpoints, admission):
    directory = base / "formal" / name
    if not directory.exists():
        blocked = name == "c5" and admission and admission["status"] == "HOLD"
        return p2.Arm(name, "HOLD" if blocked else "NOT_STARTED", hold=admission if blocked else None)
    require(directory.resolve(strict=True) == directory, "Formal arm directory escaped")
    config_path = base / "CONFIG.json"
    config, config_sha = json.loads(config_path.read_bytes()), sha256(config_path)
    smoke_path = base / "SMOKE_PASS.json"
    smoke = json.loads(smoke_path.read_bytes())
    require(smoke["status"] == "PASS" and smoke["config_sha256"] == config_sha
            and smoke["source_sha256"] == config["source_sha256"] and smoke["arm"] == name
            and smoke["test_accesses"] == smoke["val_accesses"] == 0, "Phase 3 formal smoke binding differs")
    paths = {leaf: directory / f"{leaf}.json" for leaf in ("START", "DONE", "HOLD")}
    controls = {leaf: json.loads(file.read_bytes()) if file.is_file() else None for leaf, file in paths.items()}
    start, done, hold = (controls[x] for x in ("START", "DONE", "HOLD"))
    require(not (done and hold), f"Conflicting terminal records for {name}")
    arm = p2.Arm(name, "COMPLETE" if done else "HOLD" if hold else "INCOMPLETE", start, done, hold)
    arm.input_sha256 = {p.name: sha256(p) for p in (config_path, smoke_path, *paths.values()) if p.is_file()}
    require(not hold or hold["arm"] == name, "Phase 3 HOLD arm identity differs")
    if not start:
        require(not done and not any((directory / (leaf + ".jsonl")).exists() for leaf in ("epochs", "steps")),
                "TRAIN logs appeared without START")
        return arm
    binding = start["bindings"]
    require(start["arm"] == binding["arm_id"] == name and start["stage"] == binding["stage"] == "formal"
            and start["from_fresh_coco"] is True and binding["approval_sha256"] == config_sha
            and binding["config_sha256"] == digest(config["profile"])
            and all(binding[key] == config[key] for key in ("execution_id", "code_commit", "source_sha256")),
            f"Phase 3 START identity differs: {name}")
    if name == "c5":
        path = base / "C5_ADMISSION.json"
        require(path.is_file() and sha256(path) == config["c5_admission_sha256"] == start["c5_admission_sha256"],
                "C5 START does not bind its authorized pairing evidence")
    p2.checkpoint(directory, start["e0_checkpoint"], 0, verify_checkpoints)
    for key in ("steps", "epochs"):
        path = directory / (key + ".jsonl")
        if done or path.is_file():
            values, observed = p2.jsonl(path, done[key + "_sha256"] if done else None)
            setattr(arm, key, values)
            arm.input_sha256[path.name] = observed
    require(len(arm.steps) <= p2.UPDATES and len(arm.epochs) <= p2.EPOCHS, "Phase 3 exceeded the frozen H200 schedule")
    validate_train(arm)
    arm.evaluations = p2.evaluations(arm, directory, verify_checkpoints)
    stored = {f"validation_{epoch:03d}_{job}.json" for epoch, jobs in arm.evaluations.items() for job in jobs}
    arm.outside_epoch_ledger = sorted(path.name for path in (directory / "val").glob("validation_*.json")
                                      if path.name not in stored)
    if done:
        require(done["status"] == "TRAIN_COMPLETE" and done["stage"] == "formal" and done["arm"] == name
                and done["TEST"] == done["amp_skips"] == 0
                and done["effective_updates"] == len(arm.steps) == p2.UPDATES and len(arm.epochs) == p2.EPOCHS
                and done["val_passes"] == p2.EVAL_COUNT and tuple(arm.evaluations) == p2.EVAL_EPOCHS
                and not arm.outside_epoch_ledger, f"Incomplete Phase 3 formal arm: {name}")
        expected_exposure = [0] * 6 if name == "j0" else config["profile"]["frozen_class_exposures"]
        expected_updates = 0 if name == "j0" else config["profile"]["frozen_active_aux_steps"]
        require(done["frozen_class_exposures"] == expected_exposure
                and arm.steps[-1]["decoder_updates"] == expected_updates, f"Phase 3 final exposure clock differs: {name}")
        pilot.validate_endpoint(done["endpoint"], arm.evaluations, arm.epochs)
    return arm


def validate_restore_context(arms, phase2_acceptance, starts, control_rows):
    old_val = {(r["epoch"], r["job"]): r for r in control_rows if r["arm"] == "c2"}
    for arm in arms:
        if not arm.start:
            continue
        initial = starts["c2"]
        keys = ["coco_sha256", "initial_native_sha256"]
        if arm.name == "c5":
            keys.extend(("initial_decoder_sha256", "initial_projection_sha256"))
        require(all(pilot.is_sha(arm.start[k]) and arm.start[k] == initial[k] for k in keys),
                f"Fresh Phase 3 initialization does not match its Phase 2 control: {arm.name}")
        if arm.name == "j0":
            require(arm.start.get("initial_decoder_sha256") is None
                    and arm.start.get("initial_projection_sha256") is None, "J0 initialized an auxiliary head")
        for epoch, cases in arm.evaluations.items():
            for job, case in cases.items():
                observed, frozen = case["overall"], old_val[epoch, job]
                require(observed["evaluator_sha256"] == frozen["evaluator_sha256"] ==
                        phase2_acceptance["evaluator_sha256"] == arm.start["evaluator_sha256"]
                        and observed["val_files_sha256"] == frozen["val_files_sha256"] ==
                        phase2_acceptance["val_files_sha256"], f"Frozen Phase 2 and Phase 3 VAL identities differ: {arm.name}")


def step_rows(arms):
    fields = (*pilot.LOSS_KEYS, "active_rois", "normal_images", "amp_scale", "amp_skips", "decoder_updates",
              "peak_allocated_bytes", "peak_reserved_bytes", "seconds")
    return [
        {"arm": arm.name, "source_status": arm.status,
         **{k: row[k] for k in ("epoch", "step", "batch_index", "images")},
         **{k: row.get(k) for k in fields},
         **{f"lr_group_{i}": rate for i, rate in enumerate(row["lr"])},
         "joint_gradient_before_clip": row.get("preclip", {}).get("joint"),
         "joint_gradient_after_clip": row.get("postclip", {}).get("joint"),
        }
        for arm in arms for row in arm.steps
    ]


def window(known, keys):
    metrics = [k for k in known[0] if k.startswith(
        ("native_", "macro7_", "macro6_", "support_weighted_", "burn_", "corrosion_", "tip_curl_", "fixed_"))]
    return p2.windows(known, keys, metrics)


def arm_jobs(status, observed, span):
    indexed = {(r["arm"], r["job"]): r for r in observed}
    return [
        {"span": span, **(indexed[arm, job] if (arm, job) in indexed else
                         {"arm": arm, "job": job, "role": job.split("_")[0], "mode": job.split("_")[1]}),
         "result_status": "OBSERVED" if (arm, job) in indexed else status[arm]["status"],
         "missing_reason": None if (arm, job) in indexed else status[arm]["missing_reason"]}
        for arm in ARM_NAMES for job in pilot.JOBS
    ]


def contrasts(known, status, *, per_class=False):
    keys = ("class",) if per_class else ()
    grouped = {(r["arm"], r["job"], *(r[k] for k in keys)): r for r in known}
    measures = tuple(k for k in known[0] if k.endswith(("_ap50", "_ap50_95", "_precision", "_recall")))
    counts = tuple(k for k in known[0] if k in {"fixed_" + n for n in p2.COUNT_KEYS})
    rows = []
    for left, right, hypothesis in CONTRASTS:
        for job in pilot.JOBS:
            for label in pilot.CLASSES if per_class else (None,):
                key = (job, label) if per_class else (job,)
                a, b = (grouped.get((arm, *key)) for arm in (left, right))
                observed = a is not None and b is not None
                row = {"arm": left, "reference_arm": right, "contrast": hypothesis, "job": job,
                       "status": "OBSERVED" if observed else "UNAVAILABLE",
                       "missing_reason": None if observed else "; ".join(
                           f"{arm}: {status[arm]['missing_reason']}" for arm, present in ((left, a), (right, b)) if present is None)}
                if per_class:
                    row["class"] = label
                if observed:
                    row.update({k + "_delta_pp": 100 * (a[k] - b[k]) if a[k] is not None and b[k] is not None else None
                                for k in measures})
                    row.update({k + "_delta": a[k] - b[k] for k in counts})
                rows.append(row)
    return rows


def status_map(new_arms):
    status = {name: {"status": "COMPLETE", "committed_steps": p2.UPDATES, "committed_epochs": p2.EPOCHS,
                     "val_passes": p2.EVAL_COUNT, "missing_reason": None, "source": "Phase 2 accepted control"}
              for name in CONTROL_ARMS}
    for arm in new_arms:
        base = {"status": arm.status, "committed_steps": len(arm.steps), "committed_epochs": len(arm.epochs),
                "val_passes": sum(map(len, arm.evaluations.values())), "source": "Phase 3 observed",
                "input_sha256": arm.input_sha256, "uncommitted_val_receipts": arm.outside_epoch_ledger}
        reason = None
        if arm.status != "COMPLETE":
            receipt = arm.hold or {}
            reason = receipt.get("reason") or receipt.get("error") or (
                "Formal runner has not started" if arm.status == "NOT_STARTED" else "No complete E200 receipt")
            if not isinstance(reason, str):
                reason = json.dumps(reason, ensure_ascii=False, sort_keys=True)
        status[arm.name] = {**base, "missing_reason": reason}
    return status


def markdown(path, status, primary):
    lines = ["# Phase 3 · Seed42 H200 VAL", "",
             "| Arm | Role / mode | Span | Box AP50–95 | Mask AP50–95 | Six-class Mask AP | Support-weighted Mask AP |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    metrics = ("native_box_ap50_95", "native_mask_ap50_95", "macro6_without_tip_curl_mask_ap50_95",
               "support_weighted_mask_ap50_95")
    for row in primary:
        if row["job"] == PRIMARY:
            numbers = [f"{100*row[key]:.2f}%" if key in row else "—" for key in metrics]
            lines.append("| " + " | ".join([row["arm"].upper(), "MASTER Standard", row["span"], *numbers]) + " |")
    reasons = [f"- {arm.upper()} {info['status']} · {info['missing_reason']}"
               for arm, info in status.items() if info["missing_reason"]]
    if reasons:
        lines.extend(["", *reasons])
    lines.extend(["", p2.NOTE, "", "Comparisons describe one seed and the frozen VAL population."])
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def report(phase3, phase2, output, *, c5=None, admission_path=None, verify=False, figures=True):
    accepted, old, old_starts = read_phase2(phase2.resolve(strict=True))
    phase3, c5 = phase3.resolve(strict=True), (c5 or phase3).resolve()
    main_admission = phase3 / "C5_ADMISSION.json"
    admission_path = admission_path or (main_admission if main_admission.is_file() else c5 / "C5_ADMISSION.json")
    admission = json.loads(admission_path.read_bytes()) if admission_path.is_file() else None
    new_arms = [read_phase3_arm(base, arm, verify, admission) for base, arm in ((phase3, "j0"), (c5, "c5"))]
    require(not (admission and admission["status"] == "HOLD" and new_arms[1].steps),
            "A held C5 admission conflicts with recorded TRAIN updates")
    validate_restore_context(new_arms, accepted, old_starts, old["val_overall_by_epoch"])
    status = status_map(new_arms)
    completed = [arm for arm in new_arms if arm.status == "COMPLETE"]
    incomplete = [arm for arm in new_arms if arm.status != "COMPLETE"]
    paths = (("overall", "val_overall_by_epoch"), ("classes", "val_per_class_by_epoch"),
             ("sizes", "val_size_recall_by_epoch"))
    known = {kind: old[leaf] + p2.measured_rows(completed, kind) for kind, leaf in paths}
    unpromoted = {kind: p2.measured_rows(incomplete, kind) for kind, _ in paths}
    late = {kind: window(known[kind], key) for kind, key in (("overall", KEYS), ("classes", CLASS_KEYS))}
    late["sizes"] = p2.windows(known["sizes"], SIZE_KEYS, ("gt", "mask_tp", "mask_fn", "mask_recall"))
    last = {kind: [row for row in rows if row["epoch"] == p2.EPOCHS] for kind, rows in known.items()}
    endpoints = old["val_best_and_last"] + p2.endpoints(completed)
    train_epochs = p2.training_tables(new_arms)[0]
    compare = [{"span": label, **row} for label, values in (("E200_LAST", last), ("E175_E200_MEAN", late))
               for row in contrasts(values["overall"], status)]
    class_compare = [{"span": label, **row} for label, values in (("E200_LAST", last), ("E175_E200_MEAN", late))
                     for row in contrasts(values["classes"], status, per_class=True)]
    primary = arm_jobs(status, last["overall"], "E200_LAST") + arm_jobs(status, late["overall"], "E175_E200_MEAN")
    new_steps = step_rows(new_arms)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        *[(leaf, known[kind]) for kind, leaf in paths],
        *[(f"partial_{leaf}", unpromoted[kind]) for kind, leaf in paths],
        ("val_endpoints_and_late_with_availability", primary), ("val_best_and_last", endpoints),
        ("val_per_class_e175_e200_mean", late["classes"]), ("val_size_recall_e175_e200_mean", late["sizes"]),
        ("val_contrasts", compare), ("val_class_contrasts", class_compare),
        ("train_by_epoch", old["training_by_epoch"] + train_epochs), ("phase3_training_steps", new_steps),
    ):
        p2.csv_rows(output / f"{name}.csv", rows)
    write_json_exclusive(output / "summary.json", {
        "schema": "PCSS_PHASE3_PAIR_ABLATION_REPORT_V1",
        "status": "COMPLETE" if len(completed) == len(new_arms) else "PARTIAL",
        "source_phase2_acceptance_sha256": P2_ACCEPTANCE_SHA,
        "phase3_val_receipts": sum(row["val_passes"] for k, row in status.items() if k in ("j0", "c5")),
        "phase2_val_receipts_reused": sum(status[k]["val_passes"] for k in CONTROL_ARMS),
        "arm_status": status, "c5_admission": admission,
        "c5_admission_sha256": sha256(admission_path) if admission else None,
        "val_files_sha256": accepted["val_files_sha256"], "evaluator_sha256": accepted["evaluator_sha256"],
        "verify_checkpoint_binaries": verify,
        "primary_master_standard": [row for row in primary if row["job"] == PRIMARY],
        "comparison_notes": p2.NOTE,
    })
    markdown(output / "REPORT.md", status, primary)
    if figures:
        from .report_figures import render
        render(output, known["overall"], unpromoted["overall"], late["overall"], class_compare, known["sizes"], new_steps)
    with (output / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        for path in sorted(p for p in output.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
            stream.write(f"{sha256(path)}  {path.name}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3-run", type=Path, required=True)
    parser.add_argument("--c5-run", type=Path)
    parser.add_argument("--c5-admission", type=Path)
    parser.add_argument("--phase2-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-checkpoints", action="store_true")
    parser.add_argument("--skip-figures", action="store_true", help="For machine-only local report verification")
    args = parser.parse_args()
    report(args.phase3_run, args.phase2_results, args.output, c5=args.c5_run, admission_path=args.c5_admission,
           verify=args.verify_checkpoints, figures=not args.skip_figures)


if __name__ == "__main__":
    main()
