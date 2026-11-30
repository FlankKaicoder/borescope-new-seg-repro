"""Compare sealed J1-H200 and PCSS VAL receipts, with TRAIN diagnostics from their logs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .early_compare import (
    AP_FIELDS, ARMS, ARM_NAMES, CLASS_METRICS, OVERALL_METRICS, PAIRS, PLOT_LABELS,
    deltas, read_pass, write_csv,
)
from .j1_console_ap50 import parse_row
from .pilot_report import AP_CLASS, AUX_CLASSES, CLASSES, COUNTS, JOBS, LOSS_KEYS, PR, ROLES, is_sha


VAL_FILES_SHA256 = "50e4561534750edc5f1d739c4c8c24591edb6e75a9d70f8d1a640e2bd139c467"
TIP_ID = CLASSES.index("Tip curl")
PROPORTIONS = (*AP_FIELDS, *PR)
FIXED_RATES = tuple(f"{kind}_fixed_{rate}" for kind in ("box", "mask") for rate in ("precision", "recall"))
TRAIN_DOMAINS = ("joint", "native", "backbone", "neck", "neck16", "proto_cv2", "decoder")
SHARED_TRAIN_IDENTITY = ("step", "epoch", "batch_index", "images", "lr", "native_batch_sha256",
                         "matching_sha256", "trace_sha256", "n_replay_sha256")
PCSS_TRAIN_IDENTITY = ("step", "roi_target_sha256", "selected_class_exposures", "class_exposures")
COLORS = dict(zip(ARMS, ("#45576b", "#007c91", "#b64732"), strict=True))
HELD_AN = {
    "schema": "PCSS_V04_H200_CONTINUATION_STOP_V1", "status": "HOLD_NONFINITE_YOLO", "arm": "pilot_an",
    "last_checkpoint_epoch": 170, "last_checkpoint_step": 3570, "last_executed_update": 3571, "failed_update": 3572,
    "committed_updates_since_e50": 2521, "completed_val": 96,
}


def read_json(path):
    return json.loads(path.read_bytes())


def _index_j1(roots, expected):
    receipts, console, sources = {}, {}, []
    for root in dict.fromkeys(roots):
        provenance = root / "provenance.json"
        if not provenance.is_file():
            continue
        val = read_json(provenance)["validation"]["receipts"]
        for receipt in val:
            name = receipt["artifact"]["file"]
            if name not in expected:
                continue
            if name in receipts:
                require(receipts[name][1]["artifact"] == receipt["artifact"], f"J1 archive conflict: {name}")
            path = root / name
            if path.is_file():
                receipts[name] = path, receipt
        ap50_path = root / "console_ap50.json"
        if ap50_path.is_file():
            for name, block in read_json(ap50_path)["records"].items():
                if name not in expected:
                    continue
                require(name not in console or console[name] == block, f"J1 console archive conflict: {name}")
                console[name] = block
        sources.append({"receipt_index_sha256": sha256(provenance),
                        "console_ap50_sha256": sha256(ap50_path) if ap50_path.is_file() else None})
    require(set(receipts) == expected, f"Missing verified J1 summaries: {sorted(expected - set(receipts))}")
    return receipts, console, sources


def _fixed_rates(row):
    for kind in ("box", "mask"):
        tp, fp, fn = (row[f"{kind}_{count}"] for count in ("tp", "fp", "fn"))
        row[f"{kind}_fixed_precision"] = tp / (tp + fp) if tp + fp else None
        row[f"{kind}_fixed_recall"] = tp / (tp + fn) if tp + fn else None


def _class_precision_recall(class_rows, saved, block):
    printed = block.get("provenance", {}).get("printed_metric_rows", []) if block is not None else []
    console_rows = [parse_row(line) for line in printed[1:]]
    require(not console_rows or len(console_rows) == len(class_rows), "Incomplete J1 per-class console block")
    for index, (row, original) in enumerate(zip(class_rows, saved, strict=True)):
        if console_rows:
            name, _, support, console_metrics = console_rows[index]
            require((name, support) == (row["class"], row["support"]), "J1 console class order or support differs")
        else:
            console_metrics = {}
        for metric in PR:
            value, source = original.get(metric), "structured_full_precision"
            if value is None:
                value = float(console_metrics[metric]) if metric in console_metrics else None
                source = "native_console_3sigfigs" if value is not None else "unrecorded"
            require(value is None or math.isfinite(value) and 0 <= value <= 1, "Invalid per-class native P/R")
            row[metric], row[f"{metric}_source"] = value, source
        _fixed_rates(row)


def _precision_bound(value, source):
    if not value or source != "native_console_3sigfigs":
        return 0.
    return .5 * 10 ** (math.floor(math.log10(value)) - 2)


def _trend(base, after, name):
    a, b = base[name], after[name]
    if a is None or b is None:
        return "unrecorded"
    tolerance = _precision_bound(a, base.get(f"{name}_source")) + _precision_bound(b, after.get(f"{name}_source"))
    delta = b - a
    if abs(delta) <= tolerance:
        return "unresolved_at_display_precision" if tolerance else "equal"
    return "higher" if delta > 0 else "lower"


def _macro(values):
    return mean(values) if all(value is not None for value in values) else None


def _tip_sensitivity(classes):
    tip = classes[TIP_ID]
    sensitivity = {key: tip[key] for key in ("arm", "epoch", "step", "job", "role", "mode", "support", *COUNTS)}
    for name in AP_CLASS:
        sensitivity[f"tip_curl_{name}"] = tip[name]
        sensitivity[f"macro7_{name}"] = _macro([row[name] for row in classes])
        sensitivity[f"macro6_without_tip_curl_{name}"] = _macro([row[name] for row in classes if row["class_id"] != TIP_ID])
        sensitivity[f"{name}_source"] = tip.get(f"{name}_source", "structured_full_precision")
    return sensitivity


def analyze_val(j1_roots, pilot, continuation, last_epoch, *, arms=ARMS):
    epochs = tuple(range(5, last_epoch + 1, 5))
    names = {f"validation_{epoch:03d}_{job}.json" for epoch in epochs for job in JOBS}
    historical, console, sources = _index_j1(j1_roots, names)
    overall, classes, tip = {}, {}, {}
    configurations, supports = {}, set()
    for epoch in epochs:
        for job in JOBS:
            name = f"validation_{epoch:03d}_{job}.json"
            for arm in arms:
                archive = pilot if epoch <= 50 else continuation
                path = historical[name][0] if arm == "j1_h200" else archive / arm / "val" / name
                block = console.get(name) if arm == "j1_h200" else None
                row, class_rows = read_pass(path, arm, epoch, job, block)
                if arm == "j1_h200":
                    _, receipt = historical[name]
                    require(path.stat().st_size == receipt["artifact"]["bytes"]
                            and row["source_sha256"] == receipt["artifact"]["sha256"]
                            and all(row[field] == receipt["binding"][field] for field in (
                                "checkpoint_sha256", "evaluation_state_sha256", "evaluator_sha256")),
                            f"Historical J1 summary differs from verified journal: {path}")
                    row["val_files_sha256"] = VAL_FILES_SHA256
                    row["val_files_sha256_source"] = "frozen_protocol_parity"
                else:
                    require(row["val_files_sha256"] == VAL_FILES_SHA256, f"PCSS frozen VAL hash differs: {path}")
                original = read_json(path)["evaluation"]
                config = original["configuration"]
                require(configurations.setdefault(job, config) == config, f"VAL configuration differs: {path}")
                phase = "E5–E50" if epoch <= 50 else f"E55–E{last_epoch}"
                row["phase"] = phase
                _fixed_rates(row)
                _class_precision_recall(class_rows, original["per_class"], block)
                for class_row in class_rows:
                    class_row["phase"] = phase
                key = (epoch, job, arm)
                overall[key], classes[key], tip[key] = row, class_rows, _tip_sensitivity(class_rows)
                supports.add(tuple(item["support"] for item in class_rows))
    require(len(supports) == 1, "VAL seven-class support differs across receipts")
    support = dict(zip(CLASSES, supports.pop(), strict=True))
    summary = {"evaluated_epochs": list(epochs), "overall_rows": len(overall), "per_class_rows": len(overall) * len(CLASSES),
               "val_files_sha256": VAL_FILES_SHA256, "val_class_support": support, "historical_j1_sources": sources,
               "ap50_source_counts": {arm: {metric: dict(Counter(row[f"{metric}_source"] for row in overall.values()
                   if row["arm"] == arm)) for metric in ("box_map50", "mask_map50")} for arm in arms},
               "evaluator_sha256": {arm: sorted({row["evaluator_sha256"] for row in overall.values() if row["arm"] == arm}) for arm in arms},
               "audit_calls": {"models": 0, "training": 0, "VAL": 0, "TEST": 0}}
    return overall, classes, tip, summary


def _compare(overall, classes, tip, *, paired_arms=PAIRS):
    pairs, class_pairs = [], []
    macro_fields = tuple(f"{domain}_{metric}" for domain in ("macro7", "macro6_without_tip_curl") for metric in AP_CLASS)
    for epoch, job in dict.fromkeys((epoch, job) for epoch, job, _ in overall):
        for after, base in paired_arms:
            a, b = overall[epoch, job, base], overall[epoch, job, after]
            t_a, t_b = tip[epoch, job, base], tip[epoch, job, after]
            common = {"epoch": epoch, "job": job, "phase": a["phase"], "arm": after, "reference_arm": base}
            macro_deltas = {f"{key}_delta_pp": 100 * (t_b[key] - t_a[key]) if None not in (t_a[key], t_b[key]) else None
                            for key in macro_fields}
            pairs.append({**common, **deltas(a, b, (*OVERALL_METRICS, *FIXED_RATES)), **macro_deltas,
                          **{f"{key}_direction": _trend(a, b, key) for key in AP_FIELDS}})
            for base_row, after_row in zip(classes[epoch, job, base], classes[epoch, job, after], strict=True):
                class_pairs.append({**common, **{k: base_row[k] for k in ("class_id", "class", "support")},
                                    **deltas(base_row, after_row, (*CLASS_METRICS, *PR, *FIXED_RATES))})
    return pairs, class_pairs


def _endpoints(overall, classes, last_epoch, *, arms=ARMS, common_window=False):
    endpoints, endpoint_classes, peaks = [], [], []
    last_label = f"E{last_epoch}_COMMON_ENDPOINT" if common_window else f"E{last_epoch}_LAST"
    best_label = "BEST_STANDARD_FITNESS_WITHIN_COMMON_WINDOW" if common_window else "BEST_STANDARD_FITNESS"
    for arm in arms:
        for role in ROLES:
            standard = [r for r in overall.values() if r["arm"] == arm and r["job"] == f"{role}_STANDARD"]
            best = max(standard, key=lambda r: (r["box_map50_95"] + r["mask_map50_95"], r["epoch"]))
            for label, epoch in ((last_label, last_epoch), (best_label, best["epoch"])):
                fitness = overall[epoch, f"{role}_STANDARD", arm]
                for mode in ("STANDARD", "FIXED"):
                    key = (epoch, f"{role}_{mode}", arm)
                    endpoints.append({"endpoint": label, "window_last_epoch": last_epoch, "role_standard_box_plus_mask_ap50_95":
                                      fitness["box_map50_95"] + fitness["mask_map50_95"], **overall[key]})
                    endpoint_classes.extend({"endpoint": label, "window_last_epoch": last_epoch, **r} for r in classes[key])
        for job in JOBS:
            for metric in AP_FIELDS:
                records = [row for row in overall.values() if row["arm"] == arm and row["job"] == job]
                measured = [row for row in records if row[metric] is not None]
                peak = max(measured, key=lambda row: (row[metric], row["epoch"])) if measured else None
                peaks.append({"arm": arm, "job": job, "metric": metric, "recorded_points": len(measured),
                              "scheduled_points": len(records), "epoch": peak["epoch"] if peak else None,
                              "value": peak[metric] if peak else None,
                              "source": peak.get(f"{metric}_source", "structured_full_precision") if peak else "unrecorded"})
    return endpoints, endpoint_classes, peaks


def _j1_training(j1_roots, last_epoch, fields):
    for root in reversed(j1_roots):
        path = root / "training_steps.jsonl"
        if not path.is_file():
            continue
        recorded = read_json(root / "provenance.json")["training"]["training_steps_sha256"]
        require(sha256(path) == recorded, "J1 TRAIN projection differs from its journal receipt")
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream][:last_epoch * 21]
        require([row["step"] for row in rows] == list(range(1, last_epoch * 21 + 1)), "J1 accepted TRAIN positions differ")
        output = []
        for epoch in range(1, last_epoch + 1):
            steps = rows[(epoch - 1) * 21:epoch * 21]
            require(all(row["epoch"] == epoch for row in steps), "J1 TRAIN epoch differs")
            report = dict.fromkeys(fields)
            report.update({"arm": "j1_h200", "epoch": epoch, "phase": "E1–E50" if epoch <= 50 else f"E51–E{last_epoch}",
                           "steps": len(steps), "amp_skips": sum(row["amp_skips"] for row in steps),
                           "lr_first_weight": steps[0]["lr"][0], "lr_last_weight": steps[-1]["lr"][0],
                           "clipped_steps": sum(row["gradient_norm"] > 10 for row in steps),
                           "preclip_joint_mean": mean(row["gradient_norm"] for row in steps)})
            report.update({f"{field}_mean": mean(row[field] for row in steps) for field in ("loss", "yolo_loss", "supcon_loss")})
            report["main_loss_mean"] = mean(row["yolo_loss"] + 8 * row["supcon_loss"] for row in steps)
            for domain in ("backbone", "neck"):
                gradients = [row.get("joint_gradient_domains_preclip", {}).get(domain) for row in steps]
                report[f"preclip_{domain}_mean"] = _macro(gradients)
            output.append(report)
        return output, {"steps_sha256": recorded}, rows
    return [], {"steps_sha256": None}, []


def _held_an_inputs(arm_root):
    path = arm_root / "HOLD_E171_RECEIPT.json"
    receipt = read_json(path)
    require(all(receipt.get(key) == expected for key, expected in HELD_AN.items()),
            "Pilot-AN numerical HOLD does not match the sealed recovery boundary")
    require(all(is_sha(receipt.get(key)) for key in ("steps_sha256", "epochs_sha256", "recovery_hold_sha256",
                                                   "worker_recovery_log_sha256")), "Pilot-AN HOLD lacks source SHA identities")
    logs = {}
    for name in ("steps", "epochs"):
        log_path = arm_root / f"{name}.jsonl"
        require(sha256(log_path) == receipt[f"{name}_sha256"], f"Pilot-AN HOLD does not bind its {name} journal")
        with log_path.open(encoding="utf-8") as stream:
            logs[name] = list(map(json.loads, stream))
    steps, epochs = logs["steps"], logs["epochs"]
    require([row["step"] for row in steps] == list(range(1051, HELD_AN["last_executed_update"] + 1))
            and len(steps) == receipt["committed_updates_since_e50"]
            and all(row["ema_updates"] == row["step"] and row["amp_skips"] == 0 for row in steps),
            "Pilot-AN held steps do not reconcile with the last successful update")
    require(steps[-1]["epoch"] == 171 and steps[-1]["batch_index"] == 0
            and [(row["epoch"], row["step"]) for row in epochs] == [(e, e * 21) for e in range(51, 171)],
            "Pilot-AN complete epochs do not end at E170 before its partial E171")
    checkpoint = receipt["last_checkpoint"]
    require(checkpoint == epochs[-1]["checkpoint"] and checkpoint["file"] == "checkpoints/E170.pt"
            and checkpoint["epoch"] == 170 and checkpoint["step"] == 3570 and is_sha(checkpoint["sha256"]),
            "Pilot-AN HOLD does not bind its retained E170 checkpoint receipt")
    completed_val = 0
    for row in epochs:
        epoch = row["epoch"]
        if epoch % 5:
            require("val" not in row, f"Pilot-AN journal has an unscheduled VAL marker at E{epoch}")
            continue
        marker = read_json(arm_root / "val" / f"epoch_{epoch:03d}.json")
        require(marker["epoch"] == epoch and marker["checkpoint_sha256"] == row["checkpoint"]["sha256"]
                and marker["jobs"] == row["val"] and set(marker["jobs"]) == set(JOBS),
                f"Pilot-AN VAL marker does not match its bound epoch journal at E{epoch}")
        completed_val += len(marker["jobs"])
    require(completed_val == receipt["completed_val"], "Pilot-AN HOLD VAL count differs from its journal")
    return steps, {"receipt": receipt, "receipt_sha256": sha256(path), "partial_e171_updates_excluded_from_epoch_means": 1}


def _training_rows(j1_roots, pilot, continuation, last_epoch, *, held_an=False, pcss_arms=ARMS[1:]):
    by_epoch, inputs = [], {}
    shared, pcss = {}, {}
    for arm in pcss_arms:
        rows, inputs[arm] = [], []
        archives = (pilot,) if last_epoch <= 50 else (pilot, continuation)
        for archive in archives:
            arm_root = archive / arm
            if held_an and arm == "pilot_an" and archive == continuation:
                partial, provenance = _held_an_inputs(arm_root)
                rows.extend(partial)
                inputs[arm].append(provenance)
                continue
            done_path, accepted_path = (arm_root / name for name in ("DONE.json", "ACCEPTED.json"))
            done, accepted = read_json(done_path), read_json(accepted_path)
            path = arm_root / "steps.jsonl"
            log_hash = sha256(path)
            require(accepted["status"] == "PASS" and accepted["arm"] == arm
                    and log_hash == done["steps_sha256"] == accepted["steps_sha256"]
                    and accepted["done_sha256"] == sha256(done_path), f"Unbound TRAIN journal: {path}")
            with path.open(encoding="utf-8") as stream:
                rows.extend(map(json.loads, stream))
            inputs[arm].append({"steps_sha256": log_hash, "done_sha256": sha256(done_path),
                                "accepted_sha256": sha256(accepted_path)})
        rows = rows[:last_epoch * 21]
        require([row["step"] for row in rows] == list(range(1, last_epoch * 21 + 1)), f"Noncontiguous TRAIN steps: {arm}")
        shared[arm] = [tuple(row[key] for key in SHARED_TRAIN_IDENTITY) for row in rows]
        pcss[arm] = [tuple(row[key] for key in PCSS_TRAIN_IDENTITY) for row in rows]
        for epoch in range(1, last_epoch + 1):
            steps = rows[(epoch - 1) * 21:epoch * 21]
            require(all(row["epoch"] == epoch for row in steps), f"TRAIN epoch differs: {arm} E{epoch}")
            active = [row for row in steps if row["active_rois"] > 0]
            n_batches = [row for row in steps if row["normal_images"] > 0]
            report = {"arm": arm, "epoch": epoch, "phase": "E1–E50" if epoch <= 50 else f"E51–E{last_epoch}",
                      "steps": len(steps), "active_steps": len(active), "empty_steps": len(steps) - len(active),
                      "active_rois": sum(row["active_rois"] for row in steps), "selected_rois": sum(row["selected_rois"] for row in steps),
                      "normal_images": sum(row["normal_images"] for row in steps), "normal_batches": len(n_batches),
                      "bn_unchanged_normal_batches": sum(row["n_bn_unchanged"] is True for row in n_batches),
                      "amp_skips": sum(row["amp_skips"] for row in steps), "decoder_updates": steps[-1]["decoder_updates"],
                      "ema_updates": steps[-1]["ema_updates"], "lr_first_weight": steps[0]["lr"][0],
                      "lr_last_weight": steps[-1]["lr"][0], "sum_step_seconds": sum(row["seconds"] for row in steps),
                      "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in steps),
                      "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in steps),
                      "clipped_steps": sum(row["preclip"]["joint"] > 10 for row in steps)}
            report.update({f"{field}_mean": mean(row[field] for row in steps) for field in LOSS_KEYS})
            report["main_loss_mean"] = mean(row["yolo_loss"] + 8 * row["supcon_loss"] for row in steps)
            report.update({f"{field}_active_mean": mean(row[field] for row in active) if active else None
                           for field in ("pcss_loss", "pcss_ce", "pcss_dice")})
            report.update({f"{stage}_{domain}_mean": mean(row[stage][domain] for row in steps)
                           for stage in ("preclip", "postclip") for domain in TRAIN_DOMAINS})
            report.update({f"active_{name}": sum(row["class_exposures"][index] for row in steps)
                           for index, name in enumerate(AUX_CLASSES)})
            by_epoch.append(report)
    j1_rows, inputs["j1_h200"], j1_steps = _j1_training(j1_roots, last_epoch, by_epoch[0])
    require(not held_an or len(j1_steps) == HELD_AN["last_checkpoint_step"],
            "HOLD analysis needs the full common J1 TRAIN projection")
    if "pilot_an" in shared:
        require(shared["pilot_a"] == shared["pilot_an"] and pcss["pilot_a"] == pcss["pilot_an"],
                "PCSS arms differ in TRAIN replay, ROI targets or class exposure")
    if j1_steps:
        historical = [tuple(row[key] for key in SHARED_TRAIN_IDENTITY) for row in j1_steps]
        require(historical == shared["pilot_a"], "PCSS TRAIN identity differs from J1-H200's frozen projection")
    inputs["parity"] = {"steps_between_pcss_arms": len(shared.get("pilot_an", [])), "steps_vs_j1": len(j1_steps),
                        "shared_fields": list(SHARED_TRAIN_IDENTITY), "pcss_fields": list(PCSS_TRAIN_IDENTITY),
                        "shared_projection_sha256": digest(shared["pilot_a"]),
                        "pcss_projection_sha256": digest(pcss["pilot_a"]),
                        "j1_normal_scope": "frozen replay reference for PCSS; J1 itself does not execute N"}
    return [*j1_rows, *by_epoch], inputs


def _plot_lines(series, panels, output, *, title, subtitle, last_epoch, columns=None, stop_epoch=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    ncols = columns or (4 if len(panels) > 6 else 3)
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 3.1 * nrows + 1.1), squeeze=False)
    x_ticks = (5, 10, 20, 30, 40, last_epoch) if last_epoch <= 50 else (5, 50, 100, 150, last_epoch)
    for axis, (key, label, rate) in zip(axes.flat, panels):
        values = [row[key] for group in series.values() for row in group if row.get(key) is not None]
        for arm, group in series.items():
            y = [row.get(key) if row.get(key) is not None else math.nan for row in group]
            rounded = any(row.get(f"{key}_source") == "native_console_3sigfigs" for row in group)
            axis.plot([row["epoch"] for row in group], y, color=COLORS[arm], lw=1.65,
                      ls="--" if rounded else "-", marker="o" if len(group) <= 40 else None, ms=2.5)
        if last_epoch > 50:
            axis.axvline(50, color="#9ba6b0", lw=1, ls=":", zorder=0)
        if stop_epoch is not None:
            axis.axvline(stop_epoch, color=COLORS['pilot_an'], lw=1, ls=':', zorder=0)
        axis.set(xticks=sorted({tick for tick in x_ticks if tick <= last_epoch}), xlim=(1, last_epoch + 2))
        axis.set_title(label, loc="left", fontsize=11, weight="bold")
        axis.set_ylim(bottom=0)
        if rate:
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        if key in ("box_fp", "mask_fp") and max(values, default=0) >= 1000:
            axis.set_yscale("symlog", linthresh=10)
            axis.set_title(f"{label} (log above 10)", loc="left", fontsize=11, weight="bold")
        else:
            axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e2e7ea", linewidth=.8)
        axis.tick_params(labelsize=9)
    for axis in list(axes.flat)[len(panels):]:
        axis.set_axis_off()
    fig.text(.061, .958, title, ha="left", fontsize=21, weight="bold", color="#1a2c3c")
    fig.text(.062, .923, subtitle, ha="left", fontsize=10, color="#45576b")
    fig.legend(handles=[Line2D([0], [0], color=COLORS[arm], lw=2, label=ARM_NAMES[arm]) for arm in series],
               loc="upper right", bbox_to_anchor=(.963, .965), frameon=False, ncol=len(series), fontsize=10)
    fig.subplots_adjust(left=.063, right=.965, top=.87, bottom=.075, hspace=.56, wspace=.34)
    caption = "Epoch. Dotted vertical line marks E50." if last_epoch > 50 else "Epoch"
    if stop_epoch is not None:
        caption = f"Epoch. Gray marks E50. Red marks the last completed Pilot-AN VAL at E{stop_epoch}."
    fig.text(.062, .025, caption, fontsize=10, color="#45576b")
    fig.savefig(output, dpi=155)
    plt.close(fig)


def _plot_training(training, path, last_epoch, stop_epoch=None):
    panels = [("yolo_loss_mean", "YOLO loss", False), ("supcon_loss_mean", "SupCon loss", False),
              ("main_loss_mean", "YOLO + 8 × SupCon", False), ("pcss_loss_active_mean", "PCSS loss", False),
              ("pcss_ce_active_mean", "PCSS cross-entropy", False), ("pcss_dice_active_mean", "PCSS Dice loss", False)]
    train_arms = sorted({row["arm"] for row in training})
    _plot_lines({arm: [row for row in training if row["arm"] == arm] for arm in train_arms}, panels,
                path, title="TRAIN loss trajectories", subtitle=
                "Epoch means. PCSS loss, CE and Dice show the Pilot arms on batches with active ROI supervision.",
                last_epoch=last_epoch, stop_epoch=stop_epoch)


def _plots(overall, classes, training, output, last_epoch):
    rows = list(overall.values())
    panels = [(key, PLOT_LABELS[key], key not in COUNTS) for key in OVERALL_METRICS]
    for job in JOBS:
        role, mode = job.split("_")
        subtitle = "VAL, 154 images, 296 GT. P/R is native. Counts use confidence ≥0.25 and match IoU ≥0.50."
        qualifier = "Dashed J1 AP50 shows three significant digits. Gaps mark unrecorded values."
        _plot_lines({arm: [row for row in rows if row["job"] == job and row["arm"] == arm] for arm in ARMS}, panels,
                    output / f"curves_{job.lower()}.png", title=f"{role} {mode.title()} · E5–E{last_epoch}",
                    subtitle=f"{subtitle} {qualifier}", last_epoch=last_epoch)
    per_arm = {arm: defaultdict(dict) for arm in ARMS}
    for (epoch, job, arm), records in classes.items():
        if job != "MASTER_STANDARD":
            continue
        per_arm[arm][epoch] = {"epoch": epoch, **{f"c{row['class_id']}": row["mask_ap50_95"] for row in records},
                               "macro6": mean(row["mask_ap50_95"] for row in records if row["class_id"] != TIP_ID)}
    support = next(iter(classes.values()))
    panels = [(f"c{index}", f"{name} (n={support[index]['support']})", True) for index, name in enumerate(CLASSES)]
    panels.append(("macro6", "Macro mean without Tip curl", True))
    _plot_lines({arm: list(records.values()) for arm, records in per_arm.items()}, panels,
                output / "mask_ap50_95_by_class_master_standard.png", title="Mask AP50–95 by class | MASTER Standard",
                subtitle="Tip curl is present in the native seven-class evaluation. The six-class panel is a sensitivity calculation.",
                last_epoch=last_epoch)
    _plot_training(training, output / "training_losses.png", last_epoch)


def _j1_and_a_h200(j1_roots, pilot, continuation):
    arms = ARMS[:2]
    overall, classes, tip, summary = analyze_val(j1_roots, pilot, continuation, 200, arms=arms)
    endpoints, endpoint_classes, _ = _endpoints(overall, classes, 200, arms=arms)
    accept = read_json(continuation / "pilot_a" / "ACCEPTED.json")
    for row in endpoints:
        if row["arm"] == "pilot_a" and row["endpoint"] == "BEST_STANDARD_FITNESS":
            require(row["epoch"] == accept["best"][row["role"]]["epoch"], "A Best differs from its full-horizon acceptance")
    pairs, _ = _compare(overall, classes, tip, paired_arms=(("pilot_a", "j1_h200"),))
    return summary, (
        ("j1_and_a_best_and_last_e200", endpoints),
        ("j1_and_a_best_and_last_per_class_e200", endpoint_classes),
        ("j1_and_a_e175_e200_metrics", [row for row in overall.values() if row["epoch"] > 170]),
        ("j1_and_a_e175_e200_deltas", [row for row in pairs if row["epoch"] > 170]),
    )


def write_continuation_tables(output, rows, last_epoch):
    indexed = {(int(row['epoch']), row['job'], row['arm']): row for row in rows}
    summary = []
    for epoch in range(55, last_epoch + 1, 5):
        for job in JOBS:
            role, mode = job.split('_')
            for arm in ARMS:
                row = indexed.get((epoch, job, arm))
                if row is None:
                    require(arm == 'pilot_an' and epoch > HELD_AN['last_checkpoint_epoch'],
                            'An available scheduled VAL result is missing from the continuation table')
                    row = {'epoch': epoch, 'step': 21 * epoch, 'job': job, 'arm': arm, 'role': role,
                           'mode': mode, 'phase': 'E55–E200', 'evaluation_status': HELD_AN['status']}
                else:
                    row = {**row, 'evaluation_status': 'RECORDED'}
                summary.append(row)
    write_csv(output / 'e55_e200_validation_summary.csv', summary)
    if last_epoch == 200:
        write_csv(output / 'e200_three_arm_status.csv', [row for row in summary if int(row['epoch']) == 200])


def plot_available_ap(output, rows):
    series = {arm: sorted((row for row in rows if row['job'] == 'MASTER_STANDARD' and row['arm'] == arm),
                          key=lambda row: row['epoch']) for arm in ARMS}
    _plot_lines(series, [(key, PLOT_LABELS[key], True) for key in AP_FIELDS],
                output / 'master_standard_available_ap.png', title='MASTER Standard VAL · through E200',
                subtitle='Dashed J1 AP50 uses the original console precision. Pilot-AN has recorded values through E170.',
                last_epoch=200, columns=2, stop_epoch=HELD_AN['last_checkpoint_epoch'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--j1", required=True, type=Path, help="Verified J1 wrappers, provenance, and optional console AP50")
    parser.add_argument("--j1-early", type=Path, help="If separate, the verified E5–E50 J1 archive")
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--continuation", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--last-epoch", type=int, choices=range(5, 201, 5))
    parser.add_argument("--held-an", action="store_true", help="Analyze the sealed AN numerical HOLD at the common E170 endpoint")
    args = parser.parse_args()
    if args.held_an and args.last_epoch not in (None, HELD_AN["last_checkpoint_epoch"]):
        parser.error("--held-an uses the E170 common endpoint")
    last_epoch = args.last_epoch or (HELD_AN["last_checkpoint_epoch"] if args.held_an else 200)
    if last_epoch > 50 and args.continuation is None:
        parser.error("--continuation is required beyond E50")
    roots = (args.j1_early, args.j1) if args.j1_early is not None else (args.j1,)
    training, train_sources = _training_rows(roots, args.pilot, args.continuation, last_epoch, held_an=args.held_an)
    overall, classes, tip, summary = analyze_val(roots, args.pilot, args.continuation, last_epoch)
    pairs, class_pairs = _compare(overall, classes, tip)
    endpoints, endpoint_classes, peaks = _endpoints(overall, classes, last_epoch, common_window=args.held_an)
    extra_tables = ()
    if args.held_an:
        full_summary, extra_tables = _j1_and_a_h200(roots, args.pilot, args.continuation)
        through_e200, e200_train_sources = _training_rows(roots, args.pilot, args.continuation, 200,
                                                         pcss_arms=('pilot_a',))
        extra_tables += (('training_by_epoch_e171_e200_j1_and_a', [row for row in through_e200 if row['epoch'] > 170]),)
        summary.update({"common_last_epoch": last_epoch, "full_h200_arms": ["j1_h200", "pilot_a"],
                        "pilot_an_status": HELD_AN["status"], "pilot_an_last_executed_update": HELD_AN["last_executed_update"],
                        "pilot_an_failed_update": HELD_AN["failed_update"], "j1_and_a_h200": full_summary,
                        "j1_and_a_train_sources": e200_train_sources})
    args.output.mkdir(parents=True, exist_ok=False)
    units = {"ap_and_precision_recall": "fraction_0_to_1", "paired_proportion_difference": "percentage_points",
             "paired_count_difference": "count", "relative_difference": "percent_undefined_at_zero",
             "fixed_counts": "confidence_at_least_0.25_and_match_IoU_at_least_0.50",
             "class_sensitivity": "nonweighted_mean_of_existing_class_AP; no reevaluation",
             "missing": "blank_with_unrecorded_AP50_source_when_applicable"}
    write_json_exclusive(args.output / "data_checks.json", {**summary, "train_sources": train_sources, "units": units})
    for name, rows in (("normalized_metrics", list(overall.values())), ("normalized_per_class", [r for group in classes.values() for r in group]),
                       ("pairwise_deltas", pairs), ("pairwise_per_class_deltas", class_pairs), ("best_and_last", endpoints),
                       ("best_and_last_per_class", endpoint_classes), ("metric_peaks", peaks), ("tip_curl_sensitivity", list(tip.values())),
                       ("training_by_epoch", training), *extra_tables):
        write_csv(args.output / f"{name}.csv", rows)
    if last_epoch >= 55:
        late = dict(extra_tables).get('j1_and_a_e175_e200_metrics', [])
        available = [*overall.values(), *late]
        write_continuation_tables(args.output, available, 200 if args.held_an else last_epoch)
        if args.held_an:
            plot_available_ap(args.output, available)
            _plot_training([*through_e200, *(row for row in training if row['arm'] == 'pilot_an')],
                           args.output / 'training_losses_available.png', 200, HELD_AN['last_checkpoint_epoch'])
    _plots(overall, classes, training, args.output, last_epoch)


if __name__ == "__main__":
    main()
