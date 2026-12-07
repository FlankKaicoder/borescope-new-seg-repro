"""Figures for Phase 2's authenticated VAL and TRAIN aggregates."""
from collections import defaultdict
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .report import ARMS, AREA_BANDS, CONTRASTS, EPOCHS, pilot


COLORS = dict(zip(ARMS, ("#374151", "#0072b2", "#009663", "#d05c01", "#994f8e"), strict=True))
PRIMARY = "MASTER_STANDARD"


def finish(fig, output, name):
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.24)
    ax.set_axisbelow(True)


def arm_label(arm):
    return f"{arm.upper()} {ARMS[arm]}"


def progress(output, overall):
    fig, axes = plt.subplots(2, 4, figsize=(14.3, 6.8), sharex=True, layout="constrained")
    for column, job in enumerate(pilot.JOBS):
        for row, domain in enumerate(("box", "mask")):
            ax = axes[row, column]
            key = f"native_{domain}_ap50_95"
            for arm in ARMS:
                subset = [r for r in overall if r["arm"] == arm and r["job"] == job]
                if subset:
                    ax.plot([r["epoch"] for r in subset], [100 * r[key] for r in subset],
                            color=COLORS[arm], linewidth=1.45, label=arm_label(arm))
            style(ax)
            ax.set(xlim=(5, EPOCHS), xticks=(5, 50, 100, 150, 200))
            if row == 0:
                ax.set_title(job.replace("_", " · ").title())
            if column == 0:
                ax.set_ylabel(f"{domain.title()} AP50–95 (%)")
            if row == 1:
                ax.set_xlabel("Epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(5, len(handles)), frameon=False)
    finish(fig, output, "val_ap_progress")


def endpoint_plot(output, overall, late):
    metrics = (
        ("macro7_mask_ap50_95", "Seven-class macro"),
        ("macro6_without_tip_curl_mask_ap50_95", "Six classes excluding Tip curl"),
        ("support_weighted_mask_ap50_95", "Support-weighted"),
        ("burn_mask_ap50_95", "Burn"),
        ("corrosion_mask_ap50_95", "Corrosion"),
    )
    fig, axes = plt.subplots(1, len(metrics), figsize=(14.6, 4.8), layout="constrained")
    last = {r["arm"]: r for r in overall if r["epoch"] == EPOCHS and r["job"] == PRIMARY}
    means = {r["arm"]: r for r in late if r["job"] == PRIMARY}
    for ax, (key, title) in zip(axes, metrics, strict=True):
        for i, arm in enumerate(last):
            ax.scatter(i - .13, 100 * last[arm][key], color=COLORS[arm], s=38, zorder=3,
                       label="E200" if i == 0 else None)
            ax.scatter(i + .13, 100 * means[arm][key], color=COLORS[arm], facecolors="none", s=38, marker="s",
                       zorder=3, label="E175–E200 mean" if i == 0 else None)
            ax.plot([i - .13, i + .13], [100 * last[arm][key], 100 * means[arm][key]], color=COLORS[arm], alpha=.48)
        style(ax)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(last)), [s.upper() for s in last])
        values = [100 * rows[arm][key] for rows in (last, means) for arm in last]
        low, high = min(values), max(values)
        center, half = (low + high) / 2, max(2., .56 * (high - low))
        ax.set_ylim(max(0, center - half), min(100, center + half))
    axes[0].set_ylabel("Mask AP50–95 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("MASTER Standard | frozen VAL", fontsize=13)
    finish(fig, output, "val_primary_endpoints")


def class_deltas(output, rows):
    contrasts = [pair for pair in CONTRASTS if any((r["arm"], r["reference_arm"]) == pair for r in rows)]
    if not contrasts:
        return
    fig, axes = plt.subplots(1, len(contrasts), squeeze=False, sharey=True,
                            figsize=(max(7, len(contrasts) * 2.9), 5.4), layout="constrained")
    lookup = {(r["arm"], r["reference_arm"], r["span"], r["class"]): r["native_mask_ap50_95_delta_pp"]
              for r in rows if r["job"] == PRIMARY}
    all_values = list(lookup.values())
    limit = max(1, max(abs(v) for v in all_values) * 1.12)
    y = list(range(len(pilot.CLASSES)))
    for ax, (arm, ref) in zip(axes[0], contrasts, strict=True):
        for offset, span, marker, label in ((-.12, "E200_LAST", "o", "E200"),
                                            (.12, "E175_E200_MEAN", "s", "E175–E200 mean")):
            values = [lookup[arm, ref, span, cls] for cls in pilot.CLASSES]
            ax.scatter(values, [i + offset for i in y], marker=marker, color=COLORS[arm], label=label, s=30, zorder=3)
        style(ax)
        ax.axvline(0, color="#666666", linewidth=.9)
        ax.set_title(f"{arm.upper()} − {ref.upper()}")
        ax.set(xlim=(-limit, limit), xlabel="Difference (pp)")
        ax.set_yticks(y, pilot.CLASSES)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Class Mask AP50–95 | MASTER Standard", fontsize=13)
    finish(fig, output, "val_class_mask_deltas")


def size_plot(output, rows):
    selection = {(row["arm"], row["class"], row["size_bin"]): row
                 for row in rows if row["epoch"] == EPOCHS and row["job"] == PRIMARY}
    classes = ("Overall", "Burn", "corrosion")
    fig, axes = plt.subplots(1, len(classes), sharey=True, figsize=(10.1, 4.3), layout="constrained")
    for ax, cls in zip(axes, classes, strict=True):
        for arm in ARMS:
            if (arm, cls, AREA_BANDS[0]) not in selection:
                continue
            values = [selection[arm, cls, size]["mask_recall"] for size in AREA_BANDS]
            ax.plot(range(len(values)), [100 * v if v is not None else math.nan for v in values],
                    marker="o", color=COLORS[arm], label=arm_label(arm), linewidth=1.35, markersize=4)
        style(ax)
        example = next(arm for arm in ARMS if (arm, cls, AREA_BANDS[0]) in selection)
        ax.set_xticks(range(len(AREA_BANDS)), [f"{size.title()}\nn={selection[example, cls, size]['gt']}" for size in AREA_BANDS])
        ax.set(ylim=(0, 100), title=cls.title())
    axes[0].set_ylabel("Fixed-count mask recall (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(5, len(handles)), frameon=False)
    fig.suptitle("E200 MASTER Standard | confidence ≥ 0.25 · matched IoU ≥ 0.50", fontsize=12)
    finish(fig, output, "val_size_recall")


def resources(output, rows):
    fig, axes = plt.subplots(1, 3, figsize=(12.1, 4), sharex=True, layout="constrained")
    keys = ("peak_allocated_bytes", "peak_reserved_bytes", "step_seconds_median")
    labels = ("Peak allocated (GiB)", "Peak reserved (GiB)", "Median step time (s)")
    scale = (1024**3, 1024**3, 1)
    for ax, key, label, divisor in zip(axes, keys, labels, scale, strict=True):
        for arm in ARMS:
            subset = [row for row in rows if row["arm"] == arm]
            if subset:
                line = ":" if subset[0]["status"] != "COMPLETE" else "-"
                ax.plot([r["epoch"] for r in subset], [r[key] / divisor for r in subset], color=COLORS[arm],
                        linewidth=1.1, linestyle=line, label=arm_label(arm))
        style(ax)
        ax.set(xlabel="Epoch", ylabel=label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(5, len(handles)), frameon=False)
    finish(fig, output, "train_cuda_resources")


def mechanism(output, rows):
    series = defaultdict(list)
    for row in rows:
        series[(row["arm"], row["metric"])].append(row)
    branches = [("c3", k) for k in ("pcss_loss", "pcss_p3_loss") if ("c3", k) in series]
    c4 = [key for arm, key in series if arm == "c4" and key.startswith("dynamic.")]
    preferred = {
        "lambda_eff": "Effective weight λ", "triggered": "Norm limit active",
        "yolo_grad_l2": "YOLO gradient L2", "pcss_grad_l2": "PCSS gradient L2",
        "raw_pcss_over_yolo": "Raw PCSS / YOLO", "weighted_pcss_over_yolo": "Weighted PCSS / YOLO",
        "vjp_seconds": "VJP time (s)", "cuda_vjp_extra_allocated": "VJP allocator increase",
    }
    c4 = [key for field in preferred if (key := "dynamic." + field) in c4]
    n = (1 if branches else 0) + len(c4)
    if not n:
        return
    cols = min(n, 3)
    fig, axes = plt.subplots(math.ceil(n / cols), cols, figsize=(4.0 * cols, 3.1 * math.ceil(n / cols)),
                             squeeze=False, layout="constrained")
    axis = iter(axes.flat)
    if branches:
        ax = next(axis)
        for key, label, shade in zip(branches, ("Proto.cv2", "Neck P3"), ("#0072b2", "#d05c01")):
            values = series[key]
            ax.plot([r["epoch"] for r in values], [r["median"] for r in values],
                    label=label, color=shade, linewidth=1.15)
        style(ax)
        ax.set(xlabel="Epoch", title="C3 per-scale auxiliary loss")
        ax.legend(frameon=False)
    for key in c4:
        ax = next(axis)
        values = series["c4", key]
        epochs = [r["epoch"] for r in values]
        flag = all(type(r["max"]) is bool for r in values)
        scale = 1024**2 if key.endswith("extra_allocated") else 1
        if not flag:
            ax.fill_between(epochs, [r["min"] / scale for r in values], [r["max"] / scale for r in values],
                            color=COLORS["c4"], alpha=.18, linewidth=0)
        ax.plot(epochs, [r["mean" if flag else "median"] / scale for r in values], color=COLORS["c4"], linewidth=1.16)
        style(ax)
        field = key.removeprefix("dynamic.")
        ax.set(xlabel="Epoch", title="C4 · " + preferred[field])
        if field in ("lambda_eff", "weighted_pcss_over_yolo"):
            ax.axhline(24. if field == "lambda_eff" else 1., color="#666666", alpha=.7, linestyle="--", linewidth=.8)
        if flag:
            ax.set_ylim(0, 1)
            ax.set_ylabel("Fraction of active steps")
        elif scale != 1:
            ax.set_ylabel("MiB")
    for ax in axis:
        ax.axis("off")
    finish(fig, output, "train_c3_c4_trajectories")


def render(output, overall, late, class_changes, sizes, training, trajectories):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    if overall:
        progress(output, overall)
        endpoint_plot(output, overall, late)
        class_deltas(output, class_changes)
        size_plot(output, sizes)
    if training:
        resources(output, training)
    if trajectories:
        mechanism(output, trajectories)
