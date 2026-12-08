"""Render Phase 3 VAL figures with the established Phase 2 conventions."""
from collections import defaultdict
from statistics import median
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.pcss_phase2 import report_figures as established
from .report_final import ARM_NAMES, CONTRASTS


COLORS = {"j0": "#374151", "c0": "#0072b2", "c1": "#d05c01", "c2": "#009663", "c5": "#994f8e"}


def measured_training(output, step_rows):
    groups = defaultdict(list)
    for row in step_rows:
        groups[row["arm"], row["epoch"]].append(row)
    series = defaultdict(list)
    for (arm, epoch), group in sorted(groups.items()):
        series[arm].append({
            "epoch": epoch, "loss": median(row["loss"] for row in group),
            "seconds": median(row["seconds"] for row in group),
            "peak": max(row["peak_allocated_bytes"] for row in group) / 1024**3,
            "reserved": max(row["peak_reserved_bytes"] for row in group) / 1024**3,
            "lr0": group[-1]["lr_group_0"], "lr1": group[-1]["lr_group_1"], "lr2": group[-1]["lr_group_2"],
        })
    if not series:
        return
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.4), layout="constrained", sharex=True)
    specs = (("loss", "Median joint loss"), ("seconds", "Median step time (s)"),
             ("peak", "Peak allocated (GiB)"), ("reserved", "Peak reserved (GiB)"),
             ("lr0", "Group 0 LR at final step"), ("lr2", "Group 2 LR at final step"))
    for ax, (key, title) in zip(axes.flat, specs, strict=True):
        for arm, rows in series.items():
            ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], color=COLORS[arm],
                    linewidth=1.25, label=ARM_NAMES[arm])
        established.style(ax)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(handles), frameon=False)
    established.finish(fig, output, "phase3_training_trajectories")


def partial_progress(output, partial):
    if not partial:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), layout="constrained", sharex=True)
    for ax, domain in zip(axes, ("box", "mask"), strict=True):
        for arm in ARM_NAMES:
            rows = [r for r in partial if r["arm"] == arm and r["job"] == "MASTER_STANDARD"]
            if rows:
                ax.plot([r["epoch"] for r in rows], [100*r[f"native_{domain}_ap50_95"] for r in rows],
                        "o--", markersize=4, label=ARM_NAMES[arm], color=COLORS[arm])
        established.style(ax)
        ax.set(xlabel="Committed epoch", ylabel=f"{domain.title()} AP50–95 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), frameon=False)
    fig.suptitle("Partial arms | committed MASTER Standard VAL")
    established.finish(fig, output, "partial_val_ap_progress")


def render(output, overall, partial, late, class_changes, sizes, steps):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    pairs = tuple((left, right) for left, right, _ in CONTRASTS)
    with patch.multiple(established, ARMS=ARM_NAMES, COLORS=COLORS, CONTRASTS=pairs):
        established.progress(output, overall)
        established.endpoint_plot(output, overall, late)
        established.class_deltas(output, [r for r in class_changes if r["status"] == "OBSERVED"])
        established.size_plot(output, sizes)
    partial_progress(output, partial)
    measured_training(output, steps)
