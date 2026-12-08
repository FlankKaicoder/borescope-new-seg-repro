"""Static figures for the signed Seed42/Seed142 VAL comparisons."""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.pcss_phase2 import report_figures as established
from tools.pcss_v04 import pilot_report as pilot
from .report_final import ARMS, FIRST, LATE, PAIRS, PRIMARY, SEEDS


COLORS = dict(zip(ARMS, ("#374151", "#0072b2", "#d05c01", "#009663"), strict=True))
MARKERS = dict(zip(SEEDS, ("o", "s"), strict=True))


def progression(output, rows):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True, sharey=True, layout="constrained")
    for index, seed in enumerate(SEEDS):
        for ax, job in zip(axes[index], pilot.JOBS, strict=True):
            for arm in ARMS:
                values = [r for r in rows if (r["seed"], r["job"], r["arm"]) == (seed, job, arm)]
                ax.plot([r["epoch"] for r in values], [100*r[PRIMARY] for r in values], color=COLORS[arm],
                        linewidth=1.3, label=arm.upper())
            established.style(ax)
            ax.set(xticks=(5, 50, 100, 150, 200), xlim=(5, 200), title=job.replace("_", " · ").title())
            if index == len(SEEDS) - 1:
                ax.set_xlabel("Epoch")
        axes[index, 0].set_ylabel(f"Seed{seed}\nMask AP50–95 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=len(ARMS))
    established.finish(fig, output, "val_mask_by_seed")


def contrast_plot(output, rows):
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 4.2), sharex=True, sharey=True, layout="constrained")
    for ax, span, title in zip(axes, (FIRST, LATE), ("E200", "E175–E200 mean"), strict=True):
        for i, (left, right) in enumerate(PAIRS):
            row = next(r for r in rows if (r["span"], r["job"], r["arm"], r["reference_arm"], r["metric"])
                       == (span, "MASTER_STANDARD", left, right, PRIMARY))
            for seed, offset in zip(SEEDS, (-.13, .13), strict=True):
                value = row[f"seed{seed}"]
                if value is not None:
                    ax.scatter(i+offset, value, color=COLORS[left], marker=MARKERS[seed], s=36, zorder=3,
                               label=f"Seed{seed}" if i == 0 else None)
            if row["mean"] is not None:
                ax.errorbar(i, row["mean"], yerr=row["sample_sd"], fmt="_", color="#222222", lw=1.05,
                            capsize=2.5, label="Mean ± sample SD" if i == 0 else None)
        established.style(ax)
        ax.axhline(0, color="#666666", linewidth=.8)
        ax.set_title(title)
        ax.set_xticks(range(len(PAIRS)), [f"{a.upper()}−{b.upper()}" for a, b in PAIRS])
    axes[0].set_ylabel("Mask AP50–95 difference (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=len(labels))
    established.finish(fig, output, "val_primary_paired_by_seed")


def sensitivity(output, rows):
    metrics = (("macro7_mask_ap50_95", "Seven-class macro"),
               ("macro6_without_tip_curl_mask_ap50_95", "Six-class macro"),
               ("support_weighted_mask_ap50_95", "Support-weighted"),
               ("burn_mask_ap50_95", "Burn"), ("corrosion_mask_ap50_95", "Corrosion"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4), sharex=True, layout="constrained")
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        selected = {r["arm"]: r for r in rows if (r["span"], r["job"], r["metric"]) == (FIRST, "MASTER_STANDARD", metric)}
        for i, arm in enumerate(ARMS):
            r = selected[arm]
            xs, ys = [], []
            for seed, d in zip(SEEDS, (-.12, .12), strict=True):
                value = r[f"seed{seed}"]
                if value is not None:
                    xs.append(i + d)
                    ys.append(100*value)
                    ax.scatter(xs[-1], ys[-1], marker=MARKERS[seed], color=COLORS[arm], s=33,
                               label=f"Seed{seed}" if i == 0 else None, zorder=3)
            ax.plot(xs, ys, color=COLORS[arm], alpha=.45)
        established.style(ax)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(ARMS)), [arm.upper() for arm in ARMS])
    axes[0].set_ylabel("Mask AP50–95 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=len(labels))
    established.finish(fig, output, "val_mask_sensitivity_by_seed")


def training_plot(output, rows):
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.3), sharex=True, layout="constrained")
    types = (("loss_mean", "Mean joint loss", 1), ("step_seconds_median", "Median step time (s)", 1),
             ("peak_allocated_bytes", "Peak allocated (GiB)", 1024**3))
    for index, seed in enumerate(SEEDS):
        for ax, (key, label, scale) in zip(axes[index], types, strict=True):
            for arm in ARMS:
                values = [r for r in rows if (r["seed"], r["arm"]) == (seed, arm)]
                ax.plot([r["epoch"] for r in values], [r[key]/scale if r.get(key) is not None else math.nan for r in values],
                        color=COLORS[arm], linewidth=1.2, label=arm.upper())
            established.style(ax)
            ax.set_ylabel(f"Seed{seed}\n{label}")
            if index == len(SEEDS) - 1:
                ax.set_xlabel("Epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=len(ARMS))
    established.finish(fig, output, "train_loss_time_memory_by_seed")


def class_contrasts(output, rows):
    selected = {(r["arm"], r["reference_arm"], r["class"]): r for r in rows
                if (r["span"], r["job"], r["metric"]) == (FIRST, "MASTER_STANDARD", PRIMARY)}
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(12.1, 4.9), sharey=True, sharex=True, layout="constrained")
    y = list(range(len(pilot.CLASSES)))
    for ax, (left, right) in zip(axes, PAIRS, strict=True):
        for seed, offset in zip(SEEDS, (-.13, .13), strict=True):
            values = [selected[left, right, name][f"seed{seed}"] for name in pilot.CLASSES]
            if any(value is not None for value in values):
                ax.scatter(values, [n + offset for n in y], color=COLORS[left], marker=MARKERS[seed], s=31,
                           zorder=3, label=f"Seed{seed}")
        established.style(ax)
        ax.axvline(0, color="#666666", linewidth=.8)
        ax.set_title(f"{left.upper()} − {right.upper()}")
        ax.set(yticks=y, xlabel="Difference (pp)")
    axes[0].set_yticklabels(pilot.CLASSES)
    axes[0].invert_yaxis()
    handles, labels = next((ax.get_legend_handles_labels() for ax in axes if len(ax.get_legend_handles_labels()[0]) == 2),
                           axes[0].get_legend_handles_labels())
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=len(labels))
    established.finish(fig, output, "val_class_mask_paired_by_seed")


def render(output, measured, summaries, comparisons, training):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    progression(output, measured["overall"])
    contrast_plot(output, comparisons["overall"])
    sensitivity(output, summaries["overall"])
    class_contrasts(output, comparisons["classes"])
    training_plot(output, training)
