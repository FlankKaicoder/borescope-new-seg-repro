"""Publication-ready descriptive plots for the primary one-to-many comparison."""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.pcss_phase2 import report_figures as style
from tools.pcss_v04 import pilot_report as pilot
from .report import ARCHITECTURES, ARMS, E200, LATE, PRIMARY


COLORS = dict(zip(ARMS, ("#374151", "#0072b2", "#009663"), strict=True))
LINESTYLE = {"yolo11": "--", "yolo26": "-"}


def curves(output, rows):
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 6.7), sharex=True, sharey="row", layout="constrained")
    for line, domain in enumerate(("box", "mask")):
        for ax, job in zip(axes[line], pilot.JOBS, strict=True):
            for model in ARCHITECTURES:
                for arm in ARMS:
                    source = [r for r in rows if (r["architecture"], r["arm"], r["job"]) == (model, arm, job)]
                    if source:
                        ax.plot([r["epoch"] for r in source], [100*r[f"native_{domain}_ap50_95"] for r in source],
                                linewidth=1.2, color=COLORS[arm], linestyle=LINESTYLE[model],
                                label=f"{model.upper()} {arm.upper()}")
            style.style(ax)
            ax.set(xlim=(5, 200), xticks=(5, 50, 100, 150, 200))
            if line == 0:
                ax.set_title(job.replace("_", " · ").title())
            else:
                ax.set_xlabel("Epoch")
        axes[line, 0].set_ylabel(f"{domain.title()} AP50–95 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=min(len(labels), 6))
    style.finish(fig, output, "one_to_many_val_trajectory")


def classes(output, rows):
    by_key = {(r["architecture"], r["arm"], r["span"], r["class"]): r["native_mask_ap50_95"]
              for r in rows if r["job"] == PRIMARY}
    fig, axes = plt.subplots(1, len(ARMS), figsize=(10.7, 4.8), sharex=True, sharey=True, layout="constrained")
    y = range(len(pilot.CLASSES))
    for ax, arm in zip(axes, ARMS, strict=True):
        for offset, span, marker, label in ((-.13, E200, "o", "E200"), (.13, LATE, "s", "E175–E200 mean")):
            positions, effects = [], []
            for pos, name in enumerate(pilot.CLASSES):
                old, new = (by_key.get((arch, arm, span, name)) for arch in ARCHITECTURES)
                if old is not None and new is not None:
                    positions.append(pos + offset)
                    effects.append(100*(new - old))
            if effects:
                ax.scatter(effects, positions, s=32, marker=marker, color=COLORS[arm], label=label, zorder=2)
        style.style(ax)
        ax.axvline(0, linewidth=.8, color="#666666")
        ax.set(title=arm.upper(), xlabel="YOLO26 − YOLO11 (pp)", yticks=list(y))
    axes[0].set_yticklabels(pilot.CLASSES)
    axes[0].invert_yaxis()
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=len(labels))
            break
    fig.suptitle("Class Mask AP50–95 | MASTER Standard")
    style.finish(fig, output, "class_mask_architecture_delta")


def resources(output, rows):
    fields = (("step_seconds_median", "Median TRAIN step (s)", 1.),
              ("peak_allocated_bytes", "Peak CUDA allocated (GiB)", 1024**3),
              ("peak_reserved_bytes", "Peak CUDA reserved (GiB)", 1024**3))
    fig, axes = plt.subplots(1, len(fields), figsize=(11, 4), sharex=True, layout="constrained")
    for ax, (key, axis, divisor) in zip(axes, fields, strict=True):
        for model in ARCHITECTURES:
            for arm in ARMS:
                track = [r for r in rows if (r["architecture"], r["arm"]) == (model, arm)]
                if track:
                    ax.plot([r["epoch"] for r in track],
                            [r[key]/divisor if r.get(key) is not None else math.nan for r in track],
                            color=COLORS[arm], linestyle=LINESTYLE[model], linewidth=1.1,
                            label=f"{model.upper()} {arm.upper()}")
        style.style(ax)
        ax.set(xlabel="Epoch", ylabel=axis)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=min(len(labels), 6))
    style.finish(fig, output, "phase5_training_resources")


def render(output, overall, class_rows, training):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    curves(output, overall)
    classes(output, class_rows)
    resources(output, training)
