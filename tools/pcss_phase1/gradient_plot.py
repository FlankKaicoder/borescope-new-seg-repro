"""Paper-oriented plots and stage summaries for the fixed TRAIN gradient matrix."""

from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

from tools.pcss_phase1.gradient import export_csv

DOMAINS = {"all_trainable": "All trainable", "backbone_shallow": "Shallow backbone",
           "backbone_deep": "Deep backbone", "neck": "Neck", "p3": "Fused P3", "proto_cv2": "Proto.cv2"}
MODELS = {"j1": "J1-H200", "pilot_a": "Pilot-A", "pilot_an": "Pilot-AN trajectory"}
PAIRS = {("yolo", "supcon_weighted"): "YOLO versus 8 × SupCon",
         ("j1_main_vjp_sum", "pcss_weighted"): "J1 versus 24 × PCSS"}
COLORS = {10: "#542788", 50: "#2166ac", 100: "#b35806", 200: "#1b7837"}
CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Corrosion")


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def numeric(row, field):
    return None if row[field] == "N/A" else float(row[field])


def stage_summary(directions, norms):
    groups = defaultdict(list)
    for row in directions:
        keys = (row["model"], int(row["epoch"]), row["domain"], row["left"], row["right"])
        groups[keys].append(row)
    results = []
    for (model, epoch, domain, left, right), rows in sorted(groups.items()):
        result = {"model": model, "epoch": epoch, "domain": domain, "left": left, "right": right,
                  "n_cases": len(rows)}
        for key in ("right_over_left_l2", "cosine", "negative_sign_fraction"):
            values = [value for row in rows if (value := numeric(row, key)) is not None]
            result.update({f"{key}_n": len(values), f"{key}_median": median(values) if values else None,
                           f"{key}_min": min(values) if values else None, f"{key}_max": max(values) if values else None})
        cosines = [value for row in rows if (value := numeric(row, "cosine")) is not None]
        result["negative_cosine_fraction"] = sum(x < 0 for x in cosines) / len(cosines) if cosines else None
        results.append(result)

    grouped_norms = defaultdict(list)
    for row in norms:
        key = (row["model"], int(row["epoch"]), row["domain"], row["component"])
        grouped_norms[key].append(numeric(row, "l2"))
    norm_results = []
    for (model, epoch, domain, component), values in sorted(grouped_norms.items()):
        observed = [v for v in values if v is not None]
        norm_results.append({"model": model, "epoch": epoch, "domain": domain, "component": component,
                             "n_cases": len(values), "n_connected": len(observed),
                             "l2_median": median(observed) if observed else None,
                             "l2_min": min(observed) if observed else None, "l2_max": max(observed) if observed else None})
    return results, norm_results


def panel_points(ax, rows, field, model, epochs):
    ty = {name: i for i, name in enumerate(DOMAINS)}
    positions = {epoch: (i - (len(epochs) - 1) / 2) * .17 for i, epoch in enumerate(epochs)}
    for row in rows:
        if row["model"] != model or row["domain"] not in DOMAINS or row[field] is None:
            continue
        epoch = row["epoch"]
        middle = row[field]
        y = ty[row["domain"]] + positions[epoch]
        lower, upper = row[field.removesuffix("_median") + "_min"], row[field.removesuffix("_median") + "_max"]
        if field == "right_over_left_l2_median":
            if middle <= 0 or lower <= 0:
                continue
        ax.errorbar(middle, y, xerr=[[middle - lower], [upper - middle]], fmt="o", ms=3.8, lw=.9,
                    color=COLORS[epoch], capsize=1.8)
    ax.set_ylim(len(DOMAINS) - .65, -.55)
    ax.set_yticks(range(len(DOMAINS)), list(DOMAINS.values()))
    ax.grid(axis="x", alpha=.20)
    ax.tick_params(labelsize=8)


def save_figure(fig, output, name, plt):
    for suffix in ("png", "pdf"):
        with (output / f"{name}.{suffix}").open("xb") as stream:
            fig.savefig(stream, format=suffix, bbox_inches="tight", dpi=320, facecolor="white")
    plt.close(fig)


def pair_figure(plt, output, summary, field, axis_label, filename, epochs):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(3, 2, figsize=(10, 8.6), sharex=True, sharey=True, layout="constrained")
    for i, (model, model_label) in enumerate(MODELS.items()):
        for j, (pair, title) in enumerate(PAIRS.items()):
            ax = axes[i, j]
            rows = [row for row in summary if (row["left"], row["right"]) == pair]
            panel_points(ax, rows, field, model, epochs)
            if field == "right_over_left_l2_median":
                ax.set_xscale("log")
                ax.axvline(1., color="#888888", linewidth=.75, linestyle="--")
            elif field == "cosine_median":
                ax.set_xlim(-1.05, 1.05)
                ax.axvline(0., color="#888888", linewidth=.75, linestyle="--")
            ax.set_title(title if i == 0 else "", fontsize=10, weight="bold")
            if j == 0:
                ax.set_ylabel(model_label)
            if i == 2:
                ax.set_xlabel(axis_label)
            if not any(r["model"] == model and r[field] is not None for r in rows):
                ax.text(.5, .5, "N/A", transform=ax.transAxes, ha="center", color="#777777")
    fig.suptitle(f"{axis_label} across frozen TRAIN batches", x=.52, weight="bold")
    axes[0, 0].legend(handles=[Line2D([0], [0], marker="o", color=COLORS[e], label=f"E{e}", lw=0)
                               for e in epochs], loc="best", ncol=2, fontsize=8, frameon=False)
    save_figure(fig, output, filename, plt)


def clip_figure(plt, output, summary, epochs):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True, sharey=True, layout="constrained")
    rows = [r for r in summary if r["left"] == "joint_preclip" and r["right"] == "joint_postclip"]
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        panel_points(ax, rows, "right_over_left_l2_median", model, epochs)
        ax.set_title(title, fontsize=10, weight="bold")
        ax.set_xlabel("Post / pre joint L2")
        ax.set_xlim(-.03, 1.05)
    axes[0].legend(handles=[Line2D([0], [0], marker="o", color=COLORS[e], label=f"E{e}", lw=0)
                           for e in epochs], loc="best", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Effect of the native global norm clip", weight="bold")
    save_figure(fig, output, "gradient_clip", plt)


def class_figure(plt, output, summary, epochs):
    from matplotlib.lines import Line2D

    rows = [r for r in summary if r["domain"] == "proto_cv2" and r["right"].startswith("pcss_class_")]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), sharey=True, layout="constrained")
    for ax, model in zip(axes, ("pilot_a", "pilot_an"), strict=True):
        for i, epoch in enumerate(epochs):
            selected = [r for r in rows if r["model"] == model and r["epoch"] == epoch
                        and r["right_over_left_l2_median"] is not None]
            ax.scatter([r["right_over_left_l2_median"] for r in selected],
                       [int(r["right"].rsplit("_", 1)[-1]) - 1 + (i - (len(epochs) - 1) / 2) * .17
                        for r in selected], color=COLORS[epoch], s=25)
        ax.set_title(MODELS[model], fontsize=10, weight="bold")
        ax.set_xlabel("Class PCSS contribution / J1 L2")
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(len(CLASSES)), CLASSES)
    axes[0].set_ylim(len(CLASSES) - .65, -.55)
    axes[0].legend(handles=[Line2D([0], [0], marker="o", color=COLORS[e], label=f"E{e}", lw=0)
                           for e in epochs if any(r["epoch"] == e for r in rows)],
                   loc="best", fontsize=8, frameon=False)
    fig.suptitle("Class contributions at Proto.cv2 | fixed TRAIN step 2060", weight="bold")
    save_figure(fig, output, "gradient_class_contributions", plt)


def build_figures(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    directions = load_rows(output / "gradient_directions.csv")
    norms = load_rows(output / "gradient_norms.csv")
    summary, norm_summary = stage_summary(directions, norms)
    export_csv(output / "gradient_direction_stage_summary.csv", summary)
    export_csv(output / "gradient_norm_stage_summary.csv", norm_summary)
    epochs = sorted({r["epoch"] for r in summary})
    pair_figure(plt, output, summary, "right_over_left_l2_median", "Weighted L2 ratio", "gradient_strength", epochs)
    pair_figure(plt, output, summary, "cosine_median", "Gradient cosine", "gradient_direction", epochs)
    pair_figure(plt, output, summary, "negative_sign_fraction_median",
                "Opposing-sign coordinate fraction", "gradient_coordinate_conflict", epochs)
    clip_figure(plt, output, summary, epochs)
    class_figure(plt, output, summary, epochs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build_figures(parser.parse_args().output)

