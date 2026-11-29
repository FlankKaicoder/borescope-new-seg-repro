"""Render the accepted Pilot VAL AP curves from its comparison CSV."""

import argparse
import csv
from pathlib import Path


def plot(input_csv, output, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    epochs = list(range(5, 51, 5))
    with input_csv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    series = {}
    for arm in ("pilot_a", "pilot_an"):
        for role in ("MASTER", "EMA"):
            matched = sorted(
                (row for row in rows if row["arm"] == arm and row["job"] == f"{role}_{mode}"),
                key=lambda row: int(row["epoch"]),
            )
            if [int(row["epoch"]) for row in matched] != epochs:
                raise ValueError(f"Missing or duplicate {mode} data for {arm} {role}")
            series[arm, role] = matched

    colors = {"pilot_a": "#285a88", "pilot_an": "#b63d2a"}
    labels = {"pilot_a": "Pilot-A", "pilot_an": "Pilot-AN"}
    fields = (
        ("mask_map", "Mask mAP@50–95"), ("mask_map50", "Mask mAP@50"),
        ("box_map", "Box mAP@50–95"), ("box_map50", "Box mAP@50"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.4), sharex=True, layout="constrained")
    for ax, (key, label) in zip(axes.flat, fields, strict=True):
        for (arm, role), data in series.items():
            ax.plot(epochs, [float(row[key]) for row in data], color=colors[arm],
                    label=f"{labels[arm]} {role}", linestyle="-" if role == "MASTER" else "--",
                    marker="o" if role == "MASTER" else "s", markersize=3.5, linewidth=1.5)
        ax.set_title(label, loc="left", fontsize=11)
        ax.set_ylim(bottom=0)
        ax.set_xticks(epochs[1::2])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="y", color="#dce3e9", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.suptitle(f"PCSS v0.4  |  {mode.capitalize()} VAL  |  Seed 42", fontsize=14, fontweight="bold")
    axes[0, 0].legend(loc="upper left", fontsize=8, ncols=2, frameon=False)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("STANDARD", "FIXED"), required=True)
    args = parser.parse_args()
    plot(args.input, args.output, args.mode)


if __name__ == "__main__":
    main()
