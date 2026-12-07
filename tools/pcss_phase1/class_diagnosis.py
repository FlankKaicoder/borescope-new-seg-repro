"""Join retrospective native VAL AP with Phase 1 class-level evidence."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.exp18.common import require, sha256
from .features import CLASSES, read_json

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "results/pcss_v04"
NATIVE_AP = OLD / "continuation_h200_seed42_20261130/j1_and_a_best_and_last_per_class_e200.csv"
REPAIRED_AP = (OLD / "an_proto_cv2_fp32_e200_20261206/run/pilot_an/val/"
               "validation_200_MASTER_STANDARD.json")
KEY = "delta_foreground_minus_background_relative_rms"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    spatial = records(args.spatial / "spatial_paired_deltas.csv")
    probe = records(args.probe / "probe_paired_deltas.csv")
    ledger = {arm: {} for arm in ("j1_h200", "pilot_a", "pilot_an")}
    for row in records(NATIVE_AP):
        if row["endpoint"] == "E200_LAST" and row["job"] == "MASTER_STANDARD":
            ledger[row["arm"]][row["class"]] = row
    repaired = read_json(REPAIRED_AP)
    require(repaired["binding"]["epoch"] == 200 and repaired["binding"]["role"] == "MASTER" and
            repaired["binding"]["mode"] == "STANDARD", "Unexpected historical AP receipt")
    ledger["pilot_an"] = {r["class"]: r for r in repaired["evaluation"]["per_class"]}
    require(all(set(arm) == set(CLASSES) for arm in ledger.values()), "Retrospective AP class set differs")

    rows = []
    for label in CLASSES:
        ap = {arm: values[label] for arm, values in ledger.items()}
        support = int(ap["pilot_an"]["support"])
        require(all(int(x["support"]) == support for x in ap.values()), "Historical VAL supports differ")
        row = {"class": label, "val_gt": support}
        for arm, values in ap.items():
            for metric in ("box_ap50_95", "mask_ap50_95"):
                row[arm + "_" + metric] = float(values[metric])
        for layer in ("p2", "p3", "proto_cv2"):
            effect, = [d for d in probe if d["left_model"] == "pilot_an" and d["right_model"] == "j1" and
                       d["layer"] == layer and d["class"] == label and d["metric"] == "dice"]
            row.update({f"{layer}_probe_{k}": float(effect[k]) for k in ("mean_delta", "ci95_low", "ci95_high")})
        for control in ("shuffled", "shifted"):
            match = [d for d in spatial if d["model"] == "pilot_an" and d["layer"] == "proto_cv2" and
                     d["class"] == label and d["control"] == control]
            if label == "Tip curl":
                require(not match, "Tip curl entered the paired PCSS cohort")
                row[f"paired_{control}_n"] = 0
                row[f"paired_{control}_median_selectivity_delta"] = None
            else:
                effect, = match
                row[f"paired_{control}_n"] = int(effect[f"{KEY}_n"])
                row[f"paired_{control}_median_selectivity_delta"] = float(effect[f"{KEY}_median"])
        rows.append(row)
    with (args.output / "class_diagnosis.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "INPUT_SHA256").open("x", encoding="utf-8") as stream:
        for path in (args.spatial / "spatial_paired_deltas.csv", args.probe / "probe_paired_deltas.csv",
                     NATIVE_AP, REPAIRED_AP):
            stream.write(f"{sha256(path)}  {path.name}\n")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True, layout="constrained")
    y = np.arange(len(rows))
    axes[0].set_yticks(y, [f"{r['class']} ({r['val_gt']})" for r in rows])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.axvline(0, color="#777777", linewidth=.8)
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].scatter([100*(r["pilot_an_mask_ap50_95"] - r["j1_h200_mask_ap50_95"]) for r in rows],
                    y, color="#00756c", zorder=2, label="vs J1")
    axes[0].scatter([100*(r["pilot_an_mask_ap50_95"] - r["pilot_a_mask_ap50_95"]) for r in rows],
                    y, color="#a14b13", zorder=2, marker="s", label="vs Pilot-A")
    axes[0].set(xlabel="Mask AP50–95 difference (pp)", title="Historical native VAL")
    axes[0].legend(frameon=False, fontsize=8)

    for layer, dy, color, label in (("p2", -.22, "#00756c", "P2"), ("p3", 0, "#a14b13", "P3"),
                                    ("proto_cv2", .22, "#6853a4", "Proto.cv2")):
        mean = np.asarray([100*r[f"{layer}_probe_mean_delta"] for r in rows])
        low = np.asarray([100*r[f"{layer}_probe_ci95_low"] for r in rows])
        high = np.asarray([100*r[f"{layer}_probe_ci95_high"] for r in rows])
        axes[1].errorbar(mean, y+dy, xerr=[mean-low, high-mean], fmt="o", color=color, ms=4,
                         capsize=2, label=label)
    axes[1].set(xlabel="Dice difference vs J1 (pp)", title="Frozen A-only VAL probe")
    axes[1].legend(frameon=False, fontsize=8)

    for control, dy, color in (("shuffled", -.11, "#00756c"), ("shifted", .11, "#a14b13")):
        values = [r[f"paired_{control}_median_selectivity_delta"] for r in rows]
        axes[2].scatter([np.nan if x is None else x for x in values], y+dy, c=color,
                        label=f"vs {control.capitalize()}")
    axes[2].set(xlabel="Median selectivity difference", title="Paired TRAIN | Proto.cv2")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("AN-FP32 class diagnostics", fontsize=13)
    for ext in ("png", "pdf"):
        fig.savefig(args.output / f"class_diagnosis.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
