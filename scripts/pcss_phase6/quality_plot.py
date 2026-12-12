"""Public summaries from verified private tables. No sample thumbnails or IDs."""
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from collect import archive_path, require
from identity import CLASSES, load, save


def run(archive, public):
    objects = load(archive / "quality/objects.csv")
    groups = load(archive / "review/group_review.csv")
    counts = []
    for split in ("train", "val"):
        for cls in CLASSES:
            z = [r for r in objects if r["cls"] == cls and r["split"] == split]
            for ver, n in sorted(Counter(i["version"] for i in z).items()):
                counts.append(dict(split=split, label=cls, version=ver, instances=n,
                                   frames=len({i["image_id"] for i in z if i["version"] == ver})))
    save(public / "annotation_versions.csv", counts)
    mixed = []
    for g in sorted({x["group"] for x in groups if x["flag"] == "class_set"}):
        subset = [x for x in groups if x["group"] == g]
        categories = sorted({x["signature"] for x in subset})
        mixed.append((subset[0]["split"], " vs ".join(categories), len({x["version"] for x in subset}) > 1))
    require(len(mixed) == 11, "Cross-class groups")
    save(public / "group_differences.csv",
         [dict(split=s, classes=c, different_versions=flag, groups=n)
          for (s, c, flag), n in sorted(Counter(mixed).items())])
    require(sum(int(x["instances"]) for x in counts) == 1562, "Full population")

    stats = load(public / "polygon_summary.csv")
    selected = ["Burn tiny", "Dent tiny", "corrosion tiny", "corrosion large", "Crack"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#a5b4bc", "text.color": "#183343", "axes.labelcolor": "#183343",
                         "xtick.color": "#48606e", "ytick.color": "#183343"})
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    fig.subplots_adjust(left=.18, right=.98, top=.76, bottom=.20, wspace=.24)
    metrics = [("cnr_640", "Local luminance contrast", (0, 2.02)),
               ("shift_iou_640", "IoU after 1 px shift", (.5, 1.03)),
               ("effective_width640", "2 × area / perimeter (px)", (1, 150))]
    for col, (key, title, xlim) in enumerate(metrics):
        a = ax[col]
        for j, name in enumerate(selected):
            for split, off, color in (("train", .12, "#247e82"), ("val", -.12, "#c05029")):
                row = next(x for x in stats if (x["split"], x["population"], x["metric"]) == (split, name, key))
                y = len(selected)-1-j+off
                a.plot([float(row["p10"]), float(row["p90"])], [y, y], color=color, lw=1.6)
                a.scatter([float(row["median"])], [y], color=color, s=35, zorder=4, edgecolor="white", linewidth=.6,
                          label=split.upper() if j == 0 else None)
        a.set_title(title, fontsize=11, loc="left", pad=10, weight="bold")
        if col == 2:
            a.set_xscale("log")
            a.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        a.set_xlim(*xlim)
        a.set_ylim(-.6, 4.6)
        a.set_yticks(range(5), list(reversed(selected)))
        a.grid(axis="x", color="#e2e9ec")
        a.set_axisbelow(True)
        a.tick_params(axis="y", length=0, pad=10)
    ax[2].legend(loc="lower right", ncol=2, bbox_to_anchor=(1, 1.17), frameon=False)
    fig.text(.04, .91, "Polygon visibility and sensitivity at 640 px", weight="bold", fontsize=15)
    fig.text(.04, .052, "Dots show medians. Lines span the 10th to 90th percentiles of instances. The shift uses the less favorable axis. Width is on a log scale.", fontsize=9)
    for ext in ("pdf", "png"):
        path = public / ("visibility." + ext)
        require(not path.exists(), "Existing plot")
        fig.savefig(path, dpi=190, metadata={"CreationDate": None} if ext == "pdf" else {})
    print("Verified 1,562 instances and 11 groups with class differences.")


if __name__ == "__main__":
    run(archive_path(sys.argv[1]), Path(sys.argv[2]))
