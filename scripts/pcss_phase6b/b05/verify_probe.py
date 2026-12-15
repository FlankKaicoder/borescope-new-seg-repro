"""B05 independent Windows checks. Work only with the V1 TRAIN archive and private probe exports."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.pcss_phase6b.b01.false_positives import overlay  # noqa: E402

TRAIN = "289848daad87bbb8601251a88305d58dd48f41963f7d6adff0c4777603b14c4e"
SPLIT = "c0c3886a9229ba42276ced7b5ac592c85706de5ac78d0e7671072bcd7363630b"
MODELS = ("nano", "small", "simsiam11", "dinov2")
LABELS = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
METRICS = ("iou", "dice", "balanced_fg_bg", "sensitivity", "specificity", "region_correct")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path, digest=None):
    require(path == path.resolve(strict=True) and path.is_file(), "Input path")
    data = path.read_bytes()
    require(not digest or sha256(data).hexdigest() == digest, "Input identity")
    return data


def rows(path, digest=None):
    return list(csv.DictReader(io.StringIO(read(path, digest).decode("utf-8-sig"))))


def check_geometries(archive, split):
    manifest = json.loads(read(archive / "inputs04/train.json", TRAIN))["sources"]
    reference = {str(r["source_id"]): r for r in manifest}
    require(len(split) == len(reference) == 668 and {r["image"] for r in split} == reference.keys(), "Image scope")
    included, holdout = [set(r["group"] for r in split if r["side"] == side) for side in ("fit", "holdout")]
    require(len(included) == 506 and len(holdout) == 126 and included.isdisjoint(holdout), "Group split")
    counts, by_label = Counter(), Counter()
    for item in split:
        key = item["image"]
        r = reference[key]
        require(r["split"] == "train" and key.isdigit() and item["group"] == r["group_id"], "TRAIN-only scope")
        ext = Path(r["native_image_relative"]).suffix
        require(ext in (".jpg", ".png"), "Unrecognized image")
        path = archive / "inputs04/train"
        raw = read(path / (key + ext), r["a_sha256"])
        lines = read(path / (key + ".txt"), r["label_sha256"]).decode().splitlines()
        w, h = r["source_size"]
        gain = 640 / max(w, h)
        rw, rh = round(w * gain), round(h * gain)
        x, y = round((640 - rw) / 2 - .1), round((640 - rh) / 2 - .1)
        # A candidate distillation grid limited to fully visible teacher patches.
        xy = (np.arange(40) * 16 + 8)
        body = ((xy >= y + 8) & (xy <= y + rh - 8))[:, None] & ((xy >= x + 8) & (xy <= x + rw - 8))[None, :]
        counts["frames"] += 1
        counts["gt"] += len(lines)
        counts["full_content_patch_count"] += int(body.sum())
        with Image.open(io.BytesIO(raw)) as im:
            require(im.size == (w, h), "Decoded size")
            zone = overlay(im, (640, 640), ((rh / h, rw / w), (x, y)))
        if zone is None:
            continue
        counts["frames_with_colour_proxy"] += 1
        flagged = zone.reshape(40, 4, 40, 4).any((1, 3))
        counts["full_content_patches_in_proxy"] += int((flagged & body).sum())
        frame_hits = 0
        for line in lines:
            cls, *coords = line.split()
            pts = np.array(coords, np.float64).reshape(-1, 2) * [rw, rh] + [x, y]
            grid = np.zeros((160, 160), np.uint8)
            cv2.fillPoly(grid, [np.floor(pts / 4).astype(np.int32)], 1)
            hit = bool((zone & (grid > 0)).any())
            frame_hits += hit
            if hit:
                by_label[LABELS[int(cls)]] += 1
            counts["gt_intersecting_any_flagged_patch"] += int((grid.reshape(40, 4, 40, 4).any((1, 3)) & flagged).any())
        counts["gt_intersecting_proxy"] += frame_hits
        counts["frames_with_gt_intersecting_proxy"] += int(frame_hits > 0)
    return dict(**counts, overlap_by_label=dict(by_label), action="NO_AUTO_MASKING"), holdout


def summarize(probe, holdout):
    coverage = rows(probe / "private_coverage.csv")
    require(len(coverage) == 1266 and all((r["side"] == "holdout") == (r["group"] in holdout) for r in coverage),
            "ROI membership")
    frozen_keys = [(r["image"], r["ordinal"], r["group"], r["label"]) for r in coverage if r["side"] == "holdout"]
    require(len(set(frozen_keys)) == 248, "Expected held-out ROI count")
    summary = json.loads(read(probe / "summary.json"))
    require(summary["protocol"]["split_hash"] == SPLIT and summary["protocol"]["train_sha"] == TRAIN,
            "Unexpected run identity")
    index = {(r["model"], r["subset"]): r for r in rows(probe / "scores.csv")}
    group_means, extra = {}, []
    for key in MODELS:
        stats = rows(probe / ("private_" + key + ".csv"))
        require(frozen_keys == [(r["image"], r["ordinal"], r["group"], r["label"]) for r in stats], "Paired keys")
        t = np.zeros((7, 7), int)
        subsets = defaultdict(list)
        for r in stats:
            t[int(r["cls"]), int(r["guess"])] += 1
            p = float(r["iou"])
            require(abs(float(r["dice"]) - 2*p/(1+p)) < 1e-12, "Dice vs IoU")
            require(abs(float(r["balanced_fg_bg"]) - .5*(float(r["sensitivity"])+float(r["specificity"]))) < 1e-12,
                    "Balanced discrimination")
            for sub in ("all", r["label"], r["label"]+"_"+r["band"],
                        "below_one_cell" if r["under_cell"] == "True" else "at_least_one_cell"):
                subsets[sub].append(r)
        macro = float(np.mean(2 * np.diag(t)/(t.sum(1)+t.sum(0))))
        report = summary["reports"][key]
        require(t.tolist() == report["confusion_true_by_pred"] and abs(macro-report["region_macro_f1"]) < 1e-12,
                "Class scores")
        for name, entries in subsets.items():
            stored = index[key, name]
            require(len(entries) == int(stored["instances"]), "Subset population")
            for metric in METRICS:
                values = defaultdict(list)
                for entry in entries:
                    values[entry["group"]].append(float(entry[metric]))
                means = {g: sum(v)/len(v) for g, v in values.items()}
                group_means[key, name, metric] = means
                nano = group_means["nano", name, metric]
                diffs = [means[g] - nano[g] for g in sorted(means)]
                require(abs(np.mean([float(e[metric]) for e in entries]) - float(stored[metric])) < 1e-12
                        and abs(np.median(diffs)-float(stored[metric+"_paired_group_delta_median"])) < 1e-12
                        and sum(d > 1e-9 for d in diffs) == int(stored[metric+"_groups_better"])
                        and sum(d < -1e-9 for d in diffs) == int(stored[metric+"_groups_worse"]), "Paired scores")
                if metric == "iou":
                    omissions = [(sum(diffs)-v)/(len(diffs)-1) for v in diffs if len(diffs) > 1]
                    extra.append(dict(model=key, subset=name, groups=len(means), group_equal_iou=np.mean(list(means.values())),
                                      paired_group_mean_delta_pp=100*np.mean(diffs),
                                      leave_one_group_low_pp=100*min(omissions) if omissions else "",
                                      leave_one_group_high_pp=100*max(omissions) if omissions else ""))
    return extra, len(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "probe", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    split = rows(args.probe / "private_split.csv", SPLIT)
    screen, holdout = check_geometries(args.archive, split)
    extra, n = summarize(args.probe, holdout)
    require(n == len(extra), "Incomplete subgroups")
    require(not args.out.resolve().is_relative_to(args.archive.resolve()), "Independent output")
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out / "group_sensitivity.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(extra[0]))
        writer.writeheader()
        writer.writerows(extra)
    with (args.out / "verification.json").open("x", encoding="utf8") as f:
        json.dump(dict(status="PASS", group_overlap=0, bound_split=SPLIT, paired_rows=n,
                       independent_fit_group_count=506, independent_holdout_group_count=126, TRAIN_overlay=screen),
                  f, indent=2, sort_keys=True)
    # Whitelist only aggregate objects. Per-frame tables never leave the private archive.
    for name in ("scores.csv", "support.csv", "summary.json"):
        data = read(args.probe / name)
        require(not any(token in data for token in (b"/root/", b"singleton_", b"near_", b"source_id", b"image_id")),
                "Unsafe public output")
        with (args.out / name).open("xb") as f:
            f.write(data)
    print("Verified", n, "paired strata. Overlay diagnostics", screen)


if __name__ == "__main__":
    main()
