"""Phase 6A. Summarize verified TRAIN/VAL geometry and bound group-level recall without prediction files."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import math
import platform

import matplotlib
import numpy as np

from distribution_val_groups import AUDIT_HASH, VAL_HASH, table

ROOT = Path(__file__).resolve().parents[2]
SIZE_TABLE = ROOT / "results/pcss_phase5/seed42_h200_20261210/val_sizes_by_span.csv"
SIZE_HASH = "b347741383979f5d74a00cc4c4375ac1149ab6ec41da00efed7a052b982e19d0"
ROI_HASH = {"val": VAL_HASH, "train": "4c69b02c6a37c3a581f3f553d3b52fead0ff118f66f27b6c3c5171df48fa5216"}
CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
SPLITS = ("train", "val")
COUNTS = {"train": (287, 95, 128, 184, 45, 27, 500), "val": (81, 24, 37, 32, 10, 3, 109)}
# tools/exp14/a11_full_eval.py, inherited from Exp02.2
Q = (0.0020196759259259256, 0.007364969135802469, 0.029209280303030303)
BANDS = ("tiny", "small", "medium", "large")
STRIDES = (4, 8, 16, 32)


def require(ok, description):
    if not ok:
        raise ValueError(description)


def read_geometry(geometry, roi_dir, historical):
    """Three-way checks of image, polygon ordinal, class, area, split and usable group ID."""
    with geometry.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(x["split"], x["image_id"], int(x["polygon_ordinal"])): x for x in rows}
    require(len(rows) == len(keys) == 1562, "Input must contain exactly the 1562 distinct frozen polygons")
    audit = {(x["stem"], int(x["gt_index"])): x for x in table(historical.read_bytes(), AUDIT_HASH)}
    instances, differences = [], []
    for split in SPLITS:
        rois = table((roi_dir / f"{split}_roi_coverage.csv").read_bytes(), ROI_HASH[split])
        for r in rois:
            stem, ordinal = r["image_id"], int(r["polygon_ordinal"])
            source = keys.pop((split, stem, ordinal))
            c = int(r["class_id"])
            require(c == int(source["class_id"]) and CLASSES[c] == r["class"], "Class or mapping mismatch")
            group = source["group"]
            require(bool(group.strip()), "Missing visual group")
            w, h, pixels = (int(source[k]) for k in ("width", "height", "mask_pixels"))
            a, bw, bh = (float(source[k]) for k in ("area", "bbox_width", "bbox_height"))
            require(0 < bw <= w and 0 < bh <= h and 0 < a <= bw * bh * 1.000001 and 0 < pixels <= w*h,
                    "Invalid dimensions, box or area")
            # Reproduce rounded content dimensions from tools/pcss_v04/geometry_audit.letterbox.
            gain = 640 / max(w, h)
            sx, sy = round(w * gain) / w, round(h * gain) / h
            area640 = float(r["polygon_area_px2_640"])
            diff = abs(a * sx * sy - area640)
            differences.append(diff)
            require(math.isclose(area640, a * sx * sy, rel_tol=2e-5, abs_tol=0.025),
                    "Phase 1 area and native geometry disagree")
            band = BANDS[sum(pixels / (w*h) > q for q in Q)]
            if split == "val":
                old = audit.pop((stem, ordinal))
                old_group = old["near_duplicate_group_id"] or "singleton_" + stem
                require(old_group == group and c == int(old["class_id"]) and band == old["size_bin"]
                        and float(old["relative_mask_area"]) == pixels / (w*h), "Exp02.2 VAL raster or group mismatch")
            side, length = sorted((bw * sx, bh * sy))
            inst = dict(split=split, image_id=stem, polygon_ordinal=ordinal, group=group,
                        class_id=c, class_name=CLASSES[c], width=w, height=h, area_px2=a, mask_pixels=pixels,
                        relative_area=a/(w*h), relative_mask_area=pixels/(w*h), size_bin=band, area640_px2=area640,
                        short_native_px=min(bw, bh), short640_px=side, long640_px=length,
                        aspect_native=max(bw, bh)/min(bw, bh), aspect640=length/side,
                        fill=a/(bw*bh), box_other_fraction=1-a/(bw*bh),
                        probe_roi_short640_px=float(r["roi_short_side_px_640"]),
                        probe_other_gt_fraction=int(r["roi_ignored_other_gt_bins"])/(28*28))
            for d in STRIDES:
                inst[f"short_stride{d}"] = side/d
                inst[f"area_stride{d}"] = area640/(d*d)
            instances.append(inst)
    require(not keys and not audit, "Unmatched historical or new identities")
    images = partition(instances, "image_id")
    groups = partition(instances, "group")
    require(len(images) == 822 and all(len({(i["split"], i["width"], i["height"], i["group"]) for i in v}) == 1
                                      for v in images.values()), "Inconsistent image identity")
    require(all(len({x["split"] for x in g}) == 1 for g in groups.values()), "Visual group crosses splits")
    visits, clusters = [], []
    for img, records in images.items():
        counts = Counter(x["class_name"] for x in records)
        for x in records:
            x["same_class_count"] = counts[x["class_name"]]
            x["all_class_count"] = len(records)
        visits.append(dict(split=records[0]["split"], image_id=img, group=records[0]["group"],
                           instances=len(records), classes=len(counts), **{c: counts[c] for c in CLASSES}))
    for g, records in partition(visits, "group").items():
        sets = {tuple(c for c in CLASSES if x[c]) for x in records}
        clusters.append(dict(split=records[0]["split"], group=g, images=len(records), class_sets=len(sets),
                             instances=sum(x["instances"] for x in records),
                             **{c: sum(x[c] for x in records) for c in CLASSES}))
    quartiles = np.quantile([x["relative_mask_area"] for x in instances if x["split"] == "train"], [.25, .5, .75])
    require(np.allclose(quartiles, Q, rtol=0, atol=1e-15), "TRAIN quartiles differ from frozen thresholds")
    return instances, visits, clusters, max(differences), quartiles.tolist()


def partition(rows, field):
    out = defaultdict(list)
    for row in rows:
        out[row[field]].append(row)
    return out


def quantile(rows, field, p):
    return float(np.quantile([r[field] for r in rows], p, method="linear"))


def counts(rows, field):
    return sorted(Counter(x[field] for x in rows).values(), reverse=True)


def concentration(rows, field, prefix):
    freq = counts(rows, field)
    n = len(rows)
    return {prefix+"s": len(freq), prefix+"_max": freq[0], prefix+"_mean": n/len(freq),
            prefix+"_top3": sum(freq[:3]), prefix+"_top3_share": sum(freq[:3])/n,
            prefix+"_top5": sum(freq[:5]), prefix+"_hhi": sum(x*x for x in freq) / n**2,
            prefix+"_inv_hhi": n**2 / sum(x*x for x in freq)}


def shift(rows, threshold):
    target = [x for x in rows if x["area640_px2"] < threshold]
    out = dict(train_class_q10_640=threshold, n=len(rows), below_q10=len(target), fraction=len(target)/len(rows),
               also_tiny=sum(x["size_bin"] == "tiny" for x in target))
    for name, key in (("image", "image_id"), ("group", "group")):
        blocks = partition(rows, key)
        below = Counter(x[key] for x in target)
        leave_one = [(len(target) - below[k])/(len(rows) - len(v)) for k, v in blocks.items() if len(v) < len(rows)]
        out.update({f"{name}_count": len(blocks), f"{name}s_below_q10": len(below),
                    f"{name}_top1_below_q10": sum(v for _, v in below.most_common(1)),
                    f"{name}_top5_below_q10": sum(v for _, v in below.most_common(5)),
                    f"{name}_equal_weight": sum(below[k]/len(v) for k, v in blocks.items())/len(blocks),
                    f"leave_one_{name}_min": min(leave_one, default=None),
                    f"leave_one_{name}_max": max(leave_one, default=None)})
    return out


def resolution(subset, stride):
    n = len(subset)
    return dict(stride=stride, grid_width=640//stride, instances=n,
                # Remove sub-micro-pixel rounding of normalized coordinates at exact stride boundaries.
                short_lt_1=sum(round(r["short640_px"], 6) < stride for r in subset),
                short_lt_2=sum(round(r["short640_px"], 6) < 2*stride for r in subset),
                area_lt_1=sum(r["area640_px2"] < stride**2 for r in subset),
                area_lt_4=sum(r["area640_px2"] < 4*stride**2 for r in subset),
                median_short_cells=quantile(subset, f"short_stride{stride}", .5),
                median_area_cells=quantile(subset, f"area_stride{stride}", .5))


def summarize(instances, visits, clusters):
    out = defaultdict(list)
    split_rows = partition(instances, "split")
    for split in SPLITS:
        current = split_rows[split]
        images = [r for r in visits if r["split"] == split]
        groups = [r for r in clusters if r["split"] == split]
        require(len(images) == (668 if split == "train" else 154), "Image count mismatch")
        require(tuple(Counter(x["class_id"] for x in current)[k] for k in range(7)) == COUNTS[split],
                "Class counts mismatch")
        out["population"].append(dict(split=split, images=len(images), instances=len(current), groups=len(groups),
                                      nonsingleton_groups=sum(r["images"] > 1 for r in groups),
                                      different_label_sets=sum(r["class_sets"] > 1 for r in groups),
                                      multiclass_images=sum(x["classes"] > 1 for x in images)))
        for unit, subset in (("image", images), ("group", groups)):
            for d, n in sorted(Counter(x["instances"] for x in subset).items()):
                out["density"].append(dict(split=split, unit=unit, instance_count=d, units=n,
                                           units_share=n/len(subset), instance_share=d*n/len(current)))
        for cls in (*CLASSES, "Overall"):
            base = dict(split=split, class_name=cls)
            rows = [r for r in current if cls in (r["class_name"], "Overall")]
            ref = [r for r in split_rows["train"] if cls in (r["class_name"], "Overall")]
            out["class_support"].append(dict(**base, instances=len(rows), instance_fraction=len(rows)/len(current),
                  image_coverage=len(counts(rows, "image_id"))/len(images), group_coverage=len(counts(rows, "group"))/len(groups),
                  **concentration(rows, "image_id", "image"), **concentration(rows, "group", "group")))
            q10 = quantile(ref, "area640_px2", .10)
            out["lower_tail"].append(dict(**base, **shift(rows, q10)))
            for feature in ("area_px2", "relative_area", "relative_mask_area", "area640_px2", "short_native_px",
                            "short640_px", "long640_px", "aspect_native", "aspect640", "fill", "box_other_fraction",
                            "probe_roi_short640_px", "probe_other_gt_fraction"):
                q = (0, 10, 25, 50, 75, 90, 100)
                values = [r[feature] for r in rows]
                out["geometry_quantiles"].append(dict(**base, feature=feature, n=len(rows), mean=float(np.mean(values)),
                      **{f"q{p}": v for p, v in zip(q, np.percentile(values, q, method="linear"))}))
            for w, h in sorted({(r["width"], r["height"]) for r in rows}):
                frame = [x for x in rows if (x["width"], x["height"]) == (w, h)]
                out["frame_sizes"].append(dict(**base, width=w, height=h, instances=len(frame),
                    images=len(counts(frame, "image_id")), groups=len(counts(frame, "group")),
                    below_q10=sum(x["area640_px2"] < q10 for x in frame),
                    tiny=sum(x["size_bin"] == "tiny" for x in frame),
                    fill_lt_25pct=sum(x["fill"] < .25 for x in frame),
                    short_lt_8px=sum(round(x["short640_px"], 6) < 8 for x in frame)))
            for band in (*BANDS, "all"):
                subset = [x for x in rows if band in (x["size_bin"], "all")]
                samples = counts(subset, "image_id")
                sources = counts(subset, "group")
                item = dict(**base, size_bin=band, instances=len(subset), within_class=len(subset)/len(rows),
                            images=len(samples), groups=len(sources), image_max=max(samples, default=0),
                            group_max=max(sources, default=0))
                if subset:
                    item.update(median_area640=quantile(subset, "area640_px2", .5),
                                median_short640=quantile(subset, "short640_px", .5),
                                median_fill=quantile(subset, "fill", .5), median_aspect=quantile(subset, "aspect_native", .5))
                    for stride in STRIDES:
                        out["feature_resolution"].append(dict(**base, size_bin=band, **resolution(subset, stride)))
                out["relative_size"].append(item)
            for tag, predicate in (
                ("area_below_train_q10", lambda x: x["area640_px2"] < q10),
                ("at_least_5_in_class", lambda x: x["same_class_count"] >= 5),
                ("at_least_5_in_image", lambda x: x["all_class_count"] >= 5),
                ("large_low_fill", lambda x: x["size_bin"] == "large" and x["fill"] < .5),
                ("relative_area_gt_10pct", lambda x: x["relative_area"] > .10),
                ("aspect_ge_5", lambda x: x["aspect_native"] >= 5),
                ("fill_lt_25pct", lambda x: x["fill"] < .25),
                ("other_gt_in_probe_roi", lambda x: x["probe_other_gt_fraction"] > 0)):
                hit = list(filter(predicate, rows))
                out["geometry_flags"].append(dict(**base, screening_rule=tag, instances=len(hit), share=len(hit)/len(rows),
                        images=len(counts(hit, "image_id")), groups=len(counts(hit, "group"))))
    # A change in input frame mix can partly explain marginal class-conditional geometry.
    # Keep all instances. Use the observed VAL strata weights only in this descriptive calculation.
    for cls in (*CLASSES, "Overall"):
        frames = {(r["split"], r["width"], r["height"]): r for r in out["frame_sizes"] if r["class_name"] == cls}
        tr, va = ([r for (s, w, h), r in frames.items() if s == split] for split in SPLITS)
        n1, n2 = (sum(r["instances"] for r in block) for block in (tr, va))
        for key in ("below_q10", "tiny", "fill_lt_25pct", "short_lt_8px"):
            p1 = sum(r[key] for r in tr) / n1
            p2 = sum(r[key] for r in va) / n2
            mix = 0
            for r in va:
                source = frames["train", r["width"], r["height"]]
                mix += (r["instances"]/n2) * (source[key]/source["instances"])
            out["frame_mix"].append(dict(class_name=cls, screening_rule=key, train=p1, val=p2,
                                         train_at_val_frame_weights=mix,
                                         mix_difference_pp=100*(mix-p1), within_frame_difference_pp=100*(p2-mix)))
    return out


def extremal_recall(sizes, tp):
    # A TP assigned to a group of size k adds 1/k to the sum of within-group recalls.
    # Fill groups in descending/ascending size order for the sharp lower/upper bound.
    score = 0.0
    for n in sizes:
        used = min(n, tp)
        score += used / n
        tp -= used
    require(tp == 0, "Inconsistent TP count")
    return score / len(sizes)


def bounds(sizes, tp):
    require(0 <= tp <= sum(sizes) and sizes == sorted(sizes, reverse=True), "Invalid capacities")
    if not sizes:
        return {}
    take = 0 if tp == 0 else int(np.searchsorted(np.cumsum(sizes), tp) + 1)
    upper, left = sizes[0], sum(sizes[1:])
    lo = extremal_recall(sizes, tp)
    hi = extremal_recall(sizes[::-1], tp)
    require(lo - 1e-12 <= tp / sum(sizes) <= hi + 1e-12, "Invalid equal-weight bound")
    return dict(max_gt=upper, max_unit_fn_min=max(0, upper - tp), max_unit_fn_max=min(upper, sum(sizes)-tp),
                other_units_fn_min=max(0, left - tp), other_units_fn_max=min(left, sum(sizes)-tp),
                completely_missed_units_min=max(0, len(sizes) - tp), completely_missed_units_max=len(sizes)-take,
                equal_weight_recall_min=lo, equal_weight_recall_max=hi)


def fixed_point(instances):
    data = table(SIZE_TABLE.read_bytes(), SIZE_HASH)
    out = []
    for x in data:
        if (x["span"], x["architecture"], x["prediction_view"], x["role"], x["mode"]) != (
                "E200_LAST", "yolo26", "one_to_many", "MASTER", "STANDARD"):
            continue
        cls, size, tp = x["class"], x["size_bin"], int(x["mask_tp"])
        subset = [r for r in instances if r["split"] == "val" and r["size_bin"] == size
                  and cls in (r["class_name"], "Overall")]
        require(len(subset) == int(x["gt"]) == tp + int(x["mask_fn"]), "Phase 5 support differs")
        for label, key in (("group", "group"), ("image", "image_id")):
            freq = counts(subset, key)
            out.append(dict(arm=x["arm"], class_name=cls, size_bin=size, gt=len(subset), tp=tp,
                            fn=len(subset)-tp, unit=label, units=len(freq), **bounds(freq, tp)))
    require(len(out) == 3*8*4*2, "Incomplete Phase 5 table")
    return out


def save(directory, name, rows):
    with (directory / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for r in rows for key in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", type=Path, required=True, help="Phase 1 probe-01/results")
    parser.add_argument("--geometry", type=Path, required=True, help="identity.py output geometry.csv")
    parser.add_argument("--private", type=Path, required=True, help="Same private directory as distribution_val_groups.py")
    parser.add_argument("--output", type=Path, default=ROOT / "results/pcss_phase6/distribution")
    args = parser.parse_args()
    require(not args.private.resolve().is_relative_to(ROOT), "Private inputs and output must remain outside Git")
    hist = args.private / "val_gt_instance_audit.csv"
    rows, images, clusters, deviation, quartiles = read_geometry(args.geometry, args.roi, hist)
    results = summarize(rows, images, clusters)
    results["val_fixed_bounds"] = fixed_point(rows)
    receipt = dict(phase1_roi_sha256=ROI_HASH, exp02_2_val_sha256=AUDIT_HASH,
                   phase5_sizes_sha256=SIZE_HASH, geometry_sha256=sha256(args.geometry.read_bytes()).hexdigest(),
                   validated_area_rows=len(rows), max_abs_area640_delta=deviation, validated_val_raster_and_groups=296,
                   train_raster_quartiles=quartiles, population=results["population"],
                   versions=dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__))
    print(json.dumps(receipt, indent=2))
    from distribution_figures import plot
    args.output.mkdir(parents=True, exist_ok=False)
    for name, values in results.items():
        save(args.output, name, values)
    for name, values in (("instances", rows), ("images", images), ("groups", clusters)):
        save(args.private, name, values)
    (args.output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    plot(results, args.output, CLASSES, SPLITS)
    print("Private distributions and aggregate tables, figures and verification saved.")


if __name__ == "__main__":
    main()
