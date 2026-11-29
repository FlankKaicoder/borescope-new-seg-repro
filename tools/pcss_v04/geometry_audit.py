"""Read the frozen EXP18 pair cohort and audit candidate PCSS ROI geometry.

This script reads TRAIN metadata and the existing ALIGNED assets. It loads no
model, makes no registration, and writes only new audit artifacts.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import secrets
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image, ImageDraw


PROJECT = Path(__file__).resolve().parents[2]
ANCHOR_REL = "results/exp18_cpu/storage_v2/coverage/partner_diversity_by_anchor.csv"
ANCHOR_SHA = "fe8abca2add95db5280dec677c23f9dda0fa267f4ebbf1b3a62479bff1e72d66"
PAIR_FILE = "j2_521_formal_trusted_pair_manifest.json"
TRAIN_FILE = "native_train_identity.json"
PAIR_SHA = "fe6a36601c6c8d90cfddfc19ab58335552c18653b66f3535e84c97b4c222dc22"
TRAIN_SHA = "289848daad87bbb8601251a88305d58dd48f41963f7d6adff0c4777603b14c4e"
CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "corrosion")
SIZES = (16, 28)
FRAME = 640
STRIDE = 4
EXPANSION = 1.3
SF = FRAME // STRIDE


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def assert_sha(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Input SHA-256 differs: {path}")
    return actual


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def public_geometry(row):
    """Keep dimensional statistics while omitting exact frame positions."""
    coordinate_prefixes = ("gt_", "expanded_", "clipped_", "crop_", "proto_x", "proto_y")
    frame_position = ("letterbox_left", "letterbox_top")
    return {k:v for k,v in row.items() if not k.startswith(coordinate_prefixes) and k not in frame_position}


def polygon_mask(size, points):
    mask = Image.new("1", size)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in points], fill=1)
    return np.asarray(mask, dtype=bool)


def read_valid(path, size):
    with Image.open(path) as opened:
        if opened.size != size or opened.mode not in ("1", "L"):
            raise ValueError(f"Invalid existing Valid mask format or shape: {path}")
        array = np.asarray(opened)
    if not np.isin(array, [0, 1, 255]).all():
        raise ValueError(f"Existing Valid mask is not binary: {path}")
    return array != 0


def letterbox(width, height):
    gain = min(FRAME / width, FRAME / height)
    resized_w, resized_h = round(width * gain), round(height * gain)
    left = round((FRAME - resized_w) / 2 - .1)
    top = round((FRAME - resized_h) / 2 - .1)
    return resized_w, resized_h, left, top, resized_w / width, resized_h / height


def lift_mask(mask, resized, pad):
    # Nearest centre with an actual rounded resize dimension, no colour data.
    height, width = mask.shape
    resized_w, resized_h = resized
    left, top = pad
    y = np.floor((np.arange(resized_h)+.5) * height/resized_h).astype(int)
    x = np.floor((np.arange(resized_w)+.5) * width/resized_w).astype(int)
    canvas = np.zeros((FRAME, FRAME), dtype=bool)
    canvas[top:top+resized_h, left:left+resized_w] = mask[np.ix_(y, x)]
    return canvas


def to_feature_coverage(canvas):
    return canvas.reshape(SF, STRIDE, SF, STRIDE).mean(axis=(1, 3))


def roi_sample_coordinates(box, size, offsets):
    x0,y0,x1,y1 = box
    bins = np.arange(size, dtype=float)[:, None] + np.asarray(offsets, dtype=float)
    return x0 + bins * (x1-x0)/size, y0 + bins * (y1-y0)/size


def aligned_roi(feature, box, size):
    """CPU aligned=True, ratio=2 ROIAlign on 160x160 diagnostic mask coverage."""
    x,y = roi_sample_coordinates(box, size, (.25,.75))
    # The supplied box is in feature coordinates. The half-cell shift is the
    # aligned=True convention; torchvision clamps the near-border samples.
    x = np.clip(x.ravel()-.5, 0, SF-1)
    y = np.clip(y.ravel()-.5, 0, SF-1)
    xi, yi = x.astype(int), y.astype(int)
    xj, yj = np.minimum(xi+1,SF-1), np.minimum(yi+1,SF-1)
    a, b = x-xi, y-yi
    sampled = ((1-b[:,None]) * ((1-a)*feature[np.ix_(yi,xi)] + a*feature[np.ix_(yi,xj)])
               + b[:,None] * ((1-a)*feature[np.ix_(yj,xi)] + a*feature[np.ix_(yj,xj)]))
    return sampled.reshape(size, 2, size, 2).mean(axis=(1,3))


def inspect_roi(target, other, valid_a, valid_n, width, height, points):
    original = np.vstack((points.min(axis=0), points.max(axis=0))).ravel()
    center = (original[:2] + original[2:]) / 2
    radius = (original[2:] - original[:2]) * (EXPANSION/2)
    expanded = np.concatenate((center-radius, center+radius))
    clipped = np.clip(expanded, 0, [width,height,width,height])
    x0,y0,x1,y1 = clipped
    xlo,ylo = np.floor(clipped[:2]).astype(int)
    xhi,yhi = np.ceil(clipped[2:]).astype(int)
    crop = np.s_[ylo:yhi, xlo:xhi]
    clipped_w, clipped_h = x1-x0,y1-y0
    assert clipped_w > 0 and clipped_h > 0
    resized_w,resized_h,left,top,sx,sy = letterbox(width,height)
    roi640 = clipped*np.array([sx,sy,sx,sy]) + [left,top,left,top]
    feature_box = roi640/STRIDE
    strict_valid = valid_a & valid_n
    target_crop, other_crop, valid_crop = target[crop], other[crop], strict_valid[crop]
    target_count = int(target_crop.sum())
    valid_count = int(valid_crop.sum())
    full_targ = int(target.sum())
    assert full_targ > 0 and target_count == full_targ
    valid_target_count = int(np.count_nonzero(target_crop & valid_crop))
    strict_clip_area_ratio = (clipped_w*clipped_h)/((expanded[2]-expanded[0])*(expanded[3]-expanded[1]))
    coords = {
        "frame_width":width, "frame_height":height, "roi_extra_factor":EXPANSION,
        **{f"gt_{k}":round(float(v),8) for k,v in zip(("x0","y0","x1","y1"),original)},
        **{f"expanded_{k}":round(float(v),8) for k,v in zip(("x0","y0","x1","y1"),expanded)},
        **{f"clipped_{k}":round(float(v),8) for k,v in zip(("x0","y0","x1","y1"),clipped)},
        **{f"crop_{k}":int(v) for k,v in zip(("x0","y0","x1","y1"),(xlo,ylo,xhi,yhi))},
        "source_roi_width":float(clipped_w), "source_roi_height":float(clipped_h),
        **{f"clip_{k}":bool(v) for k,v in zip(("left","top","right","bottom"),np.abs(expanded-clipped)>1e-9)},
        "frame_clipped":bool(strict_clip_area_ratio < 1-1e-9),
        "roi_nominal_area_lost_fraction":float(1-strict_clip_area_ratio),
        "roi_crop_pixels":target_crop.size, "roi_target_pixels":target_count, "roi_target_valid_pixels":valid_target_count,
        "roi_target_area_fraction":target_count/target_crop.size,
        "roi_target_fraction_of_common_valid":valid_target_count/valid_count if valid_count else None,
        "roi_target_valid_fraction":valid_target_count/target_count,
        "roi_source_valid_pixels":int(valid_a[crop].sum()), "roi_pseudo_valid_pixels":int(valid_n[crop].sum()),
        "roi_common_valid_pixels":valid_count, "roi_common_valid_fraction":valid_count/target_crop.size,
        "roi_other_gt_pixels":int(other_crop.sum()),
        "roi_other_gt_valid_pixels":int(np.count_nonzero(other_crop & valid_crop)),
        "roi_other_gt_area_fraction":float(other_crop.mean()),
        "roi_target_other_gt_overlap_pixels":int(np.count_nonzero(target_crop & other_crop)),
        "letterbox_resized_width":resized_w, "letterbox_resized_height":resized_h, "letterbox_left":left, "letterbox_top":top,
        "letterbox_scale_x":sx, "letterbox_scale_y":sy,
        **{f"proto_{k}":float(v) for k,v in zip(("x0","y0","x1","y1"),feature_box)},
        "proto_roi_width":float(feature_box[2]-feature_box[0]), "proto_roi_height":float(feature_box[3]-feature_box[1]),
    }
    coords["proto_short_side"] = min(coords["proto_roi_width"],coords["proto_roi_height"])
    target_feature, other_feature, valid_feature = (
        to_feature_coverage(lift_mask(mask,(resized_w,resized_h),(left,top))) for mask in (target,other,strict_valid)
    )
    coords["target_proto_nonzero_cells"] = int(np.count_nonzero(target_feature))
    coords["target_proto_cells_all_valid"] = int(np.count_nonzero((target_feature>0) & (valid_feature==1)))
    coords["target_proto_effective_cells"] = float(target_feature.sum())
    renders = {"crop":np.where(valid_crop, np.where(other_crop,2,np.where(target_crop,1,0)),3)}
    for size in SIZES:
        x,y = roi_sample_coordinates(clipped,size,(.5,))
        idx = np.ix_(y.ravel().astype(int), x.ravel().astype(int))
        # Direct categorical labels preserve original raster. The corresponding
        # Proto support diagnostics below examine lower-resolution features.
        center_fg, center_other, center_valid = target[idx], other[idx], strict_valid[idx]
        center_supervised = center_fg & center_valid & ~center_other
        prefix = f"s{size}_"
        coords.update({
            prefix+"center_fg":int(center_fg.sum()),
            prefix+"center_fg_eligible":int(center_supervised.sum()),
            prefix+"center_ignore":int(np.count_nonzero(~center_valid | center_other)),
        })
        occupancy = aligned_roi(target_feature, feature_box, size)
        valid_lattice = aligned_roi((valid_feature==1).astype(float), feature_box, size)
        other_lattice = aligned_roi(other_feature, feature_box, size)
        fg_dense = occupancy >= .5
        support = (valid_lattice >= 1-1e-10) & (other_lattice <= 1e-10)
        coords.update({
            prefix+"aligned_nonzero_occupancy":int(np.count_nonzero(occupancy>1e-10)),
            prefix+"aligned_occupancy_sum":float(occupancy.sum()),
            prefix+"aligned_fg_ge_half":int(fg_dense.sum()),
            prefix+"aligned_fg_ge_half_eligible":int(np.count_nonzero(fg_dense&support)),
            prefix+"aligned_ignore_strict":int(np.count_nonzero(~support)),
        })
        renders[f"center_{size}"] = np.where(center_valid,np.where(center_other,2,np.where(center_fg,1,0)),3)
        renders[f"aligned_{size}"] = occupancy
    return coords, renders, crop


def describe(values):
    result = np.asarray(values,dtype=float)
    return {"min":float(result.min()), "p10":float(np.quantile(result,.1)), "median":float(np.median(result)), "max":float(result.max())}


def summarize(rows):
    metrics = ("roi_target_area_fraction", "roi_target_fraction_of_common_valid", "roi_common_valid_fraction",
               "roi_target_valid_fraction", "proto_roi_width", "proto_roi_height", "proto_short_side",
               "target_proto_effective_cells")
    output = []
    for group in ("ALL_497", *CLASSES):
        subset = rows if group == "ALL_497" else [r for r in rows if r["class"] == group]
        item = {
            "class":group, "instances":len(subset), "paired_exposures":sum(r["paired_exposures"] for r in subset),
            "frame_clipped_instances":sum(r["frame_clipped"] for r in subset),
            "roi_other_gt_instances":sum(r["roi_other_gt_pixels"]>0 for r in subset),
            "target_other_gt_instances":sum(r["roi_target_other_gt_overlap_pixels"]>0 for r in subset),
            "roi_common_valid_incomplete_instances":sum(r["roi_common_valid_fraction"]<1 for r in subset),
            "target_common_valid_incomplete_instances":sum(r["roi_target_valid_fraction"]<1 for r in subset),
            "proto_short_side_lt_one_instances":sum(r["proto_short_side"]<1 for r in subset),
            "target_feature_partial_invalid_instances":sum(r["target_proto_nonzero_cells"]!=r["target_proto_cells_all_valid"] for r in subset),
        }
        for metric in metrics:
            for key, value in describe([r[metric] for r in subset if r[metric] is not None]).items():
                item[f"{metric}_{key}"] = value
        for size in SIZES:
            for field in ("center_fg", "center_fg_eligible", "aligned_nonzero_occupancy", "aligned_fg_ge_half", "aligned_fg_ge_half_eligible"):
                key = f"s{size}_{field}"
                values = [r[key] for r in subset]
                count = sum(v>0 for v in values)
                item[f"{key}_survival_count"] = count
                item[f"{key}_survival_fraction"] = count/len(subset)
                item[f"{key}_instances_with_1_to_3_pixels"] = sum(0<v<4 for v in values)
                for stat,value in describe(values).items():
                    item[f"{key}_{stat}"] = value
        for field in ("center_fg", "center_fg_eligible", "aligned_fg_ge_half", "aligned_fg_ge_half_eligible"):
            x,y = f"s16_{field}",f"s28_{field}"
            item[f"{field}_only_16"] = sum(r[x]>0 and r[y]==0 for r in subset)
            item[f"{field}_only_28"] = sum(r[x]==0 and r[y]>0 for r in subset)
        output.append(item)
    return output


def verify_asset(path, expected, cache):
    if path not in cache:
        cache[path] = assert_sha(path, expected)
    assert cache[path] == expected


def plot_errors(out, rows, renders):
    below = [r for r in rows if not r["s16_aligned_fg_ge_half"] and not r["s28_aligned_fg_ge_half"]]
    rules = (
        ("Thinnest Proto ROI", lambda r:(r["proto_short_side"],r["audit_id"])),
        ("Most other GT in ROI", lambda r:(-r["roi_other_gt_area_fraction"],r["audit_id"])),
        ("Lowest common Valid", lambda r:(r["roi_common_valid_fraction"],r["audit_id"])),
        ("Most ROI lost to frame", lambda r:(-r["roi_nominal_area_lost_fraction"],r["audit_id"])),
        ("Lowest remaining foreground at 16", lambda r:(r["s16_center_fg_eligible"], r["s16_aligned_fg_ge_half_eligible"],r["audit_id"])),
    )
    chosen = [("No bin reaches 0.5 at either size",r) for r in below[:1]]
    for title, key in rules:
        selected = min((r for r in rows if r["audit_id"] not in {v["audit_id"] for _,v in chosen}),key=key)
        chosen.append((title,selected))
    fig, ax = plt.subplots(len(chosen), 5, figsize=(13, 12), layout="constrained")
    palette = ListedColormap(["#f2f3f5","#d04b59","#cf9621","#5c6878"])
    for i,(title,row) in enumerate(chosen):
        views = renders[row["audit_id"]]
        for j,(key,label) in enumerate((("crop","Source geometry"),("center_16","16x16 center labels"),
                ("center_28","28x28 center labels"),("aligned_16","16x16 ROIAlign occupancy"),("aligned_28","28x28 ROIAlign occupancy"))):
            panel = ax[i,j]
            style = dict(cmap=palette,vmin=0,vmax=3) if j<3 else dict(cmap="magma",vmin=0,vmax=1)
            panel.imshow(views[key],interpolation="nearest",**style)
            panel.set_xticks([])
            panel.set_yticks([])
            if i==0:
                panel.set_title(label,fontsize=9)
            if j==0:
                panel.set_ylabel(f"{title}\n{row['audit_id']} | {row['class']}",fontsize=8)
            if j in (1,2):
                size = SIZES[j-1]
                panel.set_xlabel(f"{row[f's{size}_center_fg_eligible']} eligible foreground bins",fontsize=8)
            if j in (3,4):
                size = SIZES[j-3]
                panel.set_xlabel(f"{row[f's{size}_aligned_fg_ge_half']} bins >= 0.5 occupancy",fontsize=8)
    fig.suptitle("PCSS v0.4 | representative geometry exceptions on frozen TRAIN\nRed target, gold other GT, slate invalid, light remaining context. Occupancy ranges from 0 to 1.")
    for ext in ("png","svg"):
        fig.savefig(out/f"geometry_exceptions.{ext}",dpi=165,bbox_inches="tight")
    plt.close(fig)
    return [dict(reason=t,audit_id=r["audit_id"],class_name=r["class"]) for t,r in chosen]


def plot_summary(out, rows):
    fig, axes = plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
    labels = ["Burn","Crack","Dent","Material\nmissing","Tears","corrosion"]
    area = [[100*r["roi_target_area_fraction"] for r in rows if r["class"]==c] for c in CLASSES]
    axes[0].boxplot(area,tick_labels=labels,showfliers=True)
    axes[0].set_ylabel("Target / clipped ROI area (%)")
    feature = [[r["proto_short_side"] for r in rows if r["class"]==c] for c in CLASSES]
    axes[1].boxplot(feature,tick_labels=labels,showfliers=True)
    axes[1].set_ylabel("Short side of ROI in Proto cells")
    axes[1].set_yscale("log")
    axes[1].axhline(1,color="grey",lw=1)
    for c,label in zip(CLASSES,labels):
        selected = [r for r in rows if r["class"]==c]
        axes[2].scatter([r["s16_center_fg_eligible"] for r in selected],
                        [r["s28_center_fg_eligible"] for r in selected],s=13,alpha=.55,label=label.replace('\n',' '))
    axes[2].set_xlabel("16x16 foreground bins")
    axes[2].set_ylabel("28x28 foreground bins")
    axes[2].set_title("Center labels after Valid / other GT mask",fontsize=9)
    axes[2].legend(fontsize=7,loc="lower right")
    for ax in axes:
        ax.grid(axis="y",alpha=.2)
    for ax in axes[:2]:
        ax.tick_params(axis="x",labelrotation=30,labelsize=8)
    fig.suptitle("PCSS v0.4 | 497 paired TRAIN Polygons, one row per instance")
    for ext in ("png","svg"):
        fig.savefig(out/f"geometry_summary.{ext}",dpi=165,bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-metadata", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, default=PROJECT/ANCHOR_REL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    parser.add_argument("--private-order-seed", type=Path,
                        help="Optional 32-byte seed from a prior private delivery to reproduce audit row IDs")
    args = parser.parse_args()
    private_root = (PROJECT/"private_assets").resolve()
    if not args.private_output.resolve().is_relative_to(private_root):
        raise ValueError("Exact source/Polygon join must stay under ignored private_assets/")
    for target in (args.output,args.private_output):
        if target.exists():
            raise FileExistsError(f"Preserve existing output: {target}")

    start = time.perf_counter()
    pair_path, train_path = args.train_metadata/PAIR_FILE, args.train_metadata/TRAIN_FILE
    assert_sha(args.ledger,ANCHOR_SHA)
    assert_sha(pair_path,PAIR_SHA)
    assert_sha(train_path,TRAIN_SHA)
    pair_catalog, train_catalog = read_json(pair_path),read_json(train_path)
    assert pair_catalog["native_train_identity_sha256"] == TRAIN_SHA
    assert pair_catalog["count"] == 521
    manifest = {row["polygon_id"]:row for row in pair_catalog["records"]}
    source_map = {row["source_id"]:row for row in train_catalog["sources"]}
    ledger = read_csv(args.ledger)
    assert len(ledger)==521 and set(manifest)=={row["polygon_id"] for row in ledger}
    assert {row["arm"] for row in ledger}=={"a1_shuffled"}
    cohort = [row for row in ledger if int(row["aux_exposures"])>0]
    assert len(cohort)==497 and sum(int(row["aux_exposures"]) for row in cohort)==22437
    # Keep the source-ID mapping and the random order seed private. The seed
    # affects row order only and never affects cohort membership or statistics.
    order_seed = args.private_order_seed.read_bytes() if args.private_order_seed else secrets.token_bytes(32)
    assert len(order_seed) == 32
    cohort = sorted(cohort,key=lambda row:hashlib.sha256(order_seed+row["polygon_id"].encode()).digest())
    rows,renders,private_join = [],{},[]
    asset_cache = {}
    image_sizes = {}
    for index,anchor in enumerate(cohort,1):
        audit_id = f"R{index:03d}"
        record = manifest[anchor["polygon_id"]]
        source = source_map[record["source_id"]]
        assert record["split"]==source["split"]=="train"
        assert record["asset_type"]=="ALIGNED" and record["mapping_verified"] and record["support_complete"]
        assert record["source_to_n"]==np.eye(3).tolist()
        assert record["source_coordinates"]==record["n_coordinates"]
        assert record["source_size"]==record["n_size"]==source["source_size"]
        assert anchor["source_id"]==record["source_id"] and anchor["group_id"]==record["group_id"]==source["group_id"]
        assert int(anchor["class_id"])==record["class_id"] and anchor["class"]==record["class_name"]
        assert record["a_sha256"]==source["a_sha256"] and record["annotation_sha256"]==source["annotation_sha256"]
        assert Path(record["annotation_path"]) == Path(source["annotation_path"])
        label = source["native_labels"][record["native_label_ordinal"]]
        assert label["polygon_id"]==record["polygon_id"] and label["class_id"]==record["class_id"]
        assert label["coordinates"]==record["source_coordinates"] and label["native_label_line"]==record["native_label_line"]
        size = tuple(record["source_size"])
        fields = (("a_path","a_sha256"),("n_path","n_sha256"),("source_valid_mask_path","source_valid_mask_sha256"),
                  ("n_valid_mask_path","n_valid_mask_sha256"),("annotation_path","annotation_sha256"))
        for path_key,sha_key in fields:
            path = Path(record[path_key])
            verify_asset(path, record[sha_key],asset_cache)
            if path_key in ("a_path","n_path") and path not in image_sizes:
                # Reading headers only. Never decode the photo pixels.
                with Image.open(path) as image:
                    image_sizes[path] = image.size
            if path_key in ("a_path","n_path"):
                assert image_sizes[path] == size
        points = np.asarray(record["source_coordinates"],dtype=float)
        target = polygon_mask(size,points)
        other = np.zeros(target.shape,dtype=bool)
        other_labels = []
        for other_label in source["native_labels"]:
            if other_label["polygon_id"]!=label["polygon_id"]:
                other_mask = polygon_mask(size,other_label["coordinates"])
                other |= other_mask
                other_labels.append((other_label["polygon_id"],other_mask))
        valid_a = read_valid(Path(record["source_valid_mask_path"]),size)
        valid_n = read_valid(Path(record["n_valid_mask_path"]),size)
        geo, render, crop = inspect_roi(target,other,valid_a,valid_n,*size,points)
        intersections = [key for key, mask in other_labels if mask[crop].any()]
        rows.append({"audit_id":audit_id,"class":record["class_name"],"paired_exposures":int(anchor["aux_exposures"]),
                     "other_gt_polygons_in_roi":len(intersections),**geo})
        renders[audit_id] = render
        private_join.append({"audit_id":audit_id,"polygon_id":record["polygon_id"],"source_id":record["source_id"],
                             "group_id":record["group_id"],"other_gt_polygon_ids":"|".join(intersections)})
    args.output.mkdir(parents=True)
    args.private_output.mkdir(parents=True)
    summary = summarize(rows)
    write_csv(args.output/"geometry_instances.csv",[public_geometry(row) for row in rows])
    write_csv(args.output/"geometry_by_class.csv",summary)
    write_csv(args.private_output/"geometry_instances_identity_join.csv",
              [{**identified, **full} for identified,full in zip(private_join,rows,strict=True)])
    (args.private_output/"private_order_seed.bin").write_bytes(order_seed)
    exceptions = plot_errors(args.output,rows,renders)
    plot_summary(args.output,rows)
    logging = {
        "status":"GEOMETRY_497_COMPLETE",
        "geometry_cohort":"frozen EXP18 anchors with positive aux_exposures",
        "instances":len(rows),"distinct_sources":len({row["source_id"] for row in private_join}),
        "distinct_groups":len({row["group_id"] for row in private_join}),
        "paired_exposures":sum(r["paired_exposures"] for r in rows),
        "input_sha256":{"EXP18_anchor_ledger":ANCHOR_SHA,"pair_manifest":PAIR_SHA,"native_train_identity":TRAIN_SHA},
        "unique_source_bytes_verified":len(asset_cache),"image_headers_verified":len(image_sizes),
        "private_instance_csv_sha256":sha(args.private_output/"geometry_instances_identity_join.csv"),
        "decoded_A_or_N_rgb_images":0,
        "fixed_scoped_transforms":{"roi_gt_bbox_factor":EXPANSION,"input_letterbox":[FRAME,FRAME],
                                   "proto_stride":STRIDE,"output_sizes":list(SIZES),"analysis_only":True},
        "labels":"Pillow original-grid float Polygon fill; center hard labels sample containing original pixel; other GT and non-common-Valid bins excluded in eligible statistics",
        "diagnostic_alignment":"Area coverage on 160x160 from 4x4 source support in 640 letterbox; aligned=True, ratio=2 ROIAlign; nominal foreground if occupancy >=0.5; supplementary strict support excludes any other GT coverage or not fully valid contributing Proto cells",
        "counts_by_class":summary,"exceptions":exceptions,"elapsed_seconds":time.perf_counter()-start,
        "new_training":0,"new_model_calls":0,"VAL":0,"TEST":0,"new_generation":0,"new_registration":0,"new_label_review":0,
        "roi_size_frozen":False,
    }
    write_json(args.output/"geometry_summary.json",logging)
    print(json.dumps({key:logging[key] for key in ("status","instances","distinct_sources","distinct_groups","elapsed_seconds")},ensure_ascii=False))


if __name__ == "__main__":
    main()
