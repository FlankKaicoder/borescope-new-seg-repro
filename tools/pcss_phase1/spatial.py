"""Matched TRAIN-only response maps from frozen Phase 1 MASTER features."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import secrets

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from tools.exp18.data import load_runtime_config
from tools.pcss_v04 import geometry_audit as frozen
from .features import FrozenFeatures, LAYERS, letterbox_rgb


SIZE = 32
BATCH = 8
SHIFT = .25
SIZE_CALIPER = 2.5
ASPECT_CALIPER = 1.25
CONDITIONS = ("same_source", "shuffled", "shifted")
REGIONS = ("foreground", "interior", "boundary", "background")
MODELS = {"j1": "J1", "pilot_a": "Pilot-A", "pilot_an": "AN-FP32"}
TITLES = {"p2": "Backbone P2", "p3": "Neck P3", "proto_cv2": "Proto.cv2", "rgb": "Input RGB"}
COLORS = ("#00756c", "#a14b13", "#6853a4")
FRAC = (np.arange(SIZE, dtype=np.float32) + .5) / SIZE
ROI_GRID = np.stack(np.meshgrid(FRAC, FRAC), axis=-1)


@dataclass
class Pair:
    identity: str
    group: str
    source: str
    class_name: str
    paths: dict[str, Path]
    normal_sha: str
    width: int
    height: int
    box: np.ndarray
    coordinates: np.ndarray
    points: np.ndarray
    distances: np.ndarray
    other: np.ndarray
    canvas_valid: dict[str, np.ndarray]
    exposures: int

    @property
    def side(self):
        return self.box[2:] - self.box[:2]


@dataclass
class Comparison:
    pair: Pair
    donor: Pair | None
    eligibility: np.ndarray
    base_valid: np.ndarray
    shifted_points: np.ndarray
    shift_direction: str
    shift_xy: np.ndarray


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    require(bool(rows), f"Cannot write an empty table: {path.name}")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def polygon_distances(contour, points):
    contour = np.ascontiguousarray(contour, dtype=np.float32)
    return np.fromiter((cv2.pointPolygonTest(contour, (float(x), float(y)), True)
                        for x, y in points.reshape(-1, 2)), dtype=np.float32, count=SIZE * SIZE).reshape(SIZE, SIZE)


def read_cohort(metadata_root, train_root):
    ledger_path = frozen.PROJECT / frozen.ANCHOR_REL
    frozen.assert_sha(ledger_path, frozen.ANCHOR_SHA)
    pair_path = metadata_root / frozen.PAIR_FILE
    train_path = metadata_root / frozen.TRAIN_FILE
    runtime = load_runtime_config()["runtime_assets"]
    frozen.assert_sha(pair_path, frozen.PAIR_SHA)
    frozen.assert_sha(train_path, frozen.TRAIN_SHA)
    ledger = frozen.read_csv(ledger_path)
    catalog = frozen.read_json(pair_path)
    train = frozen.read_json(train_path)
    manifest = {row["polygon_id"]: row for row in catalog["records"]}
    sources = {row["source_id"]: row for row in train["sources"]}
    require(catalog["native_train_identity_sha256"] == frozen.TRAIN_SHA and len(sources) == 668
            and catalog["count"] == len(manifest) == len(ledger) == 521
            and set(manifest) == {row["polygon_id"] for row in ledger}
            and {row["arm"] for row in ledger} == {"a1_shuffled"}, "Frozen TRAIN cohort identity differs")
    for source in sources.values():
        require(source["split"] == "train", "Non-TRAIN metadata encountered")
    selected = sorted((row for row in ledger if int(row["aux_exposures"]) > 0), key=lambda row: row["polygon_id"])
    require(len(selected) == 497 and sum(int(row["aux_exposures"]) for row in selected) == 22437,
            "Frozen paired Polygon counts differ")
    asset_hashes = {}
    masks = {}
    pairs = []
    for anchor in selected:
        record = manifest[anchor["polygon_id"]]
        source = sources[record["source_id"]]
        require(record["split"] == "train" and record["asset_type"] == "ALIGNED" and record["mapping_verified"]
                and record["support_complete"] and record["source_to_n"] == np.eye(3).tolist()
                and record["source_coordinates"] == record["n_coordinates"]
                and record["source_size"] == record["n_size"] == source["source_size"], "Invalid or unverified ALIGNED pair")
        require(anchor["source_id"] == record["source_id"] and anchor["group_id"] == record["group_id"] == source["group_id"]
                and int(anchor["class_id"]) == record["class_id"] and anchor["class"] == record["class_name"]
                and record["a_sha256"] == source["a_sha256"] and record["annotation_sha256"] == source["annotation_sha256"]
                and record["annotation_path"] == source["annotation_path"], "Frozen pair and native source identity differ")
        label = source["native_labels"][record["native_label_ordinal"]]
        require(label["polygon_id"] == record["polygon_id"] and label["class_id"] == record["class_id"]
                and label["coordinates"] == record["source_coordinates"] and label["native_label_line"] == record["native_label_line"],
                "Frozen native Polygon identity differs")

        image_rel = Path(source["native_image_relative"])
        label_rel = Path(source["native_label_relative"])
        require(image_rel.parts[:2] == ("images", "base") and label_rel.parts[:2] == ("labels", "base")
                and len(image_rel.parts) == len(label_rel.parts) == 3, "Asset is outside frozen TRAIN native paths")
        hashes = {key: record[f"{key}_sha256"] for key in ("a", "n", "source_valid_mask", "n_valid_mask")}
        hashes["label"] = source["label_sha256"]
        paths = {"a": train_root / image_rel, "label": train_root / label_rel}
        paths.update({key: Path(runtime[hashes[key]]) for key in ("n", "source_valid_mask", "n_valid_mask")})
        for key, path in paths.items():
            require(not any(token.lower() == "test" for token in path.resolve(strict=True).parts), "Asset path includes TEST")
            frozen.verify_asset(path, hashes[key], asset_hashes)
        require(paths["label"].read_text(encoding="utf-8").splitlines() ==
                [row["native_label_line"] for row in source["native_labels"]], "Materialized TRAIN label differs")
        width, height = record["source_size"]
        resized_w, resized_h, left, top, sx, sy = frozen.letterbox(width, height)
        for kind in ("source_valid_mask", "n_valid_mask"):
            path = paths[kind]
            if path not in masks:
                valid = frozen.read_valid(path, (width, height))
                masks[path] = frozen.lift_mask(valid, (resized_w, resized_h), (left, top))
        points = np.asarray(record["source_coordinates"], dtype=np.float32)
        lo, hi = points.min(axis=0), points.max(axis=0)
        center = (hi + lo) * .5
        radius = (hi - lo) * (.5 * frozen.EXPANSION)
        source_box = np.clip(np.r_[center - radius, center + radius], 0, [width, height] * 2)
        require(np.all(source_box[2:] > source_box[:2]), "Frozen Polygon ROI has no area")
        source_points = source_box[:2] + ROI_GRID * (source_box[2:] - source_box[:2])
        distances = polygon_distances(points * [sx, sy], source_points * [sx, sy])
        other = np.zeros((SIZE, SIZE), dtype=bool)
        for neighbor in source["native_labels"]:
            if neighbor["polygon_id"] != record["polygon_id"]:
                other |= polygon_distances(neighbor["coordinates"], source_points) >= 0
        box = source_box * [sx, sy, sx, sy] + [left, top, left, top]
        pairs.append(Pair(record["polygon_id"], record["group_id"], record["source_id"], record["class_name"], paths,
                          record["n_sha256"], width, height, box, points,
                          box[:2] + ROI_GRID * (box[2:] - box[:2]), distances, other,
                          {"a": masks[paths["source_valid_mask"]], "n": masks[paths["n_valid_mask"]]},
                          int(anchor["aux_exposures"])))
    require(len({pair.source for pair in pairs}) == 334 and len({pair.group for pair in pairs}) == 316
            and {pair.class_name for pair in pairs} == set(frozen.CLASSES), "Frozen TRAIN pair class or source coverage differs")
    print(f"TRAIN cohort: {len(pairs)} Polygons, {len(asset_hashes)} verified asset files", flush=True)
    return pairs, asset_hashes


def shuffled_pairs(pairs):
    donors = {}
    for class_name in frozen.CLASSES:
        group = [pair for pair in pairs if pair.class_name == class_name]
        size = len(group)
        valid_fraction = [float(pair.canvas_valid["n"].mean()) for pair in group]
        # A private index orders the authenticated manifest, including tie resolution.
        # Dummies make an out-of-caliper match explicitly unavailable.
        costs = np.full((size, size * 2), 20.0, dtype=float)
        costs[:, :size] = 1e6
        for i, a in enumerate(group):
            for j, n in enumerate(group):
                if a.group == n.group or a.normal_sha == n.normal_sha:
                    continue
                log_scale = np.abs(np.log(a.side / n.side))
                log_aspect = abs(np.log((a.width / a.height) / (n.width / n.height)))
                if np.max(log_scale) > np.log(SIZE_CALIPER) or log_aspect > np.log(ASPECT_CALIPER):
                    continue
                center_distance = np.linalg.norm((a.box[:2] + a.box[2:] - n.box[:2] - n.box[2:]) / 1280)
                valid_distance = abs(valid_fraction[i] - valid_fraction[j])
                costs[i, j] = log_scale.sum() + 2 * center_distance + log_aspect + valid_distance
        for anchor, donor in zip(*linear_sum_assignment(costs), strict=True):
            donors[group[anchor].identity] = group[donor] if donor < size else None
    return donors


def cell_masks(mask, strides):
    return {stride: mask.reshape(640 // stride, stride, 640 // stride, stride).all(axis=(1, 3))
            for stride in strides}


def valid_points(footprints, points):
    eligible = np.ones(points.shape[:-1], dtype=bool)
    for stride, mask in footprints.items():
        x, y = np.moveaxis(points / stride - .5, -1, 0)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        for dx in (0, 1):
            for dy in (0, 1):
                xx, yy = x0 + dx, y0 + dy
                weight = (1 - abs(x - xx)) * (1 - abs(y - yy))
                inside = (xx >= 0) & (yy >= 0) & (xx < mask.shape[1]) & (yy < mask.shape[0])
                cells = mask[np.clip(yy, 0, mask.shape[0] - 1), np.clip(xx, 0, mask.shape[1] - 1)]
                eligible &= (weight <= 1e-7) | (inside & cells)
    return eligible


def comparisons_for(pairs, strides):
    donors = shuffled_pairs(pairs)
    footprints = {}
    for pair in pairs:
        for key, mask in pair.canvas_valid.items():
            if id(mask) not in footprints:
                footprints[id(mask)] = cell_masks(mask, strides)
    comparisons = []
    for pair in pairs:
        donor = donors[pair.identity]
        normal_valid = footprints[id(pair.canvas_valid["n"])]
        base = (valid_points(footprints[id(pair.canvas_valid["a"])], pair.points)
                & valid_points(normal_valid, pair.points) & ~pair.other)
        common = (base & valid_points(footprints[id(donor.canvas_valid["n"])], donor.points) & ~donor.other
                  if donor else np.zeros_like(base))
        directions = [("+x", np.array([SHIFT, 0])), ("-x", np.array([-SHIFT, 0])),
                      ("+y", np.array([0, SHIFT])), ("-y", np.array([0, -SHIFT]))]
        candidates = []
        for name, xy in directions:
            shift = pair.side * xy
            shifted_points = pair.points + shift
            shifted_common = common & valid_points(normal_valid, shifted_points)
            tie = hashlib.sha256((pair.identity + name).encode()).hexdigest()
            candidates.append((int(shifted_common.sum()), tie, name, shift, shifted_points, shifted_common))
        _, _, name, shift, points, valid = max(candidates, key=lambda x: (x[0], x[1]))
        comparisons.append(Comparison(pair, donor, valid, base, points, name, shift))
    return comparisons


def read_image(path, pair):
    with Image.open(path) as image:
        require(image.size == (pair.width, pair.height), "Decoded TRAIN image size differs")
        rgb = np.asarray(image.convert("RGB"))
    aligned, transform = letterbox_rgb(rgb)
    _, _, left, top, sx, sy = frozen.letterbox(pair.width, pair.height)
    require(np.allclose(transform, (sx, sy, left, top), atol=1e-8, rtol=0), "640 letterbox geometry differs")
    return aligned


def sample_requests(model, comparisons, device):
    """Forward each image once per MASTER, keeping only local feature samples."""
    requests = defaultdict(list)
    for index, compare in enumerate(comparisons):
        pair = compare.pair
        requests[pair.paths["a"]].append((index, "a", pair, pair.points))
        requests[pair.paths["n"]].append((index, "same_source", pair, pair.points))
        requests[pair.paths["n"]].append((index, "shifted", pair, compare.shifted_points))
        if compare.donor:
            donor = compare.donor
            requests[donor.paths["n"]].append((index, "shuffled", donor, donor.points))
    paths = list(requests)
    output = defaultdict(dict)
    reported = model.layers
    for start in range(0, len(paths), BATCH):
        batch = paths[start:start + BATCH]
        with torch.inference_mode():
            tensor = torch.from_numpy(np.stack([read_image(path, requests[path][0][2]) for path in batch]))
            tensor = tensor.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous().div_(255)
            features = {"rgb": tensor, **model(tensor)}
            for slot, path in enumerate(batch):
                wanted = requests[path]
                points = np.stack([request[3] for request in wanted]).astype(np.float32)
                grid = torch.from_numpy(points / 320 - 1).to(device)
                for layer, feature in features.items():
                    values = F.grid_sample(feature[slot:slot + 1].expand(len(wanted), -1, -1, -1), grid,
                                           mode="bilinear", padding_mode="zeros", align_corners=False)
                    samples = values.cpu().numpy()
                    for (index, condition, _, _), value in zip(wanted, samples, strict=True):
                        output[(index, layer)][condition] = value
        if start % (BATCH * 10) == 0:
            print(f"Extracted {min(start + BATCH, len(paths))}/{len(paths)} unique image paths", flush=True)
    return output, reported, len(paths)


def region_masks(compare):
    pair = compare.pair
    distance = pair.distances
    foreground = distance >= 0
    thickness = min(pair.side) / SIZE
    return {"foreground": foreground, "interior": distance > thickness,
            "boundary": foreground & (distance <= thickness), "background": distance < 0}


def response_maps(a, n):
    raw = np.sqrt(np.mean(np.square(a - n), axis=0))
    reference = np.sqrt(.5 * np.mean(np.square(a) + np.square(n), axis=0))
    normalized = raw / np.maximum(reference, 1e-8)
    require(np.isfinite(normalized).all() and np.isfinite(raw).all(), "Nonfinite response map")
    return raw, normalized


def auroc(foreground, background):
    if not len(foreground) or not len(background):
        return None
    ranks = rankdata(np.r_[foreground, background])[:len(foreground)]
    return float((ranks.sum() - len(foreground) * (len(foreground) + 1) / 2) / (len(foreground) * len(background)))


def measure(index, pair_id, compare, features, model_name):
    eligible = compare.eligibility
    pair, donor = compare.pair, compare.donor
    cells = region_masks(compare)
    masks = {region: eligible & mask for region, mask in cells.items()}
    rows, maps = [], {}
    for layer in (*LAYERS, "rgb"):
        activations = features.pop((index, layer))
        for condition in CONDITIONS:
            available = condition in activations
            raw, normalized = response_maps(activations["a"], activations[condition]) if available else (None, None)
            row = {"roi": pair_id, "model": model_name, "class": pair.class_name, "layer": layer, "condition": condition,
                   "paired_exposures": pair.exposures, "shuffled_available": donor is not None,
                   "eligible_bins": int(eligible.sum()), "same_source_valid_bins": int(compare.base_valid.sum()),
                   "grid_bins": SIZE ** 2, "roi_width_px": float(pair.side[0]), "roi_height_px": float(pair.side[1]),
                   "shift_axis": compare.shift_direction, "shift_px": float(np.linalg.norm(compare.shift_xy)),
                   "donor_width_ratio": float(donor.side[0] / pair.side[0]) if donor else None,
                   "donor_height_ratio": float(donor.side[1] / pair.side[1]) if donor else None}
            for region, mask in masks.items():
                row[f"{region}_geometric_bins"] = int(cells[region].sum())
                row[f"{region}_valid_bins"] = int(mask.sum())
                row[f"{region}_rms"] = float(raw[mask].mean()) if available and mask.any() else None
                row[f"{region}_relative_rms"] = float(normalized[mask].mean()) if available and mask.any() else None
                base_mask = cells[region] & compare.base_valid
                row[f"{region}_same_source_valid_bins"] = int(base_mask.sum())
                applicable = condition == "same_source" and base_mask.any()
                row[f"{region}_same_source_full_rms"] = float(raw[base_mask].mean()) if applicable else None
                row[f"{region}_same_source_full_relative_rms"] = float(normalized[base_mask].mean()) if applicable else None
            has_contrast = available and masks["foreground"].any() and masks["background"].any()
            row["foreground_minus_background_rms"] = row["foreground_rms"] - row["background_rms"] if has_contrast else None
            row["foreground_minus_background_relative_rms"] = (
                row["foreground_relative_rms"] - row["background_relative_rms"] if has_contrast else None)
            row["foreground_background_auroc"] = auroc(normalized[masks["foreground"]], normalized[masks["background"]]) if has_contrast else None
            rows.append(row)
            if available:
                maps[(layer, condition)] = np.where(eligible, normalized, np.nan)
    return rows, maps, np.where(eligible, cells["foreground"].astype(float), np.nan)


def descriptive(values):
    data = np.asarray([v for v in values if v is not None], dtype=float)
    if data.size == 0:
        return {"n": 0, "mean": None, "p25": None, "median": None, "p75": None}
    q1, median, q3 = np.quantile(data, [.25, .5, .75])
    return {"n": len(data), "mean": float(data.mean()), "p25": float(q1), "median": float(median), "p75": float(q3)}


def summarize(rows):
    groups = defaultdict(list)
    contrast_col = "foreground_minus_background_relative_rms"
    metric_cols = [k for k in rows[0] if k.endswith("_rms") or k.endswith("_auroc")]
    metric_cols += ["eligible_bins", "same_source_valid_bins", "roi_width_px", "roi_height_px", "shift_px",
                    "donor_width_ratio", "donor_height_ratio"]
    for row in rows:
        for group in ("all", row["class"]):
            groups[(row["model"], group, row["layer"], row["condition"])].append(row)
    summary = []
    for (model, category, layer, condition), subset in groups.items():
        row = {"model": model, "class": category, "layer": layer, "condition": condition, "n_cohort": len(subset),
               "n_matched": sum(x["shuffled_available"] for x in subset),
               "n_valid_contrast": sum(x[contrast_col] is not None for x in subset),
               "n_valid_interior": sum(x["interior_valid_bins"] > 0 for x in subset),
               "n_valid_boundary": sum(x["boundary_valid_bins"] > 0 for x in subset),
               "n_valid_foreground": sum(x["foreground_valid_bins"] > 0 for x in subset),
               "n_valid_background": sum(x["background_valid_bins"] > 0 for x in subset)}
        for field in metric_cols:
            row.update({f"{field}_{stat}": value for stat, value in descriptive(x[field] for x in subset).items()})
        summary.append(row)
    paired = []
    for (model, category, layer, condition), correct in groups.items():
        if condition != "same_source":
            continue
        for control in CONDITIONS[1:]:
            controls = {row["roi"]: row for row in groups[(model, category, layer, control)]}
            row = {"model": model, "class": category, "layer": layer, "control": control, "n_cohort": len(correct)}
            for metric in (contrast_col, "foreground_minus_background_rms", "foreground_background_auroc",
                           "foreground_relative_rms", "background_relative_rms"):
                delta = [item[metric] - controls[item["roi"]][metric] for item in correct
                         if item[metric] is not None and controls[item["roi"]][metric] is not None]
                row.update({f"delta_{metric}_{k}": v for k, v in descriptive(delta).items()})
                row[f"delta_{metric}_positive_fraction"] = sum(x > 0 for x in delta) / len(delta) if delta else None
            paired.append(row)
    return summary, paired


def update_map(accum, key, value):
    if key not in accum:
        accum[key] = np.zeros((SIZE, SIZE), dtype=float), np.zeros((SIZE, SIZE), dtype=int)
    sums, counts = accum[key]
    available = np.isfinite(value)
    sums[available] += value[available]
    counts[available] += 1


def mean_map(accum, key):
    sums, counts = accum.get(key, (np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE), dtype=int)))
    return np.divide(sums, counts, out=np.full((SIZE, SIZE), np.nan), where=counts > 0), counts


def save_figure(fig, output, stem):
    for ext in ("png", "svg"):
        fig.savefig(output / f"{stem}.{ext}", dpi=220)
    plt.close(fig)


def heatmaps(output, accum, model):
    display = {"same_source": "Same source", "shuffled": "Shuffled N", "shifted": "Shifted N"}
    sets = [("all", (*LAYERS, "rgb"), f"spatial_heatmaps_{model}", None)]
    if model == "pilot_an":
        sets.append((None, frozen.CLASSES, "spatial_heatmaps_an_by_class", "proto_cv2"))
    for category, keys, filename, shared_layer in sets:
        panels = [(category or key, shared_layer or key) for key in keys]
        values = [mean_map(accum, (c, layer, condition))[0]
                  for c, layer in panels for condition in CONDITIONS]
        finite = np.concatenate([value[np.isfinite(value)] for value in values])
        vmax = float(np.quantile(finite, .99)) if finite.size else 1.0
        vmax = max(vmax, .01)
        fig, axes = plt.subplots(len(keys), 3, figsize=(7.1, 1.75 * len(keys)), layout="constrained")
        fig.suptitle(f"{MODELS[model]} · {TITLES[shared_layer] if shared_layer else 'frozen paired TRAIN'}", fontsize=12)
        for i, ((c, layer), label) in enumerate(zip(panels, keys, strict=True)):
            outline, _ = mean_map(accum, (c, "foreground"))
            for j, condition in enumerate(CONDITIONS):
                ax = axes[i, j]
                ax.set_facecolor("#d8dce0")
                image = ax.imshow(values[3 * i + j], vmin=0, vmax=vmax, cmap="magma", interpolation="nearest")
                if np.isfinite(outline).any() and np.nanmin(outline) < .5 < np.nanmax(outline):
                    ax.contour(outline, levels=[.5], colors="#60e9e2", linewidths=.7)
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i == 0:
                    ax.set_title(display[condition], fontsize=9)
                if j == 0:
                    ax.set_ylabel(TITLES.get(label, label.capitalize()), fontsize=8)
        fig.colorbar(image, ax=axes, label="Mean relative feature RMS", shrink=.85, pad=.04)
        save_figure(fig, output, filename)


def class_figure(output, summary, models):
    fig, axes = plt.subplots(len(LAYERS), len(models), figsize=(4.0 * len(models), 8.5), squeeze=False,
                             layout="constrained", sharey="row")
    cells = {(x["class"], x["model"], x["layer"], x["condition"]): x for x in summary}
    stem = "foreground_minus_background_relative_rms"
    classes = ["Burn", "Crack", "Dent", "Material\nmissing", "Tears", "Corrosion"]
    x = np.arange(len(classes))
    labels = ["Same source", "Shuffled N", "Shifted N"]
    for i, layer in enumerate(LAYERS):
        for j, model in enumerate(models):
            ax = axes[i, j]
            ax.axhline(0, color="#626b73", lw=.75)
            ax.grid(axis="y", color="#cad0d5", alpha=.6)
            for k, condition in enumerate(CONDITIONS):
                group = [cells[(class_name, model, layer, condition)] for class_name in frozen.CLASSES]
                center = np.array([r[f"{stem}_median"] for r in group], dtype=float)
                low = np.array([r[f"{stem}_p25"] for r in group], dtype=float)
                high = np.array([r[f"{stem}_p75"] for r in group], dtype=float)
                ax.errorbar(x + (k - 1) * .19, center, yerr=[center - low, high - center], fmt="o", markersize=3.7,
                            color=COLORS[k], capsize=2, label=labels[k], lw=.9)
            ax.set_xticks(x, classes if i == len(LAYERS) - 1 else [])
            if i == len(LAYERS) - 1:
                ax.tick_params(axis="x", labelsize=8, rotation=25)
            if i == 0:
                ax.set_title(MODELS[model], fontsize=10)
            if j == 0:
                ax.set_ylabel(TITLES[layer], fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="upper left", fontsize=7, ncol=1, frameon=False)
    fig.suptitle("Foreground minus background relative RMS · class median and IQR", fontsize=12)
    save_figure(fig, output, "spatial_class_selectivity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--private-output", type=Path, help="New external JSON mapping anonymous ROI IDs to frozen identities")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = frozen.read_json(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.private_output:
        require(not args.private_output.exists(), "Preserve existing private evidence")
        args.private_output.parent.mkdir(parents=True, exist_ok=True)
    checkpoints = {row["model"]: row for row in cfg["checkpoints"] if row["epoch"] == 200}
    pairs, assets = read_cohort(Path(cfg["train_metadata"]), Path(cfg["train_root"]))
    pair_ids = [f"R{i + 1:03d}" for i in range(len(pairs))]
    secrets.SystemRandom().shuffle(pair_ids)
    receipts, all_rows, comparisons, strides = {}, [], None, None
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    for model_name in MODELS:
        checkpoint = checkpoints.get(model_name, {})
        if checkpoint.get("status") != "available":
            receipts[model_name] = {"status": "missing"}
            continue
        print(f"Start {MODELS[model_name]} E200 MASTER", flush=True)
        model = FrozenFeatures(checkpoint, device=args.device)
        current_strides = tuple(sorted({model.layers[layer]["stride"] for layer in LAYERS}))
        if comparisons is None:
            strides = current_strides
            comparisons = comparisons_for(pairs, (1, *strides))
            if args.private_output:
                with args.private_output.open("x", encoding="utf-8") as handle:
                    json.dump({name: {"polygon_id": cmp.pair.identity, "group_id": cmp.pair.group,
                                     "source_id": cmp.pair.source, "shuffled_polygon_id": cmp.donor.identity if cmp.donor else None}
                               for name, cmp in zip(pair_ids, comparisons, strict=True)}, handle, indent=2)
        require(strides == current_strides, "Comparators require matched layer sampling grids")
        features, layers, image_count = sample_requests(model, comparisons, args.device)
        maps_acc = {}
        rows = []
        for index, (pair_id, compare) in enumerate(zip(pair_ids, comparisons, strict=True)):
            records, matrices, fg = measure(index, pair_id, compare, features, model_name)
            rows.extend(records)
            for group in ("all", compare.pair.class_name):
                update_map(maps_acc, (group, "foreground"), fg)
                for k, signal in matrices.items():
                    update_map(maps_acc, (group, *k), signal)
        all_rows.extend(rows)
        archive = {}
        for key in maps_acc:
            mean, counts = mean_map(maps_acc, key)
            name = "__".join(key)
            archive[f"mean__{name}"] = mean
            archive[f"n__{name}"] = counts
        np.savez_compressed(args.output / f"spatial_maps_{model_name}.npz", **archive)
        heatmaps(args.output, maps_acc, model_name)
        receipts[model_name] = {"status": "complete", "layers": layers, "image_paths": image_count, **model.assert_unchanged()}
        del model
        print(f"Complete {MODELS[model_name]} with {len(rows)} measurement rows", flush=True)
    require(bool(all_rows), "No exact E200 MASTER available for spatial diagnostics")
    summary, paired = summarize(all_rows)
    write_csv(args.output / "spatial_instances.csv", sorted(all_rows, key=lambda r: r["roi"]))
    write_csv(args.output / "spatial_by_class.csv", summary)
    write_csv(args.output / "spatial_paired_deltas.csv", paired)
    class_figure(args.output, summary, [name for name, receipt in receipts.items() if receipt["status"] == "complete"])
    for path, digest in assets.items():
        frozen.assert_sha(path, digest)
    write_json(args.output / "spatial_receipt.json", {
        "split": "train", "polygons": len(pairs), "source_groups": len({pair.group for pair in pairs}),
        "manifest_sha256": frozen.PAIR_SHA, "native_train_sha256": frozen.TRAIN_SHA, "ledger_sha256": frozen.ANCHOR_SHA,
        "assets_bytes_verified_before_and_after": len(assets), "output_rows": len(all_rows),
        "checkpoints": receipts, "roi_expansion": frozen.EXPANSION, "roi_grid": SIZE,
        "shuffle_roi_size_caliper": SIZE_CALIPER, "shuffle_source_aspect_caliper": ASPECT_CALIPER,
        "shift_fraction_of_roi_axis": SHIFT, "layers_validity_strides": [1, *strides], "gt_other_excluded": True,
        "matched_control_polygons": sum(c.donor is not None for c in comparisons),
        "matched_control_donor_sources": len({c.donor.source for c in comparisons if c.donor is not None}),
        "private_roi_mapping_sha256": frozen.sha(args.private_output) if args.private_output else None,
        "figures": sorted(path.name for path in args.output.iterdir() if path.suffix == ".png"),
    })


if __name__ == "__main__":
    main()
