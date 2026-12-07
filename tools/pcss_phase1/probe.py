"""Task 2: A-only, GT-ROI spatial probes on frozen E200 MASTER features."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

from tools.exp18.checkpoint import state_hash
from .features import CLASSES, LAYERS, FrozenFeatures, letterbox_rgb, load_samples


FRAME = 640
ROI_SIZE = 28
ROI_FACTOR = 1.3
CHANNELS = 64
SEED = 42
EPOCHS = 20
BATCH = 64
IMAGE_BATCH = 16
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.0001
STD_FLOOR = 1e-4
BOOTSTRAP_DRAWS = 2000
THRESHOLD = 0.5
MODELS = {"j1": "J1", "pilot_a": "Pilot-A", "pilot_an": "AN-FP32"}
LAYER_NAMES = {"p2": "Backbone P2", "p3": "Neck P3", "proto_cv2": "Proto.cv2"}
COUNTS = {"TRAIN": (668, 1266), "VAL": (154, 296)}


@dataclass
class Regions:
    records: list[dict]
    foreground: torch.Tensor
    support: torch.Tensor


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_probe():
    return nn.Sequential(
        nn.Conv2d(CHANNELS, 32, 1),
        nn.GELU(),
        nn.Conv2d(32, 16, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(16, 1, 1),
    )


def in_polygon(poly, centers):
    return np.fromiter(
        (cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
         for x, y in centers.reshape(-1, 2)),
        dtype=bool, count=ROI_SIZE ** 2,
    ).reshape(ROI_SIZE, ROI_SIZE)


def region_targets(polygons, image_id, dimensions, transform):
    width, height = dimensions
    sx, sy, left, top = transform
    scale = np.array([width, height], dtype=np.float32)
    letterbox_gain = np.array([sx, sy], dtype=np.float32)
    letterbox_pad = np.array([left, top], dtype=np.float32)
    native_polygons = [(cls, np.ascontiguousarray(points * scale)) for cls, points in polygons]
    fractions = (np.arange(ROI_SIZE, dtype=np.float32) + .5) / ROI_SIZE
    for ordinal, (cls, poly) in enumerate(native_polygons):
        low, high = poly.min(axis=0), poly.max(axis=0)
        center, delta = (low + high) / 2, (high - low) * ROI_FACTOR / 2
        low_roi = np.clip(center - delta, 0, scale)
        high_roi = np.clip(center + delta, 0, scale)
        if np.any(low_roi >= high_roi):
            raise ValueError(f"Degenerate frozen ROI for {image_id}, polygon {ordinal}")
        axes = low_roi + fractions[:, None] * (high_roi - low_roi)
        centers = np.stack(np.meshgrid(axes[:, 0], axes[:, 1]), axis=-1)
        target = in_polygon(poly, centers)
        other = np.zeros_like(target)
        for other_ordinal, (_, candidate) in enumerate(native_polygons):
            if other_ordinal != ordinal:
                other |= in_polygon(candidate, centers)
        support = target | ~other
        width_640, height_640 = (high_roi - low_roi) * letterbox_gain
        area = cv2.contourArea(poly) * sx * sy
        record = {
            "image_id": image_id,
            "polygon_ordinal": ordinal,
            "class_id": int(cls),
            "class": CLASSES[cls],
            "polygon_area_px2_640": float(area),
            "roi_short_side_px_640": float(min(width_640, height_640)),
            "roi_aspect_ratio": float(max(width_640, height_640) / min(width_640, height_640)),
            "roi_foreground_bins": int(target.sum()),
            "roi_ignored_other_gt_bins": int((~support).sum()),
            "usable": bool(target.any()),
        }
        box = np.concatenate((low_roi * letterbox_gain + letterbox_pad,
                              high_roi * letterbox_gain + letterbox_pad))
        yield record, box, target, support


@torch.inference_mode()
def extract(model, samples, split, device):
    """Keep ROI grids in CPU RAM. All input paths come from the verified split."""
    expected_images, expected_polygons = COUNTS[split]
    if len(samples) != expected_images:
        raise ValueError(f"{split} image count differs")
    # Only returned evidential rows and compact GT-ROI feature grids are retained.
    grids = {
        key: torch.empty((expected_polygons, CHANNELS, ROI_SIZE, ROI_SIZE), dtype=torch.float32)
        for key in LAYERS
    }
    foreground = torch.zeros((expected_polygons, ROI_SIZE, ROI_SIZE), dtype=torch.bool)
    support = torch.zeros_like(foreground)
    records = []
    offset = 0
    for start in range(0, len(samples), IMAGE_BATCH):
        images, boxes = [], []
        base = offset
        for slot, sample in enumerate(samples[start:start + IMAGE_BATCH]):
            bgr = cv2.imread(str(sample["image"]), cv2.IMREAD_COLOR)
            if bgr is None or (bgr.shape[1], bgr.shape[0]) != tuple(sample["dimensions"]):
                raise ValueError(f"{split} decode differs from frozen dimensions for {sample['id']}")
            frame, transform = letterbox_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            images.append(frame)
            for record, box, mask, eligible in region_targets(
                sample["polygons"], sample["id"], sample["dimensions"], transform,
            ):
                boxes.append([slot, *box])
                if offset >= expected_polygons:
                    raise ValueError(f"{split} exceeded frozen Polygon count")
                records.append(record)
                foreground[offset].copy_(torch.from_numpy(mask))
                support[offset].copy_(torch.from_numpy(eligible))
                offset += 1
        if not boxes:
            continue
        batch = torch.from_numpy(np.stack(images)).to(device=device, dtype=torch.float32)
        features = model(batch.permute(0, 3, 1, 2).contiguous().div_(255))
        rois = torch.tensor(boxes, device=device, dtype=torch.float32)
        for layer in LAYERS:
            feature = features[layer]
            if feature.shape[1] != CHANNELS or feature.shape[-1] != feature.shape[-2]:
                raise ValueError(f"{layer} differs from the shared probe input width or map geometry")
            pooled = roi_align(feature.contiguous(), rois, (ROI_SIZE, ROI_SIZE),
                               spatial_scale=feature.shape[-1] / FRAME, sampling_ratio=2, aligned=True)
            if not torch.isfinite(pooled).all():
                raise ValueError(f"{split} contains nonfinite {layer} ROI activations")
            grids[layer][base:offset].copy_(pooled)
    if offset != expected_polygons:
        raise ValueError(f"{split} Polygon count differs")
    # Return ordinary tensors so probe autograd can save its input/target.
    with torch.inference_mode(False):
        return ({layer: value.clone() for layer, value in grids.items()},
                Regions(records, foreground.clone(), support.clone()))


def fit_normalization(features):
    block_sums = []
    block_square_sums = []
    for block in features.split(BATCH):
        block_sums.append(block.sum(dim=(0, 2, 3), dtype=torch.float64))
        block_square_sums.append(block.square().sum(dim=(0, 2, 3), dtype=torch.float64))
    n_pixels = len(features) * ROI_SIZE ** 2
    mean = torch.stack(block_sums).sum(dim=0) / n_pixels
    raw_std = (torch.stack(block_square_sums).sum(dim=0) / n_pixels - mean.square()).clamp_min(0).sqrt()
    scale = raw_std.clamp_min(STD_FLOOR)
    return mean.float().reshape(1, -1, 1, 1), scale.float().reshape(1, -1, 1, 1), int((raw_std < STD_FLOOR).sum())


def probe_loss(logits, target, valid):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    ce = ((bce * valid).sum((1, 2)) / valid.sum((1, 2))).mean()
    prediction = logits.sigmoid() * valid
    intersection = (prediction * target).sum((1, 2))
    denominator = (prediction + target).sum((1, 2))
    return ce + (1 - ((2 * intersection + 1e-6) / (denominator + 1e-6))).mean()


def fit_probe(features, regions, initial, device):
    selected = torch.tensor([row["usable"] for row in regions.records], dtype=torch.bool)
    if not selected.any():
        raise ValueError("No TRAIN Polygon has a measurable 28×28 target")
    x = features[selected].to(device)
    target = regions.foreground[selected].to(device=device, dtype=torch.float32)
    valid = regions.support[selected].to(device=device, dtype=torch.float32)
    mean, std, floors = fit_normalization(x)
    x.sub_(mean).div_(std)
    probe = build_probe().to(device)
    probe.load_state_dict(initial)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    permutation = torch.Generator().manual_seed(SEED)
    trace = []
    for epoch in range(1, EPOCHS + 1):
        indices = torch.randperm(len(x), generator=permutation)
        order_digest = hashlib.sha256(indices.numpy().tobytes()).hexdigest()
        weighted_losses = []
        for indices_step in indices.to(device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = probe(x[indices_step]).squeeze(1)
            loss = probe_loss(logits, target[indices_step], valid[indices_step])
            loss.backward()
            optimizer.step()
            weighted_losses.append(loss.detach() * len(indices_step))
        average = float(torch.stack(weighted_losses).sum() / len(x))
        if not np.isfinite(average):
            raise ValueError(f"Nonfinite probe TRAIN loss at epoch {epoch}")
        trace.append({"epoch": epoch, "train_loss": average, "batches": len(weighted_losses),
                      "examples": len(x), "training_order_sha256": order_digest})
    return probe.eval(), mean, std, floors, trace


@torch.inference_mode()
def evaluate(probe, features, regions, mean, std, device):
    probabilities = []
    for block in features.split(BATCH):
        logits = probe((block.to(device) - mean) / std).squeeze(1)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite VAL probe logits")
        probabilities.append(logits.sigmoid().cpu())
    probabilities = torch.cat(probabilities)
    prediction = (probabilities >= THRESHOLD) & regions.support
    target = regions.foreground
    intersection = (target & prediction).sum((1, 2)).tolist()
    gt_count = target.sum((1, 2)).tolist()
    predicted_count = prediction.sum((1, 2)).tolist()
    rows = []
    for row, tp, gt, pred in zip(regions.records, intersection, gt_count, predicted_count, strict=True):
        rows.append({
            **row, "gt_pixels": gt, "predicted_pixels": pred, "intersection_pixels": tp,
            "dice": 2 * tp / (gt + pred) if row["usable"] else None,
            "iou": tp / (gt + pred - tp) if row["usable"] else None,
        })
    return rows, probabilities.numpy()


def group_statistics(rows):
    used = [row for row in rows if row["usable"]]
    gt = sum(row["gt_pixels"] for row in used)
    pred = sum(row["predicted_pixels"] for row in used)
    tp = sum(row["intersection_pixels"] for row in used)
    return {
        "images": len({row["image_id"] for row in used}),
        "n_total": len(rows), "n_evaluable": len(used), "n_without_target_bins": len(rows) - len(used),
        "dice": float(np.mean([row["dice"] for row in used])) if used else None,
        "iou": float(np.mean([row["iou"] for row in used])) if used else None,
        "micro_dice": 2 * tp / (gt + pred) if used else None,
        "micro_iou": tp / (gt + pred - tp) if used else None,
    }


def summarize(all_rows):
    layers = []
    for (arm, layer), rows in all_rows.items():
        keys = {"model": arm, "layer": layer}
        layers.append({**keys, "class": "Overall", **group_statistics(rows)})
        class_rows = [{**keys, "class": cls, **group_statistics([r for r in rows if r["class"] == cls])}
                      for cls in CLASSES]
        layers.extend(class_rows)
        layers[-len(CLASSES) - 1].update({
            f"class_macro_{metric}": float(np.mean([r[metric] for r in class_rows if r[metric] is not None]))
            for metric in ("dice", "iou")
        })
    # Consistent CSV columns on overall and class rows.
    return [{**row, "class_macro_dice": row.get("class_macro_dice"), "class_macro_iou": row.get("class_macro_iou")}
            for row in layers]


def paired_deltas(all_rows):
    comparison_rows = []
    for layer in LAYERS:
        for left, right in (("pilot_a", "j1"), ("pilot_an", "j1"), ("pilot_an", "pilot_a")):
            if any((model, layer) not in all_rows for model in (left, right)):
                continue
            matched = [(a, b) for a, b in zip(all_rows[left, layer], all_rows[right, layer], strict=True)]
            if any((a["image_id"], a["polygon_ordinal"], a["class_id"], a["usable"])
                   != (b["image_id"], b["polygon_ordinal"], b["class_id"], b["usable"]) for a, b in matched):
                raise ValueError(f"Unequal VAL target identity in {left} and {right}")
            for label in ("Overall", *CLASSES):
                clusters = defaultdict(list)
                for a, b in matched:
                    if a["usable"] and (label == "Overall" or a["class"] == label):
                        clusters[a["image_id"]].append([a["dice"] - b["dice"], a["iou"] - b["iou"]])
                if not clusters:
                    continue
                by_image = [clusters[key] for key in sorted(clusters)]
                cluster_sum = np.array([np.sum(rows, axis=0) for rows in by_image])
                cluster_size = np.array([len(rows) for rows in by_image])
                rng = np.random.default_rng(SEED)
                picks = rng.integers(0, len(by_image), (BOOTSTRAP_DRAWS, len(by_image)))
                draws = cluster_sum[picks].sum(axis=1) / cluster_size[picks].sum(axis=1)[:, None]
                sample_delta = cluster_sum.sum(axis=0) / cluster_size.sum()
                interval = np.quantile(draws, [.025, .975], axis=0)
                for index, metric in enumerate(("dice", "iou")):
                    comparison_rows.append({
                        "left_model": left, "right_model": right, "layer": layer, "class": label,
                        "metric": metric, "images": len(by_image), "polygons": int(cluster_size.sum()),
                        "mean_delta": float(sample_delta[index]), "ci95_low": float(interval[0, index]),
                        "ci95_high": float(interval[1, index]), "bootstrap_draws": BOOTSTRAP_DRAWS,
                    })
    return comparison_rows


def figures(output, summary, probabilities, reference):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    columns = list(probabilities)
    if not columns:
        return
    classes = ("Overall", *CLASSES)
    record_index = {(row["model"], row["layer"], row["class"]): row for row in summary}
    figure, axes = plt.subplots(2, 1, figsize=(max(7, 1.12 * len(columns) + 1.4), 8.4),
                                layout="constrained")
    for metric, ax in zip(("dice", "iou"), axes, strict=True):
        matrix = np.array([[record_index[model, layer, label][metric] for model, layer in columns]
                           for label in classes], dtype=float)
        heatmap = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(columns)), [f"{MODELS[model]}\n{LAYER_NAMES[layer]}" for model, layer in columns])
        if ax is axes[0]:
            ax.tick_params(labelbottom=False)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_title(f"VAL instance-mean {metric.upper()}")
        for (row, col), value in np.ndenumerate(matrix):
            value_label = f"{value:.3f}" if np.isfinite(value) else "N/A"
            ax.text(col, row, value_label, ha="center", va="center", color="black" if value > .63 else "white")
        figure.colorbar(heatmap, ax=ax, shrink=.8)
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"probe_comparison.{suffix}", dpi=220)
    plt.close(figure)

    chosen = []
    for name in CLASSES:
        options = [(i, row) for i, row in enumerate(reference.records) if row["class"] == name and row["usable"]]
        options.sort(key=lambda pair: (pair[1]["polygon_area_px2_640"], pair[1]["image_id"], pair[1]["polygon_ordinal"]))
        if options:
            chosen.append(options[len(options) // 2])
    write_csv(output / "representative_rois.csv", [row for _, row in chosen])
    figure, axes = plt.subplots(len(chosen), 1 + len(columns), squeeze=False,
                                figsize=(max(7, 1.28 * (1 + len(columns))), 1.22 * len(chosen)),
                                layout="constrained")
    titles = ["GT Polygon", *(f"{MODELS[model]}\n{LAYER_NAMES[layer]}" for model, layer in columns)]
    cmap = plt.colormaps["magma"].with_extremes(bad="#a9a9a9")
    for row_id, (example, record) in enumerate(chosen):
        valid = reference.support[example].numpy()
        fields = [reference.foreground[example].numpy(), *(probabilities[key][example] for key in columns)]
        for col_id, (ax, field) in enumerate(zip(axes[row_id], fields, strict=True)):
            image = ax.imshow(np.ma.masked_where(~valid, field), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if col_id == 0:
                ax.set_ylabel(record["class"], rotation=0, ha="right", va="center")
            if row_id == 0:
                ax.set_title(titles[col_id], fontsize=9)
    figure.colorbar(image, ax=axes, shrink=.65, label="Foreground probability")
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"probe_representative.{suffix}", dpi=240)
    plt.close(figure)


def run(config, output, device):
    if tuple(LAYERS) != tuple(LAYER_NAMES):
        raise ValueError(f"Unexpected shared feature layers {tuple(LAYERS)}")
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    budget = {
        "data": {"train": "TRAIN", "evaluate": "VAL", "image_size": FRAME, "input": "A-only, RGB FP32"},
        "roi": {"grid": ROI_SIZE, "box_expansion": ROI_FACTOR, "clip": "image content",
                "aligned": True, "sampling_ratio": 2, "target": "GT Polygon center occupancy",
                "ignore": "other GT without overlap with the target",
                "empty_target": "exclude from fit and metrics, retain in coverage"},
        "probe": {"architecture": "Conv1x1(64,32), GELU, Conv3x3(32,16), GELU, Conv1x1(16,1)",
                  "initialize_seed": SEED, "order_seed": SEED, "epochs": EPOCHS, "batch_size": BATCH,
                  "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "optimizer": "AdamW",
                  "loss": "masked per-ROI BCEWithLogits + soft Dice", "threshold": THRESHOLD,
                  "normalization": "per-channel mean and std on eligible TRAIN ROIs only",
                  "std_floor": STD_FLOOR, "validation": "final probe only"},
        "intervals": {"draws": BOOTSTRAP_DRAWS, "sampling_unit": "VAL image",
                      "seed": SEED, "construction": "paired percentile, descriptive, no multiplicity adjustment"},
        "precision": "FP32, TF32 disabled",
    }
    write_json(output / "probe_config.json", budget)
    checkpoints = {item["model"]: item for item in config["checkpoints"]
                   if item["epoch"] == 200 and item["model"] in MODELS}
    missing = {arm: checkpoints.get(arm, {"status": "not_listed"})
               for arm in MODELS if checkpoints.get(arm, {}).get("status") != "available"}
    if len(missing) == len(MODELS):
        write_json(output / "probe_summary.json", {"status": "NO_E200_MASTER", "measurements": [],
                                                    "missing_checkpoints": missing})
        return
    train = load_samples(config, "train")
    val = load_samples(config, "val")
    initial = build_probe().state_dict()
    initial_digest = state_hash(initial)
    all_rows, probabilities, reference, receipts = {}, {}, None, {}
    weights_path = output / "probe_weights"
    weights_path.mkdir()
    for arm in MODELS:
        if arm in missing:
            continue
        model = FrozenFeatures(checkpoints[arm], device=device)
        print(f"{arm} | TRAIN A-only feature extraction", flush=True)
        train_grids, train_regions = extract(model, train, "TRAIN", device)
        if not (output / "train_roi_coverage.csv").exists():
            write_csv(output / "train_roi_coverage.csv", train_regions.records)
        trained = {}
        for layer in LAYERS:
            print(f"{arm} | {layer} probe fit", flush=True)
            probe, mean, std, floors, trace = fit_probe(train_grids.pop(layer), train_regions, initial, device)
            trained[layer] = (probe, mean, std)
            write_csv(output / f"{arm}_{layer}_train.csv", trace)
            with (weights_path / f"{arm}_{layer}.pt").open("xb") as target:
                torch.save({"probe": {key: value.cpu() for key, value in probe.state_dict().items()},
                            "mean": mean.cpu(), "std": std.cpu(), "std_floor_channels": floors,
                            "initial_probe_sha256": initial_digest, "master_sha256": checkpoints[arm]["sha256"]}, target)
        print(f"{arm} | VAL A-only feature extraction and final-probe evaluation", flush=True)
        val_grids, val_regions = extract(model, val, "VAL", device)
        if reference is None:
            reference = val_regions
            write_csv(output / "val_roi_coverage.csv", val_regions.records)
        elif (reference.records != val_regions.records or not torch.equal(reference.foreground, val_regions.foreground)
              or not torch.equal(reference.support, val_regions.support)):
            raise ValueError("GT ROI population changed across frozen feature extractors")
        for layer in LAYERS:
            probe, mean, std = trained.pop(layer)
            rows, probs = evaluate(probe, val_grids.pop(layer), val_regions, mean, std, device)
            all_rows[arm, layer], probabilities[arm, layer] = rows, probs
            write_csv(output / f"{arm}_{layer}_val.csv", rows)
        receipts[arm] = {"checkpoint": checkpoints[arm], "layers": model.layers, "state": model.assert_unchanged()}
        write_json(output / f"{arm}_frozen_state.json", receipts[arm])
        del model
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    summary = summarize(all_rows)
    deltas = paired_deltas(all_rows)
    write_csv(output / "probe_summary.csv", summary)
    write_csv(output / "probe_paired_deltas.csv", deltas)
    figures(output, summary, probabilities, reference)
    write_json(output / "probe_summary.json", {
        "status": "COMPLETE" if not missing else "PARTIAL_CHECKPOINT_COVERAGE",
        "measurements": summary, "paired_deltas": deltas, "initial_probe_sha256": initial_digest,
        "model_receipts": receipts, "missing_checkpoints": missing,
        "train_images": len(train), "val_images": len(val), "native_optimizer_updates": 0, "test_accesses": 0,
        "scope": "Fixed GT ROI and binary mask diagnosis using only A. VAL assesses the predeclared final probes.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(json.loads(args.config.read_bytes()), args.output, args.device)


if __name__ == "__main__":
    main()
