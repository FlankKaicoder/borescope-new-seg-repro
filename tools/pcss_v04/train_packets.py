"""Read the fixed real TRAIN batches for PCSS integration and build ROI targets."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from tools.exp18 import data
from tools.exp18.amp_packets import SealedPackets
from tools.exp18.common import write_json_exclusive


SEALED_TRAIN = Path("/root/autodl-tmp/exp18_gpu_engineering_v2/prep01")
SEALED_PROFILE = Path("/root/autodl-tmp/borescope-exp18-formal-41e09fe/configs/exp18/amp_3080ti_draft.json")
TRAIN_MANIFEST_SHA256 = "e03252b36fc1beff41d9d573a78d9c699f7c60bf08697465893a0aa95a7a7190"
TRAIN_PROFILE_SHA256 = "aedc2cb7b5ff849974735beb89c87a770b473a9e0329e6af35568ea5df8cf698"
FIXED_STEPS = (2064, 932, 355)
EMPTY_STEP = 2071
ROI_SIZE = 16
ROI_FACTOR = 1.3
STRIDE = 4
IGNORE = -100
DECODER_CLASS = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 6: 6}
INACTIVE_SPATIAL = {"Mosaic", "MixUp", "CutMix", "CopyPaste", "Albumentations"}


def sealed_path(step):
    return SEALED_TRAIN / f"step_{step:04d}.pt"


def _sealed_exposure(path):
    path = Path(path)
    step = next((n for n in (*FIXED_STEPS, EMPTY_STEP) if path == sealed_path(n)), None)
    data.require(step is not None and not path.is_symlink(), "Expected one of the scoped, sealed TRAIN packets")
    profile = json.loads(SEALED_PROFILE.read_text(encoding="utf-8"))
    data.require(profile.pop("profile_sha256") == data.digest(profile) == TRAIN_PROFILE_SHA256,
                 "Sealed TRAIN profile identity changed")
    reader = SealedPackets(SEALED_TRAIN / "train_packets.json", TRAIN_MANIFEST_SHA256, profile, steps=(step,))
    data.require(reader.cases[step]["historical_status"] == "EXACT_J1_R5_PASS",
                 "Batch must have an exact archived native J1/R5 comparison")
    return reader.load(step), reader.receipts[step]


def _train_index():
    from tools.exp17.engineering.data import TrustedPairIndex

    config = data.load_runtime_config()
    index = TrustedPairIndex.from_files(
        config["manifest"], config["native_identity"],
        expected_manifest_sha256=data.MANIFEST_SHA256,
        runtime_assets=config["runtime_assets"], native_dataset_root=Path(config["release"]) / "dataset",
    )
    data.require(len(index.train) == 668 and all(value["split"] == "train" for value in index.train.values()),
                 "Expected the frozen native TRAIN population")
    return index


def _polygon_transform(trace, image_hw):
    """Map original normalized label vertices through the captured native geometry."""
    h, w = trace.loaded_hw
    transform = np.diag([w, h, 1.0])
    shape = tuple(trace.loaded_hw)
    operations = []
    for step in trace.steps:
        name, p = step.operation, step.params
        data.require(tuple(step.input_hw) == shape, "Replay geometry step input differs")
        operations.append(name)
        if name == "LetterBox":
            rx, ry = p["ratio"]
            transform = np.array([[rx, 0, p["left"]], [0, ry, p["top"]], [0, 0, 1]]) @ transform
        elif name == "RandomPerspective":
            transform = np.asarray(p["M"]) @ transform
        elif name == "RandomFlip":
            if p["flip"]:
                if p["direction"] == "horizontal":
                    data.require(p["w"] == shape[1], "Expected native flip in absolute coordinates")
                    transform = np.array([[-1, 0, p["w"]], [0, 1, 0], [0, 0, 1]]) @ transform
                else:
                    data.require(p["direction"] == "vertical" and p["h"] == shape[0],
                                 "Expected native flip in absolute coordinates")
                    transform = np.array([[1, 0, 0], [0, -1, p["h"]], [0, 0, 1]]) @ transform
        elif name in INACTIVE_SPATIAL:
            data.require(not p.get("enabled") and not p.get("active"), "Mixed geometry cannot share one A/N trace")
        else:
            data.require(name in {"RandomHSV", "Format"}, "Unexpected native ReplayTrace operation: " + name)
        shape = tuple(step.output_hw)
    data.require(shape == image_hw and operations.count("Format") == 1 and operations[-1] == "Format"
                 and operations.count("RandomPerspective") == 1 and operations.count("LetterBox") <= 1,
                 "Unexpected native geometry terminal frame or transform sequence")
    return transform


def _full_polygons(trace, source, image_hw):
    """Include every frozen GT, including instances dropped by native box filtering."""
    transform = _polygon_transform(trace, image_hw)
    initial = {identity["polygon_id"]: identity for identity in trace.initial_identities}
    expected = {label["polygon_id"] for label in source["native_labels"]}
    data.require(len(initial) == len(trace.initial_identities) and set(initial) == expected,
                 "Replay must start from the entire frozen GT inventory")
    polygons = {}
    for label in source["native_labels"]:
        key = label["polygon_id"]
        identity = initial[key]
        normalized = label["normalized_native_coordinates"]
        data.require(identity["class_id"] == label["class_id"]
                     and identity["normalized_native_coordinates"] == normalized,
                     "Replay GT coordinates or class differ from the frozen label")
        coords = np.asarray(normalized, dtype=np.float64).reshape(-1, 2)
        points = np.column_stack((coords, np.ones(len(coords)))) @ transform.T
        data.require(len(points) >= 3 and np.isfinite(points).all() and (points[:, 2] != 0).all(),
                     "Invalid projected Polygon")
        polygons[key] = (points[:, :2] / points[:, 2, None]).astype(np.float32)
    return polygons


def _expanded_roi(native_box, image_hw):
    h, w = image_hw
    center_x, center_y, width, height = np.asarray(native_box, dtype=np.float64) * [w, h, w, h]
    data.require(np.isfinite(native_box).all() and min(width, height) > 0, "Invalid native augmented GT BBox")
    radius_x, radius_y = ROI_FACTOR * width / 2, ROI_FACTOR * height / 2
    expanded = np.array([center_x - radius_x, center_y - radius_y,
                         center_x + radius_x, center_y + radius_y], dtype=np.float32)
    clipped = np.clip(expanded, 0, np.array([w, h, w, h], dtype=np.float32))
    data.require((clipped[2:] > clipped[:2]).all(), "Expanded GT BBox has no area in the shared frame")
    return clipped, bool(np.any(clipped != expanded))


def _bin_centers(box):
    """Centers in image edge coordinates for aligned=True, spatial_scale=1/4."""
    frac = (np.arange(ROI_SIZE, dtype=np.float32) + 0.5) / ROI_SIZE
    xy = box[:2] + frac[:, None] * (box[2:] - box[:2])
    return np.stack(np.meshgrid(xy[:, 0], xy[:, 1]), axis=-1)


def _inside_polygon(contour, centers):
    import cv2

    return np.fromiter(
        (cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0 for x, y in centers.reshape(-1, 2)),
        dtype=bool, count=ROI_SIZE ** 2,
    ).reshape(ROI_SIZE, ROI_SIZE)


def _roi_labels(box, shared_valid, polygons, chosen, class_id, retained):
    centers = _bin_centers(box)
    h, w = shared_valid.shape
    x, y = centers[..., 0], centers[..., 1]
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    valid = np.zeros_like(inside)
    valid[inside] = shared_valid[np.floor(y[inside]).astype(int), np.floor(x[inside]).astype(int)]
    target = _inside_polygon(polygons[chosen], centers)
    other = np.zeros_like(valid)
    dropped = np.zeros_like(valid)
    for key, contour in polygons.items():
        if key == chosen:
            continue
        hit = _inside_polygon(contour, centers)
        other |= hit
        if key not in retained:
            dropped |= hit
    labels = np.full(valid.shape, IGNORE, dtype=np.int64)
    labels[valid & ~other] = 0
    labels[valid & target] = class_id
    counts = {
        "valid_centers": int(valid.sum()), "foreground_centers": int((labels == class_id).sum()),
        "background_centers": int((labels == 0).sum()), "ignored_centers": int((labels == IGNORE).sum()),
        "outside_frame_centers": int((~inside).sum()), "in_frame_invalid_centers": int((inside & ~valid).sum()),
        "target_centers_invalid": int((target & ~valid).sum()),
        "other_gt_ignore_centers": int((valid & other & ~target).sum()),
        "dropped_other_gt_ignore_centers": int((valid & dropped & ~target).sum()),
        "same_target_precedence_centers": int((valid & target & other).sum()),
    }
    return labels, counts


def _slot_context(prepared, slot, normal_slot, sources, index, assets, trusted, image_hw):
    from tools.exp17.engineering.augmentation import support_from_trace

    trace = prepared.batch["j2_replay"][slot]
    record = prepared.replay_records[normal_slot]
    source_id = sources[slot]
    data.require(trace.im_file == prepared.batch["im_file"][slot]
                 and record["a_slot"] == slot and record["n_slot"] == normal_slot
                 and record["source_id"] == source_id == trusted["source_id"]
                 and record["trace_sha256"] == trace.sha256
                 and record["source_sha256"] == trusted["a_sha256"]
                 and record["n_sha256"] == trusted["n_sha256"]
                 and record["matrix_sha256"] == trusted["matrix_identity_sha256"],
                 "Native A and sparse same-source N bindings differ")
    data.require(data.tensor_summary(prepared.normal_images[normal_slot]) == record["N_float32_tensor"],
                 "Sparse N bytes differ from the archived same-source replay")
    valid_masks = []
    for kind, field in (("source_valid", "source_valid_mask_sha256"), ("n_valid", "n_valid_mask_sha256")):
        data.require(record[f"{kind}_sha256"] == trusted[field], "Replay Valid identity differs")
        valid_masks.append(assets.read(index.asset_path(trusted, kind), trusted[field], kind))
    a_valid, n_valid = valid_masks
    data.require(a_valid.shape == n_valid.shape == tuple(trace.original_hw), "Source and N Valid frames differ")
    common = np.ascontiguousarray((a_valid > 0) & (n_valid > 0), dtype=np.uint8)
    valid = support_from_trace(common, trace)["valid_full"].astype(bool)
    data.require(valid.shape == image_hw, "Full replayed common Valid shape differs")
    return {
        "trace": trace, "valid": valid, "n_sha256": record["n_sha256"],
        "polygons": _full_polygons(trace, index.train[source_id], image_hw),
        "retained": {r["polygon_id"] for r in trace.native_target_rows},
    }


def adapt_prepared(prepared, *, index=None):
    """Adapt a native PreparedExposure before device transfer without changing its batch or selection."""
    import torch
    from tools.exp18.replay import DecodedAssets

    batch = prepared.batch
    data.require(batch["img"].device.type == "cpu" and batch["img"].dtype == torch.uint8
                 and tuple(batch["img"].shape[1:]) == (3, 640, 640), "Expected native CPU uint8 TRAIN images")
    data.require(len(batch["im_file"]) == len(batch["j2_replay"]) == len(batch["img"]),
                 "Native TRAIN sources, traces, and image count differ")
    image_hw = tuple(batch["img"].shape[-2:])
    if index is None:
        index = _train_index()
    sources = tuple(index.source_for_image(name) for name in batch["im_file"])
    groups = {str(Path(name).resolve(strict=True)): index.train[source]["group_id"]
              for name, source in zip(batch["im_file"], sources, strict=True)}
    regions = prepared.a_regions
    data.validate_precomputed_regions(batch, regions, groups, image_hw)
    normal_slots = {a: n for n, a in enumerate(prepared.plan.selected_a_slots)}
    normal_images = prepared.normal_images
    if normal_slots:
        data.require(normal_images.dtype == torch.float32 and normal_images.device.type == "cpu"
                     and normal_images.shape == (len(normal_slots), 3, *image_hw)
                     and len(prepared.replay_records) == len(normal_slots), "Unexpected sparse normalized N tensor")
    else:
        data.require(normal_images is None and not prepared.replay_records, "Empty pairing contains N input")

    assets = DecodedAssets()
    contexts = {}
    boxes_a, boxes_n, labels, classes, rows = [], [], [], [], []
    for a_row in prepared.plan.a_rows:
        row = prepared.native_rows[a_row]
        slot, ordinal = row["slot"], row["native_post_format_ordinal"]
        normal_slot = normal_slots[slot]
        polygon_id = row["polygon_id"]
        trusted = index.by_polygon[polygon_id]
        data.require(row["class_id"] in DECODER_CLASS and row["source_id"] == sources[slot]
                     and row["class_id"] == trusted["class_id"], "Selected pair has an out-of-scope Polygon")
        index.validate_native_region(row)
        if slot not in contexts:
            contexts[slot] = _slot_context(prepared, slot, normal_slot, sources, index, assets, trusted, image_hw)
        context = contexts[slot]
        trace = context["trace"]
        data.require(trusted["n_sha256"] == context["n_sha256"]
                     and trace.native_target_rows[ordinal]["polygon_id"] == polygon_id,
                     "ROI target or its shared pseudo-normal changed")
        box, clipped = _expanded_roi(trace.native_boxes[ordinal], image_hw)
        class_id = DECODER_CLASS[row["class_id"]]
        target, counts = _roi_labels(box, context["valid"], context["polygons"], polygon_id, class_id, context["retained"])
        boxes_a.append([slot, *box])
        boxes_n.append([normal_slot, *box])
        labels.append(target)
        classes.append(class_id)
        rows.append({"roi": len(rows) + 1, "decoder_class": class_id, "frame_clipped": clipped,
                     "slot_a": slot, "slot_n": normal_slot,
                     "proto_width": float((box[2] - box[0]) / STRIDE),
                     "proto_height": float((box[3] - box[1]) / STRIDE), **counts})
    assets.postcheck()
    target = torch.from_numpy(np.asarray(labels, dtype=np.int64).reshape(-1, ROI_SIZE, ROI_SIZE))
    foreground_class = torch.tensor(classes, dtype=torch.long)
    boxes_a = torch.tensor(boxes_a, dtype=torch.float32).reshape(-1, 5)
    boxes_n = torch.tensor(boxes_n, dtype=torch.float32).reshape(-1, 5)
    native_sha = data.native_batch_digest(batch)
    evidence = {
        "native_batch_sha256": native_sha,
        "pair_manifest_sha256": data.MANIFEST_SHA256, "native_identity_sha256": data.NATIVE_IDENTITY_SHA256,
        "matching_sha256": prepared.plan.sha256,
        "replay_trace_sha256": data.digest([trace.sha256 for trace in batch["j2_replay"]]),
        "normal_replay_sha256": data.digest(list(prepared.replay_records)),
        "target_bytes_sha256": data.tensor_summary(target)["bytes_sha256"],
        "boxes_a_bytes_sha256": data.tensor_summary(boxes_a)["bytes_sha256"],
        "boxes_n_bytes_sha256": data.tensor_summary(boxes_n)["bytes_sha256"],
        "batch_size": len(sources), "native_target_count": len(batch["cls"]),
        "selected_pair_count": len(rows), "normal_image_count": len(normal_slots),
        "decoder_class_counts": dict(sorted(Counter(classes).items())),
        "valid_pair_count": sum(r["ignored_centers"] < ROI_SIZE ** 2 for r in rows),
        "foreground_survival_count": sum(r["foreground_centers"] > 0 for r in rows),
        "geometry": rows,
    }
    auxiliary = {"normal_images": normal_images, "boxes_a": boxes_a, "boxes_n": boxes_n,
                 "target": target, "foreground_class": foreground_class}
    return {"native_batch": batch, "regions": regions, "groups": groups, "auxiliary": auxiliary, "evidence": evidence}


def load_packet(path):
    """Check the fixed archived TRAIN binding, then apply the production target adapter."""
    frozen, receipt = _sealed_exposure(path)
    output = adapt_prepared(frozen["prepared"])
    evidence = output["evidence"]
    data.require(evidence["batch_size"] == 32, "Integration requires one actual native Batch32")
    evidence.update({
        "step": frozen["step"], "sealed_packet_sha256": receipt["sha256"],
        "sealed_source_record_sha256": receipt["source_record_sha256"],
        "train_packet_manifest_sha256": TRAIN_MANIFEST_SHA256, "train_profile_sha256": TRAIN_PROFILE_SHA256,
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import torch

    data.require(not torch.cuda.is_initialized(), "TRAIN geometry must stay on CPU")
    audits = [load_packet(sealed_path(step))["evidence"] for step in (*FIXED_STEPS, EMPTY_STEP)]
    data.require(not torch.cuda.is_initialized(), "TRAIN geometry unexpectedly initialized CUDA")
    write_json_exclusive(args.output, {
        "schema": "PCSS_V04_TRAIN_GEOMETRY_V1", "fixed_steps": list(FIXED_STEPS), "empty_step": EMPTY_STEP,
        "batch_selection": "predeclared sealed full Batch32 with archived Exact J1/R5 parity and S=12,15,18",
        "roi": {"factor": ROI_FACTOR, "size": ROI_SIZE, "feature_stride": STRIDE, "aligned": True,
                "box": "native augmented GT xywh in image edge coordinates, expanded and clipped to image frame",
                "labels": "continuous center membership of every projected frozen GT Polygon; valid uses full nearest replay",
                "priority": "invalid/outside ignore, valid target foreground, valid other GT ignore, valid non-GT background"},
        "guards": {"training": 0, "model_forwards": 0, "cuda_initialized": False, "VAL": 0, "TEST": 0,
                   "normal_images_replayed": 0, "frozen_writes": 0},
        "packets": audits,
    })


if __name__ == "__main__":
    main()
