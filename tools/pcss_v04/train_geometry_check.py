"""Check PCSS target geometry edge cases and summarize the real TRAIN receipt."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import roi_align

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.pcss_v04.train_packets import (
    DECODER_CLASS, EMPTY_STEP, FIXED_STEPS, IGNORE, ROI_SIZE, STRIDE,
    _bin_centers, _roi_labels, _sealed_exposure, sealed_path,
)


def _rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def check_label_priority():
    expected_class_map = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 6: 6}
    require(DECODER_CLASS == expected_class_map, "Frozen six-class target map changed")
    box = np.array([-4, -4, 28, 28], dtype=np.float32)
    valid = np.ones((24, 24), dtype=bool)
    valid[1, 1] = valid[11, 11] = False
    polygons = {"target": _rectangle(-3, -3, 7, 7), "other_native_class_5": _rectangle(5, 5, 13, 13)}
    # Bin centers in both axes are -3, -1, 1, ..., 27. The other GT is
    # intentionally absent from the set of instances retained by native Format.
    cases = {"outside_target": (0, 0), "invalid_target": (2, 2), "foreground": (3, 3),
             "target_over_other": (5, 5), "other_only": (6, 6), "invalid_other": (7, 7),
             "clean_background": (9, 9), "outside_background": (15, 15)}
    records = {}
    for native_class, decoder_class in expected_class_map.items():
        labels, counts = _roi_labels(box, valid, polygons, "target", decoder_class, {"target"})
        observed = {name: int(labels[index]) for name, index in cases.items()}
        require(observed == {"outside_target": IGNORE, "invalid_target": IGNORE, "foreground": decoder_class,
                             "target_over_other": decoder_class, "other_only": IGNORE, "invalid_other": IGNORE,
                             "clean_background": 0, "outside_background": IGNORE},
                "Invalid/outside, target or other GT precedence changed")
        require(set(np.unique(labels)) == {IGNORE, 0, decoder_class}
                 and counts["dropped_other_gt_ignore_centers"] == counts["other_gt_ignore_centers"] > 0
                 and counts["same_target_precedence_centers"] > 0,
                "Other native GT changed target categories or was unexpectedly removed")
        records[native_class] = observed
    return records, counts


def check_aligned_bin_centers():
    # Away from tensor boundaries bilinear interpolation on a linear ramp is
    # exact. Averaging the 2x2 aligned sample grid recovers the bin center.
    coords = torch.arange(160, dtype=torch.float32)
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    features = torch.stack([x, y]).unsqueeze(0)
    box = np.array([25.25, 46.5, 87.75, 180.75], dtype=np.float32)
    roi = torch.from_numpy(np.concatenate((np.array([0], dtype=np.float32), box))[None, :])
    sample = roi_align(features, roi, (ROI_SIZE, ROI_SIZE), spatial_scale=1 / STRIDE,
                       sampling_ratio=2, aligned=True)[0].permute(1, 2, 0).numpy()
    err = float(np.max(np.abs(sample - (_bin_centers(box) / STRIDE - 0.5))))
    require(err <= 1e-5, "Categorical target bins do not match aligned Proto feature coordinates")
    return err


def summarize_train_receipt(path):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    packets = receipt["packets"]
    require(receipt["schema"] == "PCSS_V04_TRAIN_GEOMETRY_V1"
             and [packet["step"] for packet in packets] == [*FIXED_STEPS, EMPTY_STEP]
             and all(packet["batch_size"] == 32 for packet in packets), "Unexpected real TRAIN receipt")
    counts = Counter()
    classes = Counter()
    for packet in packets[:-1]:
        for name in ("selected_pair_count", "valid_pair_count", "foreground_survival_count"):
            counts[name] += packet[name]
        classes.update(packet["decoder_class_counts"])
        for row in packet["geometry"]:
            counts.update({name: int(value) for name, value in row.items() if name.endswith("_centers")})
            counts["frame_clipped_rois"] += int(row["frame_clipped"])
    empty = packets[-1]
    require(empty["selected_pair_count"] == empty["normal_image_count"] == len(empty["geometry"]) == 0,
            "Expected empty archived selection and no N input")
    archived, _ = _sealed_exposure(sealed_path(EMPTY_STEP))
    candidate_counts = archived["prepared"].coverage["candidate_counts"]
    return {"sha256": sha256(path), "totals": dict(counts), "decoder_class_counts": dict(classes),
            "unobserved_target_classes": sorted(set(DECODER_CLASS.values()) - {int(value) for value in classes}),
            "archive_empty": {"native_step": EMPTY_STEP, "selected_pair_count": 0, "normal_image_count": 0,
                              "pre_matching_support_complete_candidates": candidate_counts["support_complete_candidates"],
                              "meaning": "No eligible S rows selected by the archived closed matching."
                                         " Pre-matching same-source candidates still exist."}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-geometry", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    require(not torch.cuda.is_initialized(), "Target geometry check must stay on CPU")
    labels, counts = check_label_priority()
    error = check_aligned_bin_centers()
    summary = summarize_train_receipt(args.train_geometry)
    require(not torch.cuda.is_initialized(), "Target geometry check initialized CUDA")
    write_json_exclusive(args.output, {
        "schema": "PCSS_V04_TRAIN_ROI_CENTER_CHECK_V1", "status": "PASS",
        "synthetic": {"labels_by_native_class": labels, "center_counts_per_class": counts,
                      "roi_align_ramp_max_abs_error_feature_pixels": error},
        "real_train_receipt": summary,
        "guards": {"training": 0, "model_forwards": 0, "cuda_initialized": False, "VAL": 0, "TEST": 0},
    })


if __name__ == "__main__":
    main()
