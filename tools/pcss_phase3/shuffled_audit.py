"""Verify donor geometry on frozen TRAIN ReplayTrace metadata before C5 training."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv
import json
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torchvision.ops import roi_align
from ultralytics.utils.instance import Instances
from ultralytics.utils.ops import resample_segments, segments2boxes

from tools.exp17.engineering.augmentation import _native_operation, _valid_operation, array_sha
from tools.exp18 import data
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.native_adapter import _replay_reference
from tools.exp18.pairing import CandidateExposure, MatchingConfig, legal_pair
from tools.exp18.protocol import make_protocol
from tools.exp18.replay import DecodedAssets
from tools.pcss_v04 import train_packets as native
from tools.pcss_v04.geometry_audit import ANCHOR_REL, ANCHOR_SHA
from tools.pcss_v04.pilot_packets import FROZEN_ROOT, FROZEN_SUMMARY_SHA256

SOURCE = Path(__file__).resolve().parents[2]
C2_LEDGER = Path("/root/p2h200_seed42_20261207_r2/formal/c2/steps.jsonl")
C2_LEDGER_SHA = "0698b04674278e1b98a872eb949681e1ba2f237934e8354e8f0c722cc9ab123e"
REPLAY = {"replay_summary": FROZEN_ROOT / "summary.json", "replay_summary_sha256": FROZEN_SUMMARY_SHA256,
          "replay_epochs_root": FROZEN_ROOT / "epochs"}
REFERENCE = make_protocol(200)
SIZE_CALIPER = 2.5
ASPECT_CALIPER = 1.25
INDEX = None
C2 = None


def unpack(value):
    if isinstance(value, dict):
        if {"dtype", "shape", "values"} == set(value):
            return np.asarray(value["values"], dtype=value["dtype"]).reshape(value["shape"])
        return {key: unpack(child) for key, child in value.items()}
    if isinstance(value, list):
        return [unpack(child) for child in value]
    return value


@lru_cache(maxsize=668)
def initial_instances(source_id, count):
    native_rows = INDEX.train[source_id]["native_labels"]
    inputs = [np.asarray(row["normalized_native_coordinates"], dtype=np.float32).reshape(-1, 2) for row in native_rows]
    boxes = segments2boxes(inputs)
    segments = np.stack(resample_segments([x.copy() for x in inputs], n=count))
    classes = np.asarray([row["class_id"] for row in native_rows], dtype=np.float32).reshape(-1, 1)
    identity = tuple({key: row[key] for key in ("polygon_id", "class_id", "normalized_native_coordinates")}
                     for row in native_rows)
    return boxes, segments, classes, identity


def native_geometry(compact, source_id):
    """Replay native instance methods using only fixed dimensions and operation parameters."""
    loaded, original = tuple(compact["loaded_hw"]), tuple(compact["original_hw"])
    boxes, segments, classes, identities = initial_instances(source_id, compact["initial_native_segments"]["shape"][1])
    require(array_sha(boxes) == compact["initial_native_boxes"]["sha256"] and
            array_sha(segments) == compact["initial_native_segments"]["sha256"], "Initial native geometry fingerprint differs")
    shape = loaded
    labels = {"instances": Instances(boxes.copy(), segments.copy(), bbox_format="xywh", normalized=True),
              "cls": classes.copy(), "img": np.empty((*shape, 3), dtype=np.uint8)}
    rows = list(identities)
    steps = []
    for item in compact["steps"]:
        step = SimpleNamespace(operation=item["operation"], params=unpack(item["params"]), config=unpack(item["config"]),
                               input_hw=tuple(item["input_hw"]), output_hw=tuple(item["output_hw"]))
        require(step.input_hw == shape, "Compact geometry operation shape chain differs")
        shape = step.output_hw
        labels["img"] = np.empty((*shape, 3), dtype=np.uint8)
        steps.append(step)
        if step.operation in ("LetterBox", "RandomPerspective", "RandomFlip"):
            operation = _native_operation(step)
            if step.operation == "RandomPerspective":
                kept = unpack(item["keep"])
                observed = operation.box_candidates

                def check_keep(*args, **kwargs):
                    actual = observed(*args, **kwargs)
                    require(np.array_equal(actual, kept), "Replayed perspective retained a different native subset")
                    return actual

                operation.box_candidates = check_keep
                rows = [row for row, retain in zip(rows, kept, strict=True) if retain]
            labels = operation.apply_instances(labels, step.params)
        elif step.operation == "Format":
            operation = _native_operation(step)
            labels = operation.apply_instances(labels, operation.get_params(labels))
            if item["order"] is not None:
                rows = [rows[int(i)] for i in unpack(item["order"])]
        elif step.operation in native.INACTIVE_SPATIAL:
            require(not step.params.get("enabled") and not step.params.get("active"), "A spatial replay operation is unsupported")
        else:
            require(step.operation == "RandomHSV", "Unknown frozen replay operation")
    for field, key in (("bboxes", "native_boxes"), ("cls", "native_classes"), ("masks", "native_masks")):
        require(array_sha(labels[field]) == compact[key]["sha256"], f"Native {field} differs from sealed replay")
    require([row["polygon_id"] for row in rows] == [row["polygon_id"] for row in compact["native_target_rows"]],
            "Exact native keep/order Polygon identity differs")
    return SimpleNamespace(original_hw=original, loaded_hw=loaded, initial_resize=unpack(compact["initial_resize"]),
                           steps=steps, initial_identities=identities, native_boxes=labels["bboxes"].numpy(),
                           native_target_rows=compact["native_target_rows"])


@lru_cache(maxsize=96)
def original_common(source_id, polygon_id):
    record = INDEX.by_polygon[polygon_id]
    assets = DecodedAssets(max_bytes=12 * 1024 ** 2)
    require(record["source_id"] == source_id and record["split"] == "train", "C5 opened outside frozen TRAIN Valid masks")
    sides = [assets.read(INDEX.asset_path(record, kind), record[field], kind)
             for kind, field in (("source_valid", "source_valid_mask_sha256"), ("n_valid", "n_valid_mask_sha256"))]
    assets.postcheck()
    require(sides[0].shape == sides[1].shape, "Frozen A and N Valid masks differ in frame")
    return np.ascontiguousarray((sides[0] > 0) & (sides[1] > 0), dtype=np.uint8)


def valid_replay(mask, trace):
    require(mask.shape == trace.original_hw, "Frozen Valid mask differs from its original frame")
    for op in trace.initial_resize:
        require(tuple(mask.shape) == tuple(op["input_hw"]), "Initial Valid resize input differs")
        mask = cv2.resize(mask, tuple(op["dsize"]), interpolation=cv2.INTER_NEAREST)
    for step in trace.steps:
        mask = _valid_operation(mask, step)
    require(mask.shape == (640, 640), "Frozen Valid replay does not terminate at 640×640")
    return np.ascontiguousarray(mask, dtype=bool)


def roi_center_valid(box, valid):
    points = native._bin_centers(box)
    x, y = points[..., 0], points[..., 1]
    inside = (x >= 0) & (x < valid.shape[1]) & (y >= 0) & (y < valid.shape[0])
    eligible = np.zeros_like(inside)
    eligible[inside] = valid[np.floor(y[inside]).astype(int), np.floor(x[inside]).astype(int)]
    return eligible


def exact_targets(row, candidates):
    contexts, n_masks = {}, []
    p3_slots = {slot: i for i, slot in enumerate(row["matching"]["selected_a_slots"])}
    labels, true_a, true_n, center, original_boxes = [], [], [], [], []
    n_records = {record["a_slot"]: record for record in row["N_replay"]}
    for candidate in candidates:
        slot, key, ordinal = candidate.a_slot, candidate.polygon_id, candidate.native_post_format_ordinal
        trusted = INDEX.by_polygon[key]
        replay = n_records[slot]
        source = INDEX.train[candidate.source_id]
        compact = row["traces"][slot]
        require(replay["n_slot"] == p3_slots[slot] and replay["trace_sha256"] == compact["trace_sha256"]
                and replay["source_id"] == candidate.source_id and trusted["n_sha256"] == candidate.n_sha256 == replay["n_sha256"],
                "Donor ROI does not resolve to its own frozen N/trace identity")
        if slot not in contexts:
            trace = native_geometry(compact, candidate.source_id)
            valid = valid_replay(original_common(candidate.source_id, key), trace)
            gt = native._full_polygons(trace, source, (640, 640))
            retained = {r["polygon_id"] for r in trace.native_target_rows}
            contexts[slot] = (trace, valid, gt, retained)
        trace, valid, gt, retained = contexts[slot]
        require(trace.native_target_rows[ordinal]["polygon_id"] == key, "Selected A/native Polygon ordinal differs")
        box, _ = native._expanded_roi(trace.native_boxes[ordinal], (640, 640))
        target, _ = native._roi_labels(box, valid, gt, key, native.DECODER_CLASS[candidate.class_id], retained)
        labels.append(target)
        true_a.append((slot, *box))
        true_n.append((p3_slots[slot], *box))
        center.append(roi_center_valid(box, valid))
        points = np.asarray(trusted["source_coordinates"], dtype=np.float32)
        original_boxes.append((points.max(axis=0) - points.min(axis=0)) / trusted["source_size"])
    for slot in p3_slots:
        valid = contexts[slot][1]
        n_masks.append(valid.reshape(160, 4, 160, 4).all(axis=(1, 3)))
    true_a = torch.tensor(true_a, dtype=torch.float32).reshape(-1, 5)
    true_n = torch.tensor(true_n, dtype=torch.float32).reshape(-1, 5)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1, 16, 16)
    if len(candidates):
        cells = torch.from_numpy(np.asarray(n_masks)).to(torch.float32)[:, None]
        support = roi_align(cells, true_n, (16, 16), spatial_scale=.25, sampling_ratio=2, aligned=True)[:, 0].numpy()
    else:
        support = np.zeros((0, 16, 16), dtype=np.float32)
    return true_a, true_n, labels, np.asarray(center, dtype=bool).reshape(-1, 16, 16), support, original_boxes


def provenance(row, c2, a_boxes, n_boxes, target):
    target_sha = data.tensor_summary(torch.from_numpy(target))["bytes_sha256"]
    trace_sha = digest([trace["trace_sha256"] for trace in row["traces"]])
    binding = {"native_batch_sha256": row["native"]["augmented_tensors_sha256"],
               "matching_sha256": row["matching"]["sha256"], "trace_sha256": trace_sha,
               "normal_replay_sha256": digest(row["N_replay"]), "target_bytes_sha256": target_sha,
               "boxes_a_bytes_sha256": data.tensor_summary(a_boxes)["bytes_sha256"],
               "true_boxes_n_bytes_sha256": data.tensor_summary(n_boxes)["bytes_sha256"]}
    require(all(c2[key] == binding[key] for key in ("native_batch_sha256", "matching_sha256", "trace_sha256"))
            and c2["n_replay_sha256"] == binding["normal_replay_sha256"]
            and c2["roi_target_sha256"] == binding["target_bytes_sha256"] and c2["normal_images"] == len(row["N_replay"]),
            "C2 historical target/replay bytes differ from the reconstructed condition")
    return binding


def constrained_permutation(row, candidates, boxes, target, centers, support, original_boxes, historical):
    """Search only a closed assignment on the identical C2 N image/ROI population."""
    count = len(candidates)
    checks = ("legacy_plus_different_n", "center_complete", "center_and_fg_footprint_complete",
              "center_and_nominal_footprint_complete", "phase1_calipers", "all_constraints")
    if count == 0:
        return (), {name: 0 for name in checks}
    geometry = (boxes[:, 3:] - boxes[:, 1:3]).numpy()
    full = support >= 1 - 1e-6
    background = target == 0
    foreground = target > 0
    supervised = target != -100
    limits = {name: np.zeros((count, count), dtype=bool) for name in checks}
    cost = np.zeros((count, count), dtype=np.float64)
    for i, a in enumerate(candidates):
        ah, aw = row["traces"][a.a_slot]["original_hw"]
        for j, n in enumerate(candidates):
            if not legal_pair(a, n, MatchingConfig()) or a.n_sha256 == n.n_sha256 or a.source_id == n.source_id:
                continue
            nh, nw = row["traces"][n.a_slot]["original_hw"]
            aspect = abs(np.log((aw / ah) / (nw / nh)))
            scale = np.abs(np.log(geometry[i] / geometry[j]))
            source_roi_scale = np.abs(np.log(original_boxes[i] / original_boxes[j]))
            central = bool((supervised[i] & centers[i] & ~centers[j]).any())
            fg = bool((foreground[i] & full[i] & ~full[j]).any())
            lost_bg = int((background[i] & full[i] & ~full[j]).sum())
            supported = not (central or fg or lost_bg)
            phase1_shape = max(scale) <= np.log(SIZE_CALIPER) and aspect <= np.log(ASPECT_CALIPER)
            limits["legacy_plus_different_n"][i, j] = True
            limits["center_complete"][i, j] = not central
            limits["center_and_fg_footprint_complete"][i, j] = not (central or fg)
            limits["center_and_nominal_footprint_complete"][i, j] = supported
            limits["phase1_calipers"][i, j] = phase1_shape
            limits["all_constraints"][i, j] = phase1_shape and supported
            tie = int(digest([row["native"]["step"], a.identity_sha256, n.identity_sha256])[:4], 16) / 65536
            cost[i, j] = float(lost_bg * 1000 + 10 * (scale.sum() + source_roi_scale.sum() + aspect)
                               + (j != historical[i]) + tie / 2)
    results = {}
    permutation = None
    for name in checks:
        mask = limits[name]
        ii, jj = linear_sum_assignment(np.where(mask, cost, 1e12))
        results[name] = int(np.count_nonzero(mask[ii, jj]))
        if name == "all_constraints" and results[name] == count:
            require(tuple(ii) == tuple(range(count)), "Candidate matching order changed")
            permutation = tuple(int(x) for x in jj)
    return permutation, results


def audit_epoch(epoch):
    rows = _replay_reference(REPLAY, REFERENCE, epoch)
    plan_rows, geometry_rows = [], []
    for row in rows:
        step = row["native"]["step"]
        c2 = C2[step]
        matching = row["matching"]
        candidates = tuple(CandidateExposure.from_mapping(r) for r in matching["selected_candidates"])
        permutation = tuple(matching["permutation"])
        require(set(permutation) == set(range(len(candidates))) and len(permutation) == len(candidates),
                "Frozen EXP18 donor assignment is not a complete permutation")
        pairs = tuple((a, candidates[j]) for a, j in zip(candidates, permutation, strict=True))
        require(all(legal_pair(a, n, MatchingConfig()) for a, n in pairs), "Frozen historical donor identity differs")
        a_boxes, n_boxes, target, centers, support, original_boxes = exact_targets(row, candidates)
        binding = provenance(row, c2, a_boxes, n_boxes, target)
        alternate, feasible = constrained_permutation(row, candidates, n_boxes, target, centers, support,
                                                      original_boxes, permutation)
        donor_boxes = n_boxes[torch.tensor(permutation, dtype=torch.long)]
        supervised = target != -100
        foreground = target > 0
        full_support = support >= (1 - 1e-6)
        for i, ((a, n), j) in enumerate(zip(pairs, permutation, strict=True)):
            recipient_frame = np.asarray(row["traces"][a.a_slot]["original_hw"], dtype=float)
            donor_frame = np.asarray(row["traces"][n.a_slot]["original_hw"], dtype=float)
            pix_a = (a_boxes[i, 3:] - a_boxes[i, 1:3]).numpy()
            pix_n = (n_boxes[j, 3:] - n_boxes[j, 1:3]).numpy()
            added_unsupported = supervised[i] & full_support[i] & ~full_support[j]
            geometry_rows.append({"step": step, "roi": i, "recipient_polygon": a.polygon_id, "recipient_group": a.group_id,
                                  "donor_polygon": n.polygon_id, "donor_group": n.group_id, "class_id": a.class_id,
                                  "recipient_n_sha256": a.n_sha256, "donor_n_sha256": n.n_sha256,
                                  "same_n_bytes": int(a.n_sha256 == n.n_sha256),
                                  "supervised_bins": int(supervised[i].sum()), "foreground_bins": int(foreground[i].sum()),
                                  "new_center_invalid": int((supervised[i] & centers[i] & ~centers[j]).sum()),
                                  "new_foreground_center_invalid": int((foreground[i] & centers[i] & ~centers[j]).sum()),
                                  "new_footprint_invalid": int(added_unsupported.sum()),
                                  "new_foreground_footprint_invalid": int((foreground[i] & added_unsupported).sum()),
                                  "true_footprint_invalid": int((supervised[i] & ~full_support[i]).sum()),
                                  "shuffled_footprint_invalid": int((supervised[i] & ~full_support[j]).sum()),
                                  "augmented_width_ratio": float(max(pix_a[0] / pix_n[0], pix_n[0] / pix_a[0])),
                                  "augmented_height_ratio": float(max(pix_a[1] / pix_n[1], pix_n[1] / pix_a[1])),
                                  "original_shape_ratio_max": float(np.maximum(original_boxes[i] / original_boxes[j],
                                                                               original_boxes[j] / original_boxes[i]).max()),
                                  "frame_side_ratio_max": float(np.maximum(recipient_frame / donor_frame,
                                                                            donor_frame / recipient_frame).max()),
                                  "source_aspect_ratio": float(np.exp(abs(np.log((recipient_frame[0] / recipient_frame[1]) /
                                                                                 (donor_frame[0] / donor_frame[1]))))),
                                  "same_hsv_augmentation": int(next(x["params"].get("sampled_hsv_gains") for x in row["traces"][a.a_slot]["steps"]
                                                                   if x["operation"] == "RandomHSV") ==
                                                               next(x["params"].get("sampled_hsv_gains") for x in row["traces"][n.a_slot]["steps"]
                                                                    if x["operation"] == "RandomHSV"))})
        require(sum(bool(x.any()) for x in supervised) == c2["active_rois"], "C5 active exposure differs from C2")
        plan_rows.append({"step": step, **binding, "permutation": list(permutation),
                          "shuffled_boxes_n_bytes_sha256": data.tensor_summary(donor_boxes)["bytes_sha256"],
                          "normal_image_count": len(row["N_replay"]), "matched_roi_count": len(candidates),
                          "within_batch_constraints_maximum_cardinality": feasible,
                          "strict_complete_permutation": list(alternate) if alternate is not None else None,
                          "strict_complete_boxes_n_sha256": (data.tensor_summary(
                              n_boxes[torch.tensor(alternate, dtype=torch.long)])["bytes_sha256"] if alternate is not None else None)})
    return plan_rows, geometry_rows


def main():
    global INDEX, C2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epoch-count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    require(0 < args.epoch_count <= 200 and 0 < args.workers <= 20 and not torch.cuda.is_initialized(),
            "Expected a bounded CPU-only frozen replay geometry audit")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    INDEX = native._train_index()
    require(sha256(C2_LEDGER) == C2_LEDGER_SHA, "Frozen Phase 2 C2 ledger SHA256 differs")
    C2 = {row["step"]: row for row in (json.loads(line) for line in C2_LEDGER.read_bytes().splitlines())}
    require(set(C2) == set(range(1, 4201)), "The Phase 2 C2 updates differ")
    cohort_path = SOURCE / ANCHOR_REL
    require(sha256(cohort_path) == ANCHOR_SHA, "Frozen 497 ROI cohort ledger differs")
    with cohort_path.open(newline="", encoding="utf-8-sig") as stream:
        exposures = {row["polygon_id"]: int(row["aux_exposures"]) for row in csv.DictReader(stream)
                     if int(row["aux_exposures"]) > 0}
    plans, observations = [], []
    if args.workers == 1:
        results = map(audit_epoch, range(args.epoch_count))
        for plan, stats in results:
            plans.extend(plan)
            observations.extend(stats)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
            for index, (plan, stats) in enumerate(pool.map(audit_epoch, range(args.epoch_count)), 1):
                plans.extend(plan)
                observations.extend(stats)
                if index % 10 == 0:
                    print(f"Verified {index}/{args.epoch_count} frozen replay epochs", flush=True)
    recipient_counts = Counter(row["recipient_polygon"] for row in observations)
    donor_counts = Counter(row["donor_polygon"] for row in observations)
    require(recipient_counts == donor_counts, "Shuffled N marginal exposure differs from C2")
    if args.epoch_count == 200:
        require(recipient_counts == exposures and len(exposures) == 497, "Exact 497 Polygon / 22,437 C5 exposure differs")
    plan_path = args.output / "SHUFFLE_REPLAY_PLAN.jsonl"
    with plan_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in plans:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    table = args.output / "SHUFFLE_GEOMETRY_PRIVATE.csv"
    with table.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=observations[0].keys())
        writer.writeheader()
        writer.writerows(observations)
    grouped = {}
    for cls in ("ALL", "0", "1", "2", "3", "4", "6"):
        selected = [row for row in observations if cls == "ALL" or str(row["class_id"]) == cls]
        if selected:
            grouped[cls] = {"exposures": len(selected), "polygons": len({row["recipient_polygon"] for row in selected})}
            for key in ("supervised_bins", "foreground_bins", "same_n_bytes", "same_hsv_augmentation",
                        "new_center_invalid", "new_foreground_center_invalid",
                        "new_footprint_invalid", "new_foreground_footprint_invalid", "true_footprint_invalid", "shuffled_footprint_invalid"):
                grouped[cls][key] = sum(row[key] for row in selected)
                grouped[cls][f"roi_nonzero_{key}"] = sum(row[key] > 0 for row in selected)
            for key in ("augmented_width_ratio", "augmented_height_ratio", "original_shape_ratio_max", "frame_side_ratio_max",
                        "source_aspect_ratio"):
                grouped[cls][key] = {"median": float(np.median([row[key] for row in selected])),
                                     "p95": float(np.quantile([row[key] for row in selected], .95)),
                                     "max": max(row[key] for row in selected)}
    constraints = {}
    for name in plans[0]["within_batch_constraints_maximum_cardinality"]:
        lacking = [row["matched_roi_count"] - row["within_batch_constraints_maximum_cardinality"][name] for row in plans]
        constraints[name] = {"steps_without_complete_assignment": sum(delta > 0 for delta in lacking),
                             "sum_of_assignment_shortfalls": sum(lacking)}
    report = {"status": "DIAGNOSTIC_REVIEW_REQUIRED", "epochs": args.epoch_count, "steps": len(plans),
              "same_n_image_batch": True, "objectives_unchanged": True, "n_image_exposures": sum(p["normal_image_count"] for p in plans),
              "active_steps": sum(bool(p["matched_roi_count"]) for p in plans), "c2_steps_sha256": C2_LEDGER_SHA,
              "frozen_replay_summary_sha256": FROZEN_SUMMARY_SHA256, "cohort_sha256": ANCHOR_SHA,
              "replay_plan_sha256": sha256(plan_path), "private_geometry_sha256": sha256(table), "coverage": grouped,
              "complete_assignment_constraints": constraints, "source_aspect_caliper": ASPECT_CALIPER,
              "roi_side_caliper": SIZE_CALIPER}
    write_json_exclusive(args.output / "SHUFFLE_AUDIT.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
