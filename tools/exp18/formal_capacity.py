"""Compute the H200 storage budget from sealed observations without model or split access."""

from collections import Counter
import csv
import math
from pathlib import Path

from .amp_gate import ACTIVITY, ACTIVITY_SHA, GIB, STEP_INDEX, STEP_SHA
from .common import require, sha256


def training_population(repo):
    steps, activity = repo / STEP_INDEX, repo / ACTIVITY
    require(sha256(steps) == STEP_SHA and sha256(activity) == ACTIVITY_SHA, "Sealed TRAIN ledgers differ")
    normals = Counter()
    with steps.open(encoding="utf-8", newline="") as data, activity.open(encoding="utf-8", newline="") as matches:
        for index, (a, n) in enumerate(zip(csv.DictReader(data), csv.DictReader(matches), strict=True), 1):
            epoch, pos = divmod(index - 1, 21)
            require(int(a["step"]) == int(n["step"]) == index and int(a["epoch"]) == int(n["epoch"]) == epoch + 1
                    and a["record_sha256"] == n["record_sha256"] and a["matching_sha256"] == n["matching_sha256"]
                    and int(a["images"]) == (28 if pos == 20 else 32), "Sealed batch identity differs")
            normals[epoch + 1] += int(n["N_replays"])
    require(len(normals) == 200 and sum(normals.values()) == 20470, "H200 epoch or N population differs")
    return normals


def val_envelope(*, passes, images, instances, max_det, mask_side, allocation_unit):
    detections = images * max_det
    # Image-local packing cannot exceed independent per-mask b64 padding.
    mask_bytes = 4 * math.ceil(math.ceil(mask_side**2 / 8) / 3) * (detections + instances)
    # Entrypoint reservations include two float IoU matrices and four copies of 10
    # one-to-one identity lists (native and original ordinals, box and mask).
    iou_bytes = 2 * max_det * instances * 32
    matching_bytes = 4 * 10 * instances * 32
    box_class_conf_bytes = (detections + instances) * 6 * 32
    wrapper_bytes = 16 * 1024 * images
    record_bytes = mask_bytes + iou_bytes + matching_bytes + box_class_conf_bytes + wrapper_bytes
    # Size the gzip artifacts near uncompacted JSON for data without a measured
    # compression ceiling. The extra 1% and allocation slack are budget allowances.
    pass_bytes = record_bytes + math.ceil(record_bytes / 100) + allocation_unit * (images + 2) + 2 * 1024**2
    return {"passes": passes, "image_records": images * passes, "mask_grid": [mask_side, mask_side],
            "max_detections_per_image": max_det, "base64_masks_per_pass_bytes": mask_bytes,
            "iou_per_pass_bytes": iou_bytes, "matching_per_pass_bytes": matching_bytes,
            "box_class_confidence_per_pass_bytes": box_class_conf_bytes, "wrapper_per_pass_bytes": wrapper_bytes,
            "planning_per_pass_bytes": pass_bytes, "planning_all_passes_bytes": pass_bytes * passes}


def capacity(repo, live, cold, archive, runtime):
    require(cold["status"] == "V2_COLD_RESTORE_GPU_PASS_PENDING_REVIEW"
            and live["status"] == "LIVE_XFS_PROJECT_CAPACITY_AND_VAL_METADATA", "Storage observations are not bound")
    val = live["val_metadata_only"]
    require(val["images"] == 154 and val["expected_instances"] == 296
            and val["val_config"]["train"] is None and val["val_config"]["val"] == "images/val",
            "VAL-only metadata differs")
    n = training_population(repo)
    observations = archive["R5_archive_observations"]
    a_rows = archive["TRAIN_R5_A_batches_only"]
    a_sizes = [sum(row["allocated"] for row in rows) for rows in a_rows.values()]
    require(len(a_sizes) == 2 and all(len(rows) == 21 for rows in a_rows.values()), "R5 cache observations incomplete")
    n_pixels = 4 * 640 * 640 * 3 + 160 * 160
    # Actual sealed N packet has an archive wrapper relative to historical A.
    # Take the largest observed remainder and allocate full 4KiB slack per batch.
    r5_archive_a = {2064: a_rows["98"][5]["size"], 2071: a_rows["98"][12]["size"],
                    2079: a_rows["98"][20]["size"]}
    observed_normals = {2064: 9, 2071: 0, 2079: 6}
    overhead = max(row["bytes"] - r5_archive_a[row["step"]] - observed_normals[row["step"]] * n_pixels
                   for row in live["existing_packets"] if row["step"] in r5_archive_a)
    unit = live["project"]["allocation_unit"]
    batch_overhead = (math.ceil(overhead / unit) + 1) * unit
    a_budget = max(a_sizes) + 21 * batch_overhead
    largest_n, second_n = sorted(n.values(), reverse=True)[:2]
    checkpoint = cold["checkpoint_largest_bytes"]
    checkpoint_budget = math.ceil(checkpoint / unit) * unit
    weight = observations["best"]["max_bytes"]
    last = observations["last"]["max_bytes"]
    journal_row = 16 * 1024
    # Three arms, 4200 physical steps before replay. Keep one separate incident
    # of work space and never claim an unbounded recovery forecast.
    journal = (3 * 4200 * 2 + 3 * 105 * 2 + 480 * 2 + 120 * 12) * journal_row
    categories = {
        "9_permanent_checkpoints": 9 * checkpoint_budget, "6_rolling_checkpoints": 6 * checkpoint_budget,
        "checkpoint_publication": checkpoint_budget,
        "best_6_plus_new_publication": 7 * math.ceil(weight / unit) * unit,
        "last_6": 6 * math.ceil(last / unit) * unit,
        "6_resident_epoch_caches": 6 * a_budget + 2 * (largest_n + second_n) * n_pixels,
        "1_recovery_or_adjacent_epoch_builder": a_budget + largest_n * n_pixels,
        "journal_with_replay_allowance": journal, "120_diagnostics": 120 * 256 * 1024,
        "manifest_logs_and_temporary": GIB,
    }
    base = sum(categories.values())
    eval_budget = val_envelope(passes=480, images=154, instances=296, max_det=300, mask_side=160, allocation_unit=unit)
    total = base + eval_budget["planning_all_passes_bytes"]
    reserve = max(8 * GIB, math.ceil(total / 5))
    require(runtime["status"] == "FORMAL_RUNTIME_TRAIN_METADATA_RESTORED" and runtime["epoch_count"] == 200,
            "Post-restore filesystem observation missing")
    available = min(live["effective_available_bytes"], runtime["project_live_free_bytes"])
    inodes = min(live["effective_available_inodes"], runtime["project_live_free_inodes"])
    inode_budget = eval_budget["image_records"] + 480 * 3 + 600 * 5 + 4096
    fits = total + reserve <= available and inode_budget <= inodes
    # If B + max(8GiB, .2B) <= disk, B <= min(disk-8GiB, disk/1.2).
    val_available = max(0, min(available - 8 * GIB, available * 5 // 6) - base)
    return {
        "status": "FORMAL_STORAGE_PLANNING_FITS" if fits else "FORMAL_STORAGE_HOLD",
        "formal_storage_gate": "PENDING_RUNTIME_ENFORCEMENT" if fits else "HOLD",
        "quota_available_bytes": available,
        "quota_total_bytes": live["project"]["total_bytes"],
        "physical_device_available_bytes": live["underlying_device"]["available_bytes"],
        "known_base_working_budget_bytes": base, "components": categories,
        "planning_total_before_reserve_bytes": total, "reserve_applied_to_planning_total_bytes": reserve,
        "planning_required_bytes": total + reserve,
        "available_for_val_while_retaining_reserve_bytes": val_available,
        "average_available_bytes_per_val_pass": val_available // 480,
        "average_available_bytes_per_val_image": val_available // (480 * 154),
        "val_planning": eval_budget,
        "val_observed_prediction_bytes": None,
        "R5_observed_max_VAL_summary_bytes": observations["summary_VAL"]["max_bytes"],
        "train_cache_observation": {"R5_A_allocated_bytes_per_epoch": a_sizes, "A_per_epoch_budget_bytes": a_budget,
            "largest_two_epoch_N_counts": [largest_n, second_n], "N_float32_image_plus_uint8_mask_bytes_per_slot": n_pixels,
            "observed_packet_overhead_bytes": overhead, "per_batch_allowance_bytes": batch_overhead,
            "whole_horizon_ledger_only": True},
        "checkpoint_max_real_bytes": checkpoint,
        "inode_available": inodes, "planning_inode_count": inode_budget,
        "prediction_file_count": eval_budget["image_records"],
        "reason": ("Planning envelope fits; runtime bounds still require enforcement." if fits else
                   "Existing quota cannot cover the lossless VAL retention envelope; no measured cap for this prediction schema."),
        "assumptions": [
            "Checkpoint count and reserve use frozen V2. The four-slot probe observations are not formal artifacts.",
            "Cache sizes use archived R5 A sizes, real sealed N packet overhead and all H200 metadata; this is a planning allowance, not a full serialized-epoch measurement.",
            "VAL envelope uses the stride-4 mask path with JSON/TXT export off and max_det=300. Actual gzip bytes are unknown.",
            "R5 VAL summary JSON does not contain EXP18 per-image masks/IoU and cannot authorize its quota.",
            "Journal and diagnostics use bounded engineering allowances, not a long-run measurement.",
        ],
        "formal_VAL_executions": 0, "TEST_accesses": 0,
    }
