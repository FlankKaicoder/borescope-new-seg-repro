"""Freeze and validate EXP18 formal H200 configuration with no execution authority."""

import argparse
from copy import deepcopy
import json
from pathlib import Path, PurePosixPath
import struct

from .amp_gate import ACTIVITY, ACTIVITY_SHA, STEP_INDEX, STEP_SHA
from .common import digest, require, sha256, write_json_exclusive
from .data import AUGMENTATION, CLASSES, MANIFEST_SHA256, NATIVE_IDENTITY_SHA256, TRAIN_LIST_SHA256
from .native_adapter import COCO_SHA256, INITIAL_NATIVE, INITIAL_PROJECTION
from .protocol import ARMS, protocol_sha, validate_protocol
from .storage_policy import load_storage_profile


FOLDER = Path("configs/exp18/formal_h200")
EVIDENCE = Path("results/exp18_gpu/3080ti_cold_restore_20261128")
CALIBRATION = Path("results/exp18_gpu/3080ti_lambda_amp_20261128")
FULL_REPLAY = Path("results/exp18_cpu/full_replay_20261128")
RUN_ROOT = PurePosixPath("/root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42")
CANDIDATE = 10.198122024536133
CANDIDATE_BITS = "41232b82"
CAL_RESULT_SHA = "cf9c971c87db824c1293d172e44d135d9008f3c3c5bc5f1817e720474b101c39"
CAL_VERIFICATION_SHA = "f1f51c072993bdb16d5c9c052722522e87b9b72203c8bb3489fe8295e36ba650"
VAL_FILES_SHA = "50e4561534750edc5f1d739c4c8c24591edb6e75a9d70f8d1a640e2bd139c467"
INHERITED_SOURCES = (
    "tools/exp14/a11_full_eval.py", "tools/exp14/a11_full_train.py", "tools/exp14/a11_smoke_train.py",
    "tools/exp15/jd.py", "tools/exp15/regions.py", "tools/exp17/formal/rng.py", "tools/exp17/formal/validation.py",
    "tools/exp17/engineering/augmentation.py", "tools/exp17/engineering/bn.py", "tools/exp17/engineering/data.py",
    "tools/exp17/engineering/model.py",
)


def read_json(path):
    return json.loads(path.read_bytes())


def json_receipt(repo, relative, expected=None):
    path = repo / relative
    require(path.resolve(strict=True) == path and path.is_file(), "Formal evidence path escaped: " + str(relative))
    sha = sha256(path)
    require(expected is None or sha == expected, "Formal evidence SHA changed: " + str(relative))
    return read_json(path), {"file": relative.as_posix(), "sha256": sha}


def lambda_binding(repo):
    result, result_ref = json_receipt(repo, CALIBRATION / "lambda_result.json", CAL_RESULT_SHA)
    audit, audit_ref = json_receipt(repo, CALIBRATION / "CALIBRATION_VERIFICATION.json", CAL_VERIFICATION_SHA)
    require(result["status"] == audit["status"] == "AMP_LAMBDA_CANDIDATE_PENDING_REVIEW"
            and audit["evidence"]["lambda_result.json"] == result_ref["sha256"]
            and result["profile_sha256"] == audit["profile_sha256"]
            and result["candidate"] == audit["candidate"] and audit["case_count"] == 24
            and audit["cpu_only_candidate_recheck"] is True and result["lambda_state"] is audit["lambda_state"] is None,
            "Sealed common calibration identity differs")
    value = result["candidate"]
    require(value["candidate_lambda"] == CANDIDATE and value["fp32_bits"] == CANDIDATE_BITS
            and struct.pack(">f", value["candidate_lambda"]).hex() == CANDIDATE_BITS
            and value["fp32_min"] <= CANDIDATE <= value["fp32_max"], "Approved common lambda differs from calibration")
    return {"value": CANDIDATE, "fp32_bits": CANDIDATE_BITS, "profile_sha256": audit["profile_sha256"],
            "result": result_ref, "verification": audit_ref}


def sources(repo):
    names = [(repo / "tools/exp18" / leaf).relative_to(repo).as_posix()
             for leaf in sorted(p.name for p in (repo / "tools/exp18").glob("*.py"))]
    names.extend(INHERITED_SOURCES)
    files = []
    import hashlib
    for name in sorted(names):
        path = repo / name
        require(path.resolve(strict=True) == path, "Source path was replaced: " + name)
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        files.append({"path": name, "bytes_lf": len(raw), "sha256_lf": hashlib.sha256(raw).hexdigest()})
    return {"manifest_sha256": digest(files), "files": files}


def candidate_files(repo, *, source_snapshot=None):
    repo = repo.resolve(strict=True)
    runtime_path = Path("configs/exp18/runtime_storage_v2_h200.json")
    base_path = Path("configs/exp18/protocol_h200.json")
    v2, base = load_storage_profile(repo / runtime_path, repo)
    require(validate_protocol(read_json(repo / base_path)) == base and tuple(base["arms"]) == ARMS,
            "H200 scientific source or arm order differs")
    require(sha256(repo / STEP_INDEX) == STEP_SHA and sha256(repo / ACTIVITY) == ACTIVITY_SHA,
            "Frozen TRAIN/matching ledger changed")
    summary, summary_ref = json_receipt(repo, FULL_REPLAY / "replay_summary.json")
    require(summary["completed_epochs"] == summary["horizon"] == 200 and summary["commits_count"] == 200
            and summary["status"] == "CPU_DATA_READY_GPU_PENDING", "Frozen CPU H200 summary differs")
    accepted, accepted_ref = json_receipt(repo, FULL_REPLAY / "full_audit/summary.json")
    require(accepted["completed_batches"] == 4200 and accepted["status"] == "PASS_FULL_200_EPOCH_4200_BATCH_METADATA"
            and accepted["bindings_sha256"] == summary["bindings_sha256"],
            "H200 replay acceptance differs")
    restore, restore_ref = json_receipt(repo, EVIDENCE / "COLD_VERIFICATION.json")
    require(restore["status"] == "V2_COLD_RESTORE_GPU_PASS_PENDING_REVIEW"
            and restore["checkpoint_kept_steps"] == [0, 2, 3] and restore["checkpoint_retired_steps"] == [1]
            and all(restore[k] == 0 for k in ("real_formal_claims", "formal_VAL", "TEST")),
            "CUDA cold restore evidence differs")
    live, live_ref = json_receipt(repo, EVIDENCE / "LIVE_STORAGE_AND_VAL.json")
    val = live["val_metadata_only"]
    require(val["val_files_sha256"] == VAL_FILES_SHA and val["images"] == 154 and val["expected_instances"] == 296
            and tuple(val["val_config"]["names"]) == CLASSES
            and val["val_config"]["train"] is None and val["val_config"]["val"] == "images/val",
            "Frozen VAL-only metadata differs")
    replay_runtime, replay_runtime_ref = json_receipt(repo, EVIDENCE / "FORMAL_RUNTIME_REPLAY.json")
    require(replay_runtime["status"] == "FORMAL_RUNTIME_TRAIN_METADATA_RESTORED"
            and replay_runtime["runtime_replay_summary_sha256"] == summary["full_private_receipt_sha256"]
            and replay_runtime["epoch_count"] == 200 and replay_runtime["COCO_sha256"] == COCO_SHA256
            and replay_runtime["TRAIN_release_manifest_sha256"] == MANIFEST_SHA256
            and replay_runtime["smoke_metadata_epochs"] == [0, 199] and replay_runtime["formal_root_existed"] is False,
            "Restored runtime TRAIN ledger or COCO binding differs")
    fs_plan, fs_ref = json_receipt(repo, EVIDENCE / "FORMAL_CAPACITY.json")
    require(fs_plan["formal_storage_gate"] == "HOLD"
            and fs_plan["quota_available_bytes"] == min(live["effective_available_bytes"], replay_runtime["project_live_free_bytes"])
            and fs_plan["checkpoint_max_real_bytes"] == restore["checkpoint_largest_bytes"]
            and fs_plan["val_planning"]["passes"] == 480 and fs_plan["formal_VAL_executions"] == fs_plan["TEST_accesses"] == 0,
            "Formal storage decision differs from observed inputs")
    framework, framework_ref = json_receipt(repo, EVIDENCE / "VAL_FRAMEWORK_SOURCE.json")
    calibration = lambda_binding(repo)
    source_set = sources(repo) if source_snapshot is None else source_snapshot
    val_schedule = deepcopy(base["future_validation"])
    require(val_schedule["interval_epochs"] == 5 and val_schedule["native_passes_per_arm"] == 160,
            "Frozen VAL cadence differs")
    val_schedule.update({
        "epochs": list(range(5, 201, 5)), "total_native_passes": 480,
        "val_metadata": val, "split": "val", "imgsz": 640, "batch": 32,
        "standard_conf": .001, "fixed_conf": .25, "nms_iou": .70, "max_det": 300, "mask_ratio": 4,
        "precision": "FP32", "save_json": False, "save_txt": False, "overlap_mask": True,
        "same_pass_writer": "tools.exp18.validation.PredictionWriter",
        "framework_source_sha256": {name: row["sha256"] for name, row in framework.items()},
        "framework_evidence": framework_ref,
    })
    shared = {
        "schema": "EXP18_FORMAL_H200_CONFIG_V1", "configuration_status": "FROZEN",
        "pretraining_status": "EXP18_FINAL_PRETRAINING_VALIDATION_HOLD",
        "formal_training_authorized": False, "formal_claim_authorized": False, "TEST_accesses": 0,
        "arm_order": list(ARMS), "arms_serial": True, "seed": 42, "candidate": calibration,
        "classification": list(CLASSES), "train": {**base["train"], "amp": True, "precision": "torch.float16"},
        "method": base["method"], "matching": base["matching"], "augmentation": AUGMENTATION,
        "schedule": "tools.exp18.schedule.point", "initialization": {
            "strategy": "fresh_COCO_per_arm", "checkpoint": "/root/autodl-tmp/borescope-new-seg-repro/weights/yolo11n-seg.pt",
            "sha256": COCO_SHA256, "native_seed42_sha256": INITIAL_NATIVE, "J1_projection_sha256": INITIAL_PROJECTION,
        },
        "data": {"TRAIN_list_sha256": TRAIN_LIST_SHA256, "release_manifest_sha256": MANIFEST_SHA256,
                 "native_identity_sha256": NATIVE_IDENTITY_SHA256, "sealed_A_steps_sha256": STEP_SHA,
                 "sealed_matching_activity_sha256": ACTIVITY_SHA,
                 "full_replay": summary_ref, "full_replay_acceptance": accepted_ref,
                 "runtime_replay_summary": replay_runtime["runtime_replay_summary"],
                 "runtime_replay_summary_sha256": replay_runtime["runtime_replay_summary_sha256"],
                 "runtime_replay_epochs_root": replay_runtime["runtime_replay_epochs_root"],
                 "runtime_replay_restore_evidence": replay_runtime_ref},
        "VAL": val_schedule,
        "storage": {**v2["storage"], "formal_storage_gate": "HOLD", "paths_base": str(RUN_ROOT),
                    "capacity_evidence": fs_ref, "live_quota_evidence": live_ref, "cold_restore_evidence": restore_ref},
        "base": {"V2_config": runtime_path.as_posix(), "V2_file_sha256": sha256(repo / runtime_path),
                 "scientific_config": base_path.as_posix(), "scientific_file_sha256": sha256(repo / base_path),
                 "scientific_protocol_sha256": protocol_sha(base)},
        "source_manifest_sha256": source_set["manifest_sha256"],
        "training_entry": {"status": "BLOCKED", "formal_storage": "HOLD", "formal_authorization": "NOT_GRANTED",
                           "native_V2_wiring": "NO_BOUND_END_TO_END_ENTRYPOINT"},
    }
    configs = {}
    for arm in ARMS:
        prefix = RUN_ROOT / arm
        use_a1 = arm != "j1"
        configs[arm] = {"schema": "EXP18_FORMAL_ARM_H200_CONFIG_V1", "arm": arm,
                        "formal_training_authorized": False, "shared_protocol_sha256": digest(shared),
                        "lambda_state": CANDIDATE if use_a1 else None, "use_A1": use_a1,
                        "N_pairing": {"j1": None, "a1_true": "true", "a1_shuffled": "shuffled"}[arm],
                        "output": str(prefix), "checkpoints": str(prefix / "checkpoints"),
                        "epoch_cache": str(prefix / "epoch_cache"), "VAL_artifacts": str(prefix / "artifacts"),
                        "journal": str(prefix / "journal.jsonl")}
    return shared, configs, source_set


def freeze(repo):
    shared, arms, source_set = candidate_files(repo)
    root = repo / FOLDER
    root.mkdir(exist_ok=False)
    receipts = {}
    for name, payload in (("protocol", shared), ("source", source_set), *arms.items()):
        path = root / (name + ".json")
        receipts[name] = write_json_exclusive(path, payload)["sha256"]
    write_json_exclusive(root / "SHA_BINDINGS.json", {"files": receipts, "arm_order": list(ARMS)})
    return verify(repo)


def verify(repo):
    repo = repo.resolve(strict=True)
    root = repo / FOLDER
    historical_lock = "8e0b1d68f14539e37bd5db008bf380c8aacadf1b1e8d93de6fd179004c855137"
    manifest_path = root / "SHA_BINDINGS.json"
    manifest = read_json(manifest_path)
    historical = sha256(manifest_path) == historical_lock
    snapshot = read_json(root / "source.json") if historical else None
    shared, arms, source_set = candidate_files(repo, source_snapshot=snapshot)
    expected = {"protocol": shared, "source": source_set, **arms}
    require(manifest["arm_order"] == list(ARMS) and set(manifest["files"]) == set(expected), "Frozen file list differs")
    for name, value in expected.items():
        path = root / (name + ".json")
        require(path.resolve(strict=True) == path and sha256(path) == manifest["files"][name] and read_json(path) == value,
                "Locked formal H200 configuration differs: " + name)
    return {"status": "FORMAL_CONFIG_SHA_VERIFIED", "pretraining_status": shared["pretraining_status"],
            "training_entry": shared["training_entry"], "arm_order": list(ARMS), "file_sha256": manifest["files"],
            "source_manifest_sha256": source_set["manifest_sha256"],
            "source_scope": "frozen_924ed79" if historical else "current_tree",
            "lambda_by_arm": {arm: arms[arm]["lambda_state"] for arm in ARMS},
            "formal_claims": 0, "formal_training_authorized": False, "VAL": 0, "TEST": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "verify", "train"))
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    if args.operation == "train":
        require(False, "EXP18 formal training is locked: no formal Claim or training authorization granted")
    result = freeze(repo) if args.operation == "freeze" else verify(repo)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
