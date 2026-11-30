"""Recover the Pilot-AN E55 TRAIN boundary before its interrupted first VAL pass."""
from __future__ import annotations

from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256
from tools.exp18.schedule import epoch_seed, point
from . import continuation_restore as exact


ARM = "pilot_an"
BEFORE_EPOCH, EPOCH = 50, 55
BEFORE_STEP, STEP = 1050, 1155
CHECKPOINT = "checkpoints/E055.pt"
RECEIPT = "checkpoints/E055.receipt.json"
BOUND_FILES = (
    "CONFIG.json", "pilot_an/START.json", "pilot_an/steps.jsonl", "pilot_an/epochs.jsonl",
    f"pilot_an/{RECEIPT}", f"pilot_an/{CHECKPOINT}",
)


@contextmanager
def _exact_boundary(decoder_updates):
    # The original V1 checkpoint verifier and load round trip only differ in the
    # epoch and update clocks. Keep their overrides local to this single worker.
    with patch.multiple(exact, EPOCH=EPOCH, STEP=STEP, ACTIVE_STEPS=decoder_updates):
        yield


def _root(path):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path and path.is_dir(), "Unsafe continuation source root")
    return path


def _rows(path, expected):
    raw = exact._bound_bytes(path, expected)
    require(raw.endswith(b"\n"), "Torn continuation journal: " + str(path))
    return [json.loads(line) for line in raw.splitlines()]


def _pending_job(owned, bindings, checkpoint, val_identity, jobs):
    folder = owned / "val"
    job = "MASTER_STANDARD"
    files = {path.name for path in folder.glob("*055*.json")}
    name = f"begin_055_{job}.json"
    require(jobs[0] == job and files == {name}, "E55 no longer has exactly one uncommitted first VAL claim")
    claim = folder / name
    require(claim.resolve(strict=True) == claim, "E55 VAL claim escaped its arm")
    expected = {**bindings, **val_identity, "split": "VAL", "epoch": EPOCH, "step": STEP,
                "role": "MASTER", "mode": "STANDARD", "checkpoint_sha256": checkpoint["sha256"],
                "evaluation_state_sha256": checkpoint["role_state_sha256"]["MASTER"]}
    require(json.loads(claim.read_bytes()) == expected, "E55 pending VAL does not bind the exact MASTER checkpoint")
    return {"epoch": EPOCH, "job": job, "begin_file": claim.relative_to(owned).as_posix(),
            "begin_sha256": sha256(claim), "completed_jobs": 0}


def verify_sources(root, *, expected_hashes, original_root=None):
    """Read the independently sealed E55 files and check the unbroken TRAIN prefix."""
    import torch
    from tools.exp18.checkpoint import state_hash
    from . import continuation_report, continuation_run, pilot_report, pilot_run
    from .pilot_packets import FROZEN_SUMMARY_SHA256

    require(set(expected_hashes) == set(BOUND_FILES) and all(pilot_report.is_sha(value) for value in expected_hashes.values()),
            "An independent SHA is required for every E55 recovery source")
    root = _root(root)
    original_root = _root(continuation_run.ORIGINAL if original_root is None else original_root)
    owned = root / ARM
    config = exact._bound_json(root / "CONFIG.json", expected_hashes["CONFIG.json"])
    start = exact._bound_json(owned / "START.json", expected_hashes[f"{ARM}/START.json"])
    require(config["profile"] == continuation_run.PROFILE and start["arm"] == ARM, "Wrong continuation profile or arm at E55")
    continuation_report.validate_config(root, original_root, start)
    bindings = start["bindings"]
    require(bindings["approval_sha256"] == expected_hashes["CONFIG.json"], "E55 did not inherit the sealed continuation authorization")

    original = original_root / ARM
    accepted = exact._bound_json(original / "ACCEPTED.json", exact.ACCEPTANCE_SHA256[ARM])
    old_start = exact._bound_json(original / "START.json", accepted["start_sha256"])
    old_done = exact._bound_json(original / "DONE.json", accepted["done_sha256"])
    origin_config = exact._bound_json(original_root / "CONFIG.json", exact.CONFIG_SHA256)
    e50 = old_done["endpoint"]["checkpoint"]
    require(origin_config["profile"] == pilot_run.FROZEN_PROFILE and accepted["status"] == "PASS"
            and accepted["effective_updates"] == BEFORE_STEP and accepted["decoder_updates"] == exact.ACTIVE_STEPS
            and start["original_e50_checkpoint"] == e50 and start["original_acceptance_sha256"] == exact.ACCEPTANCE_SHA256[ARM],
            "E55 chain does not descend from the accepted same-arm E50 Pilot")
    restore_path = pilot_run.verify_file(owned, start["restore_receipt"])
    initial_restore = pilot_run.json_read(restore_path)
    require(restore_path == owned / "RESTORE.json" and initial_restore["status"] == "EXACT_E50_RESTORE_PASS"
            and initial_restore["arm"] == ARM and initial_restore["origin_acceptance_sha256"] == exact.ACCEPTANCE_SHA256[ARM]
            and initial_restore["checkpoint"] == e50 and initial_restore["state_hashes"] == initial_restore["restored_state_hashes"]
            and initial_restore["decoder_updates"] == accepted["decoder_updates"]
            and initial_restore["journal"]["steps_sha256"] == accepted["steps_sha256"], "Exact E50 restore evidence changed")
    before = _rows(original / "steps.jsonl", accepted["steps_sha256"])
    recent = _rows(owned / "steps.jsonl", expected_hashes[f"{ARM}/steps.jsonl"])
    require(len(before) == BEFORE_STEP and [row["step"] for row in recent] == list(range(BEFORE_STEP + 1, STEP + 1)),
            "Durable Pilot-AN updates are not exactly 1051–1155")
    with patch.object(pilot_report, "UPDATES", STEP):
        selected_total = pilot_report.validate_steps(before + recent, ARM)
    continuation_report.validate_first_step(initial_restore, recent[0])
    selected_recent = [a - b for a, b in zip(selected_total, pilot_run.FROZEN_CLASS_COUNTS, strict=True)]
    decoder_updates = accepted["decoder_updates"] + sum(row["active_rois"] > 0 for row in recent)
    require(recent[-1]["decoder_updates"] == decoder_updates, "E55 effective Decoder clock differs from the durable TRAIN rows")

    prior = exact._bound_json(root / "pilot_a/ACCEPTED.json", start["prior_acceptance_sha256"])
    require(prior["schema"] == "PCSS_V04_H200_CONTINUATION_ACCEPTANCE_V1" and prior["status"] == "PASS"
            and prior["arm"] == "pilot_a" and prior["last_step"] == 4200 and prior["TEST"] == prior["amp_skips"] == 0
            and pilot_report.timestamp(prior["accepted_at"]) <= pilot_report.timestamp(start["started_at"]),
            "Pilot-A acceptance must precede the Pilot-AN continuation")
    expected_rows = _rows(root / "pilot_a/steps.jsonl", prior["steps_sha256"])
    paired_keys = ("step", *pilot_run.IDENTITY_KEYS, "class_exposures", "selected_class_exposures", "lr")
    require(len(expected_rows) == 3150 and all(all(row[key] == accepted_row[key] for key in paired_keys)
            for row, accepted_row in zip(recent, expected_rows[:len(recent)], strict=True)),
            "The committed AN E51–E55 TRAIN inputs differ from accepted Pilot-A")

    epochs = _rows(owned / "epochs.jsonl", expected_hashes[f"{ARM}/epochs.jsonl"])
    require([(row["epoch"], row["step"]) for row in epochs] == [(ep, ep * 21) for ep in range(BEFORE_EPOCH + 1, EPOCH)]
            and all("val" not in row and pilot_report.nonnegative(row["seconds"]) for row in epochs),
            "Expected committed E51–E54 entries and no E55 epoch commit pending VAL")
    for row in epochs:
        continuation_report.validate_checkpoint(row["checkpoint"], owned, row["epoch"], verify_binary=True)

    checkpoint = exact._bound_json(owned / RECEIPT, expected_hashes[f"{ARM}/{RECEIPT}"])
    require(checkpoint["file"] == CHECKPOINT and checkpoint["epoch"] == EPOCH and checkpoint["step"] == STEP
            and checkpoint["sha256"] == expected_hashes[f"{ARM}/{CHECKPOINT}"], "E55 checkpoint receipt differs from the sealed boundary")
    path = owned / CHECKPOINT
    raw = exact._bound_bytes(path, checkpoint["sha256"], size=checkpoint["bytes"])
    record = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    with _exact_boundary(decoder_updates):
        hashes = exact._verify_payload(record, bindings, {"decoder_updates": decoder_updates}, checkpoint)
    pending = _pending_job(owned, bindings, checkpoint, accepted["val_identity"], pilot_run.VAL_JOBS)
    source = {"arm": ARM, "status": "E55_TRAIN_BOUNDARY_VERIFIED", "continuation_root": str(root), "checkpoint_path": str(path),
              "bindings": bindings, "expected_hashes": dict(expected_hashes), "checkpoint": checkpoint,
              "checkpoint_payload_sha256": state_hash(record), "state_hashes": hashes,
              "initialization": {key: old_start[key] for key in pilot_report.INITIAL_IDENTITIES},
              "prior_acceptance_sha256": start["prior_acceptance_sha256"], "original_e50_checkpoint": e50,
              "decoder_updates": decoder_updates, "selected_exposures_since_e50": selected_recent,
              "journal": {"steps_sha256": expected_hashes[f"{ARM}/steps.jsonl"], "epochs_sha256": expected_hashes[f"{ARM}/epochs.jsonl"],
                          "completed_training_steps": STEP, "first_preserved_step": BEFORE_STEP + 1,
                          "committed_epochs": EPOCH - 1, "last_step_sha256": digest(recent[-1]),
                          "last_epoch_sha256": digest(epochs[-1]),
                          "last_step_replay": {key: recent[-1][key] for key in pilot_run.IDENTITY_KEYS}},
              "pending_val": pending, "next_cursor": {"epoch": EPOCH + 1, "epoch_index": EPOCH, "batch_index": 0,
                          "step": STEP + 1, "frozen_replay_summary_sha256": FROZEN_SUMMARY_SHA256,
                          "epoch_seed": epoch_seed(42, EPOCH, 200), "schedule": point(STEP + 1, 200)}}
    return record, source


def restore(adapter, record, source):
    """Restore every E55 state domain without an optimizer or scheduler update."""
    require(source["status"] == "E55_TRAIN_BOUNDARY_VERIFIED" and source["arm"] == ARM
            and record["epoch"] == EPOCH and record["step"] == STEP, "Expected the verified Pilot-AN E55 boundary only")
    with _exact_boundary(source["decoder_updates"]):
        restored = exact.restore_adapter(adapter, record, source_evidence=source)
    return {**restored, "status": "EXACT_E55_RESTORE_PASS", "discarded_train_updates": 0, "replayed_train_updates": 0}
