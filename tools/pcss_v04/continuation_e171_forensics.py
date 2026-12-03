"""Cross-check archived PCSS/J1 TRAIN evidence for the AN E171 failure."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import tarfile

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.schedule import point


BASE = "1f77315ced5bba78a3ec63db1e1e428af48f7881"
PILOT_CODE = "8b90519ff7f0fc7281bc71ffb21eab8c614fd97d"
RECOVERY_CODE = "98aee1140773e097ce2a1dd4181f08c4c89fa671"
RUN = "/root/autodl-tmp/pcss_v04_continue_h200_seed42_20261130/"
J1_ROOT = "/root/autodl-tmp/pcss_v04_h200_j1_archive_20261130_1/j1/"
CONTROL = "/root/autodl-tmp/pcssc_h200_control_20261130/"
ARCHIVES = {
    "pilot_an_hold_e171_evidence.tar.gz": "b4c44c839450ce0c329887edb726c2237727be24822ee104bb00cc10c9ac996c",
    "pilot_a_e200_evidence.tar.gz": "3e2aa7857e106fba4cf4b0e87843421e55d7a04d15991f88d958019c68f042bb",
}
MANIFEST_SHA = "422b8d30ae4e59d701e5f5f8069391e551f91d08ef0d0e2a54fd7e7aae209303"
STAGE = "pilot_an/epoch_cache/000120_b81775f50de14939abe5b7356e888e49/"
AN = "pilot_an/"
A = "pilot_a/"
RESTORE, LAST, FAILED = 3570, 3571, 3572
PAIR_FIELDS = ("step", "epoch", "batch_index", "images", "lr", "native_batch_sha256",
               "matching_sha256", "trace_sha256", "n_replay_sha256")


def byte_sha(data):
    return hashlib.sha256(data).hexdigest()


def check_file(path, expected):
    actual = sha256(path)
    require(actual == expected, f"Unexpected source file SHA256: {path.name}")
    return actual


def member(archive, name, expected=None):
    record = archive.getmember(name)
    require(record.isfile(), f"Expected a regular archived source: {name}")
    with archive.extractfile(record) as stream:
        raw = stream.read()
    require(expected is None or byte_sha(raw) == expected, f"Unexpected archive member SHA256: {name}")
    return raw


def read_steps(raw, first, last):
    rows = {row["step"]: row for row in map(json.loads, raw.splitlines())}
    require(list(rows) == list(range(first, last + 1)) and len(raw.splitlines()) == len(rows),
            "TRAIN log positions have gaps, duplicates or a different order")
    return rows


def source_revisions(repo):
    sources = {"pilot_run.py": PILOT_CODE, "train_model.py": PILOT_CODE, "integration_cuda.py": PILOT_CODE,
               "core.py": PILOT_CODE, "continuation_e55_recover.py": RECOVERY_CODE}
    result = {}
    for name, revision in sources.items():
        path = "tools/pcss_v04/" + name
        deployed = subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"])
        baseline = subprocess.check_output(["git", "-C", str(repo), "show", f"{BASE}:{path}"])
        require(deployed == baseline, f"Reviewed source differs from the deployed revision: {name}")
        result[path] = {"commit": revision, "sha256": byte_sha(deployed)}
    return result


def audit(archives, j1, repo):
    for name, expected in ARCHIVES.items():
        check_file(archives / name, expected)
    check_file(archives / "terminal_sources.sha256", MANIFEST_SHA)
    hashes = {path: hex_hash for hex_hash, path in
              (line.split("  ", 1) for line in (archives / "terminal_sources.sha256").read_text().splitlines())}
    require(len(hashes) == 89, "Terminal file list is incomplete")
    local_log = archives / "worker_pilot_an_recovery.log"
    check_file(local_log, hashes[CONTROL + local_log.name])

    with tarfile.open(archives / "pilot_an_hold_e171_evidence.tar.gz", "r:gz") as an_archive, \
            tarfile.open(archives / "pilot_a_e200_evidence.tar.gz", "r:gz") as a_archive:
        hold_raw = member(an_archive, AN + "HOLD_E171_RECEIPT.json", hashes[RUN + AN + "HOLD_E171_RECEIPT.json"])
        hold = json.loads(hold_raw)
        an_raw = member(an_archive, AN + "steps.jsonl", hashes[RUN + AN + "steps.jsonl"])
        a_raw = member(a_archive, A + "steps.jsonl", hashes[RUN + A + "steps.jsonl"])
        epoch_raw = member(an_archive, AN + "epochs.jsonl", hashes[RUN + AN + "epochs.jsonl"])
        stop_raw = member(an_archive, "RECOVERY_HOLD.json", hold["recovery_hold_sha256"])
        checkpoint_raw = member(an_archive, AN + "checkpoints/E170.receipt.json")
        packet_raw = member(an_archive, STAGE + "manifest.json")
        identity_raw = member(an_archive, STAGE + "train_identity.json")
        config = json.loads(member(a_archive, "CONFIG.json", hashes[RUN + "CONFIG.json"]))
        an_binary_members = [item.name for item in an_archive.getmembers()
                             if item.isfile() and Path(item.name).suffix in {".pt", ".pth", ".packet", ".safetensors"}]

    epochs = list(map(json.loads, epoch_raw.splitlines()))
    checkpoint, fault = json.loads(checkpoint_raw), json.loads(stop_raw)
    require(hold["status"] == "HOLD_NONFINITE_YOLO" and hold["last_executed_update"] == LAST
            and hold["failed_update"] == FAILED and not hold["failed_update_entered_backward_or_optimizer"]
            and fault["traceback"].rstrip().endswith("ValueError: Nonfinite J1 yolo")
            and "finite_loss(forward)" in fault["traceback"], "Unexpected failed-update evidence")
    require(byte_sha(an_raw) == hold["steps_sha256"] and byte_sha(epoch_raw) == hold["epochs_sha256"]
            and sha256(local_log) == hold["worker_recovery_log_sha256"], "AN terminal receipts disagree")
    require([row["epoch"] for row in epochs] == list(range(51, 171))
            and checkpoint == epochs[-1]["checkpoint"] == hold["last_checkpoint"]
            and checkpoint["step"] == RESTORE and checkpoint["sha256"] == hashes[RUN + AN + checkpoint["file"]],
            "E170 recovery boundary changed")
    require(config["profile"]["amp_dtype"] == "float16" and config["profile"]["lambda"] == 24.0,
            "Frozen original AMP/PCSS configuration differs")
    listed = [name.removeprefix(RUN + AN + "checkpoints/") for name in hashes
              if name.startswith(RUN + AN + "checkpoints/") and name.endswith(".pt")]
    require(listed == [f"E{epoch:03}.pt" for epoch in range(55, 171, 5)] and not an_binary_members,
            "Unexpected stopped-arm binary inventory")

    an_steps = read_steps(an_raw, 1051, LAST)
    a_steps = read_steps(a_raw, 1051, 4200)
    require(digest(an_steps[LAST]) == hold["last_executed_step_sha256"]
            and digest(an_steps[RESTORE]) == hold["last_fully_checkpointed_step_sha256"]
            and an_steps[LAST]["ema_updates"] == 3571 and an_steps[LAST]["decoder_updates"] == 3320,
            "Update3571 journal identity differs")

    provenance_path = j1 / "provenance.json"
    check_file(provenance_path, hashes[J1_ROOT + "provenance.json"])
    provenance = json.loads(provenance_path.read_bytes())
    journal_path, project_path = j1 / "journal.jsonl", j1 / "training_steps.jsonl"
    check_file(journal_path, provenance["journal"]["file_sha256"])
    check_file(project_path, provenance["training"]["training_steps_sha256"])
    j1_steps = read_steps(project_path.read_bytes(), 1, 4200)
    j1_event = j1_steps[FAILED]["journal_event"]
    with journal_path.open(encoding="utf-8") as journal:
        recorded = next(json.loads(line) for seq, line in enumerate(journal) if seq == j1_event["sequence"])
    require(recorded["event"] == "UPDATE_EXECUTED" and recorded["fields"]["step"] == FAILED
            and recorded["sha256"] == j1_event["sha256"]
            and recorded["fields"]["evidence"]["yolo_loss"] == j1_steps[FAILED]["yolo_loss"],
            "J1 unsuccessful source Journal binding")

    manifest, identity = json.loads(packet_raw), json.loads(identity_raw)
    require(manifest["epoch"] == 170 and identity["epoch"] == 171
            and identity["reference_summary_sha256"] == provenance["training"]["frozen_replay_summary_sha256"]
            and len(manifest["packets"]) == len(identity["batches"]) == 21,
            "Frozen E171 packet/augmentation source differs")
    subjects = {}
    for step in (LAST, FAILED):
        scheduled = point(step, 200)
        offset = scheduled["batch_index"]
        stage, physical = identity["batches"][offset], manifest["packets"][offset]
        held = an_steps[LAST] if step == LAST else hold["failed_batch"]
        histories = (held, a_steps[step], j1_steps[step])
        require(all(held[key] == row[key] for row in histories for key in PAIR_FIELDS)
                and all(held[key] == scheduled[key] for key in ("step", "epoch", "batch_index", "images", "lr"))
                and physical["file"] == f"batch_{offset:03}.packet"
                and physical["content_sha256"] == stage["content_sha256"]
                and stage["native"]["step"] == step
                and stage["native"]["augmented_tensors_sha256"] == held["native_batch_sha256"]
                and stage["native"]["ordered_sources_sha256"] == j1_steps[step]["ordered_sources_sha256"]
                and stage["matching_sha256"] == held["matching_sha256"]
                and stage["normal_replay_sha256"] == held["n_replay_sha256"],
                f"Cross-arm batch identity mismatch at step {step}")
        require(all(math.isfinite(x["yolo_loss"]) for x in (a_steps[step], j1_steps[step])),
                f"Expected finite historical comparators at step {step}")
        subjects[str(step)] = {"schedule": scheduled, "packet_receipt": physical, "packet_input_evidence": stage,
                               "pilot_a": a_steps[step], "j1_h200": j1_steps[step],
                               "pilot_an_committed": an_steps.get(step)}

    recent = [an_steps[step] for step in range(3550, LAST + 1)]
    latest_grad = an_steps[LAST]["preclip"]["joint"]
    ranked = sum(row["preclip"]["joint"] > latest_grad for row in an_steps.values())
    return {
        "schema": "PCSS_V04_AN_E171_READ_ONLY_FORENSICS_V1",
        "status": "AGGREGATE_NONFINITE_CONFIRMED_ORIGIN_UNRESOLVED",
        "archives": ARCHIVES,
        "source_manifest_sha256": MANIFEST_SHA,
        "sources": {
            "hold_receipt_sha256": byte_sha(hold_raw), "terminal_traceback_sha256": byte_sha(stop_raw),
            "checkpoint_receipt_sha256": byte_sha(checkpoint_raw), "worker_log_sha256": sha256(local_log),
            "an_steps_sha256": byte_sha(an_raw), "an_epochs_sha256": byte_sha(epoch_raw),
            "a_steps_sha256": byte_sha(a_raw), "j1_provenance_sha256": sha256(provenance_path),
            "j1_journal_sha256": sha256(journal_path), "j1_projected_steps_sha256": sha256(project_path),
            "e171_packet_manifest_sha256": byte_sha(packet_raw), "e171_train_identity_sha256": byte_sha(identity_raw),
            "frozen_h200_summary_sha256": identity["reference_summary_sha256"],
            "frozen_e171_reference_sha256": identity["reference_sha256"],
        },
        "source_revisions": source_revisions(repo),
        "last_checkpoint": checkpoint,
        "last_checkpoint_grad_scaler": hold["last_checkpoint_grad_scaler"],
        "last_checkpoint_counters": {"ema": hold["last_checkpoint_ema_updates"],
                                     "decoder": hold["last_checkpoint_decoder_updates"]},
        "listed_an_checkpoint_files": listed,
        "local_an_archive_tensor_members": an_binary_members,
        "subject_updates": subjects,
        "an_step_3571_row_digest": digest(an_steps[LAST]),
        "an_recent_successes": {
            "inclusive_steps": [3550, LAST],
            "yolo_loss": _summary([row["yolo_loss"] for row in recent]),
            "preclip_joint_gradient": _summary([row["preclip"]["joint"] for row in recent]),
            "logged_continuation_steps": len(an_steps),
            "joint_gradient_strictly_higher_than_3571": ranked,
        },
        "failure_detection": {
            "step": FAILED, "first_recorded_nonfinite_tensor": "A native YOLO sum",
            "first_producing_layer": None, "nan_or_inf": None,
            "raw_traceback": fault["traceback"], "time": fault["at"],
        },
        "new_activity": {"tensor_loads": 0, "forward": 0, "backward": 0, "optimizer_updates": 0,
                         "ema_updates": 0, "VAL": 0, "TEST": 0, "fp32_scan": 0},
    }


def _summary(values):
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--j1", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    result = audit(opts.archives, opts.j1, repo)
    write_json_exclusive(opts.output, result)
    print(sha256(opts.output), opts.output)


if __name__ == "__main__":
    main()
