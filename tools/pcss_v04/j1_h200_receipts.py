"""Verify the early J1 H200 receipts using archived metadata only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from tools.exp18.common import digest, require, sha256
from tools.exp18.storage_journal import StorageJournal
from tools.exp18.storage_policy import BATCHES, VAL_JOBS, policy
from tools.pcss_v04.pilot_packets import FROZEN_SUMMARY_SHA256, _reference


PASS_EPOCHS = tuple(range(5, 51, 5))
PARITY_FIELDS = ("step", "epoch", "batch_index", "images", "native_batch_sha256", "matching_sha256", "trace_sha256", "lr")
END_STEP = PASS_EPOCHS[-1] * BATCHES
EVALUATORS = (
    ("08a26f6b5a818ec1fdf08e37d03a41f3ec04f247fec774a646f51eb677fac0ff", "d9db5c7615b894000776d27e0f6690e7033ac3a7"),
    ("d56ef3d5dd1a8a769f7dbaf0597577f75223901cc58b7ec42e64acae7e356e8d", "41e09feb84f53938ef4a15503167272c7c44e05f"),
)


def read_json(path):
    return json.loads(path.read_bytes())


def audit_training(journal):
    updates = {}
    abandoned = {}
    for row in journal.rows:
        fields = row["fields"]
        step = fields.get("step")
        if row["event"] == "UPDATE_EXECUTED" and step <= END_STEP:
            if step in abandoned:
                require(fields["replay_sha256"] == abandoned[step]["fields"]["replay_sha256"], "J1 replay differs")
            updates[step] = row
        elif row["event"] == "SEGMENT_ABANDONED" and fields["anchor"] < END_STEP:
            for abandoned_step in range(fields["anchor"] + 1, min(step, END_STEP) + 1):
                abandoned[abandoned_step] = updates.pop(abandoned_step)
    require(set(updates) == set(range(1, END_STEP + 1)), "Accepted early J1 update domain is incomplete")

    parity_rows = []
    frozen_n = []
    for epoch in range(PASS_EPOCHS[-1]):
        for batch_index, frozen in enumerate(_reference(epoch)):
            native = frozen["native"]
            step = native["step"]
            evidence = updates[step]["fields"]["evidence"]
            require((evidence["epoch"], evidence["batch_position"]) == (epoch + 1, batch_index + 1)
                    and evidence["A_sha256"] == native["augmented_tensors_sha256"]
                    and evidence["images_sha256"] == native["ordered_sources_sha256"]
                    and evidence["matching_sha256"] == frozen["matching"]["sha256"]
                    and evidence["augmentation_sha256"] == digest(frozen["traces"]), "J1 input differs from frozen TRAIN ledger")
            parity_rows.append(dict(zip(PARITY_FIELDS, (
                step, epoch + 1, batch_index, native["images"], evidence["A_sha256"], evidence["matching_sha256"],
                digest([trace["trace_sha256"] for trace in frozen["traces"]]), evidence["lr"],
            ), strict=True)))
            frozen_n.append({"step": step, "n_replay_sha256": digest(frozen["N_replay"])})
    return {
        "accepted_updates": len(parity_rows), "abandoned_replay_count": len(abandoned),
        "abandoned_replay_steps": sorted(abandoned), "steps_with_checked_source_order": len(parity_rows),
        "first_lr": parity_rows[0]["lr"], "last_lr": parity_rows[-1]["lr"],
        "projection_fields": list(PARITY_FIELDS), "projection_sha256": digest(parity_rows),
        "batch_size_counts": dict(sorted(Counter(row["images"] for row in parity_rows).items())),
        "frozen_normal_replay_projection_sha256": digest(frozen_n),
        "frozen_replay_summary_sha256": FROZEN_SUMMARY_SHA256,
    }


def audit_validation(root, journal):
    scoped = {epoch * BATCHES for epoch in PASS_EPOCHS}
    events = {(row["event"], row["fields"]["step"], row["fields"].get("job")): row
              for row in journal.rows if row["event"] in {
                  "CHECKPOINT_COMMIT", "VALIDATION_BEGIN", "VALIDATION_COMMIT", "RETIRE_COMMIT",
              } and row["fields"]["step"] in scoped}
    results = []
    configurations = {}
    class_support = None
    for epoch in PASS_EPOCHS:
        step = epoch * BATCHES
        checkpoint = events["CHECKPOINT_COMMIT", step, None]
        checkpoint_fields = checkpoint["fields"]
        checkpoint_ref = checkpoint_fields["receipt"]
        checkpoint_path = root / "checkpoints" / checkpoint_fields["generation"] / checkpoint_ref["file"]
        retired = events["RETIRE_COMMIT", step, None]
        require(checkpoint_fields["kind"] == "rolling" and step in journal.retired
                and retired["fields"]["artifact_sha256"] == checkpoint_ref["sha256"] and not checkpoint_path.exists(),
                "Scoped rolling checkpoint retirement does not match the journal")
        for job in VAL_JOBS:
            role, mode = job.split("_")
            begin = events["VALIDATION_BEGIN", step, job]
            commit = events["VALIDATION_COMMIT", step, job]
            ref = commit["fields"]["artifact"]
            require(ref["file"] == f"validation_{epoch:03d}_{job}.json", "Unexpected wrapper path")
            path = root / "artifacts" / ref["file"]
            require(path.is_file() and not path.is_symlink() and path.stat().st_size == ref["bytes"]
                    and sha256(path) == ref["sha256"], "Historical wrapper byte identity differs")
            wrapper = read_json(path)
            require(set(wrapper) == {"binding", "evaluation"}, "Unexpected historical VAL wrapper schema")
            binding = wrapper["binding"]
            evaluator, code = EVALUATORS[epoch >= 15]
            require(binding == {"epoch": epoch, "step": step, "role": role, "mode": mode,
                                "checkpoint_sha256": checkpoint_ref["sha256"],
                                "evaluation_state_sha256": checkpoint_fields["role_state_sha256"][role],
                                "evaluator_sha256": evaluator}
                    and commit["fields"]["evaluator_sha256"] == evaluator
                    and checkpoint_ref["sha256"] == begin["fields"]["checkpoint_sha256"] == commit["fields"]["checkpoint_sha256"]
                    and checkpoint["sequence"] < begin["sequence"] < commit["sequence"] < retired["sequence"],
                    "Historical evaluator, role state, checkpoint, or chronological identity differs")
            evaluation = wrapper["evaluation"]
            require((evaluation["images"], evaluation["instances"]) == (154, 296), "Historical VAL population differs")
            support = [(row["id"], row["class"], row["support"]) for row in evaluation["per_class"]]
            if class_support is None:
                class_support = support
            require(support == class_support and sum(row[2] for row in support) == 296, "VAL class population differs by pass")
            config = evaluation["configuration"]
            require(config["precision"] == "FP32" and config["quantize"] is None and config["split"] == "val"
                    and config["conf"] == {"STANDARD": .001, "FIXED": .25}[mode], "Historical evaluation mode changed")
            require(config == configurations.setdefault(mode, config), "Historical configuration differs within one mode")
            results.append({"epoch": epoch, "job": job, "checkpoint_kind": checkpoint_fields["kind"],
                            "checkpoint_payload_present": False, "checkpoint_generation": checkpoint_fields["generation"],
                            "checkpoint": checkpoint_ref, "binding": binding, "artifact": ref,
                            "evaluator_checkout_commit": code,
                            "journal_events": {name: {"sequence": row["sequence"], "sha256": row["sha256"]}
                                               for name, row in (("checkpoint_commit", checkpoint), ("validation_begin", begin),
                                                                 ("validation_commit", commit), ("retire_commit", retired))},
                            "wrapper_has_aggregate_ap50": all(k in evaluation for k in ("box_map50", "mask_map50")),
                            "wrapper_has_per_class_ap50": all({"box_ap50", "mask_ap50"} <= row.keys()
                                                              for row in evaluation["per_class"])})
    require(len(results) == 40, "Early VAL does not contain the scoped 40-job matrix")
    return {"receipts": results, "passes": len(results), "configurations": configurations, "class_support": class_support}


def audit(root):
    root = root.resolve(strict=True)
    owner_path = root / "owner.json"
    owner = read_json(owner_path)
    require(owner["arm"] == "j1", "Expected source arm J1")
    journal = StorageJournal(root / "journal.jsonl", owner["bindings"], policy(200))
    require(journal.complete and journal.committed == 4200 and len(journal.val) == 160, "Incomplete original J1 source journal")
    return {"schema": "PCSS_V04_J1_H200_E5_E50_SOURCE_V1", "source_root": str(root), "source_owner_sha256": sha256(owner_path),
            "source_identity": journal.identity, "source_bindings": owner["bindings"], "journal": {
                "file_sha256": sha256(journal.path), "chain_prefix": journal.prefix,
                "complete_effective_updates": journal.committed, "complete_val_passes": len(journal.val),
            }, "validation": audit_validation(root, journal), "training": audit_training(journal),
            "audit_calls": {"models": 0, "checkpoint_tensor_loads": 0, "training": 0, "VAL": 0, "TEST": 0}}


def compare_copies(source_path, pilot_root, protocol_path):
    source = read_json(source_path)
    protocol = read_json(protocol_path)
    training = source["training"]
    init = protocol["initialization"]
    val_digest = protocol["VAL"]["val_metadata"]["val_files_sha256"]
    receipts = source["validation"]["receipts"]
    for row in receipts:
        expected = row["artifact"]
        path = source_path.parent / expected["file"]
        require(path.stat().st_size == expected["bytes"] and sha256(path) == expected["sha256"],
                "Copied wrapper differs from authoritative journal commitment")
    arms = {}
    for name in ("pilot_a", "pilot_an"):
        arm_root = pilot_root / name
        start = read_json(arm_root / "START.json")
        done = read_json(arm_root / "DONE.json")
        require(start["from_fresh_coco"] and start["coco_sha256"] == init["sha256"]
                and start["initial_native_sha256"] == init["native_seed42_sha256"]
                and start["initial_projection_sha256"] == init["J1_projection_sha256"],
                "Pilot Fresh COCO/native J1/region projection differs")
        steps = arm_root / "steps.jsonl"
        step_digest = sha256(steps)
        require(step_digest == done["steps_sha256"], "Pilot step artifact differs from its DONE recording")
        with steps.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        parity = [{key: row[key] for key in PARITY_FIELDS} for row in rows]
        frozen_n = [{"step": row["step"], "n_replay_sha256": row["n_replay_sha256"]} for row in rows]
        require(len(parity) == training["accepted_updates"] and digest(parity) == training["projection_sha256"]
                and digest(frozen_n) == training["frozen_normal_replay_projection_sha256"],
                "Pilot TRAIN order, batch tensors, augmentation, matching, LR or frozen N plan differs")
        evaluators = set()
        for row in receipts:
            path = arm_root / "val" / row["artifact"]["file"]
            wrapped = read_json(path)
            binding, evaluation = wrapped["binding"], wrapped["evaluation"]
            require(binding["epoch"] == row["epoch"] and binding["val_files_sha256"] == val_digest
                    and binding["role"] == row["binding"]["role"] and binding["mode"] == row["binding"]["mode"]
                    and evaluation["configuration"] == source["validation"]["configurations"][binding["mode"]]
                    and [(r["id"], r["class"], r["support"]) for r in evaluation["per_class"]]
                    == [tuple(r) for r in source["validation"]["class_support"]]
                    and (evaluation["images"], evaluation["instances"]) == (154, 296),
                    "Pilot VAL scope, class population or evaluator configuration differs")
            evaluators.add(binding["evaluator_sha256"])
        arms[name] = {"effective_updates": len(rows), "steps_sha256": step_digest, "projection_sha256": digest(parity),
                      "frozen_normal_replay_projection_sha256": digest(frozen_n), "val_configuration_matches": len(receipts),
                      "val_evaluator_sha256": sorted(evaluators)}
    return {"schema": "PCSS_V04_J1_PILOT_INPUT_AND_VAL_PROTOCOL_PARITY_V1", "status": "PASS",
            "verified_copied_j1_val_summary_files": len(receipts), "selected_training_projection_fields": list(PARITY_FIELDS),
            "j1_source_provenance_sha256": sha256(source_path), "formal_protocol_sha256": sha256(protocol_path),
            "val_files_sha256": val_digest, "fresh_initialization": {
                "coco_sha256": init["sha256"], "native_sha256": init["native_seed42_sha256"],
                "J1_projection_sha256": init["J1_projection_sha256"],
            }, "pilot_arms": arms, "audit_calls": {"models": 0, "checkpoint_tensor_loads": 0, "training": 0, "VAL": 0, "TEST": 0}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--root", type=Path)
    action.add_argument("--copied-provenance", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--formal-protocol", type=Path)
    options = parser.parse_args()
    if options.root is not None:
        report = audit(options.root)
    else:
        if options.pilot is None or options.formal_protocol is None:
            parser.error("--copied-provenance also requires --pilot and --formal-protocol")
        report = compare_copies(options.copied_provenance, options.pilot, options.formal_protocol)
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
