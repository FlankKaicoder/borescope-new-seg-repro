"""Archive the accepted J1-H200 comparator without model, VAL, or TEST calls."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.data import CLASSES
from tools.exp18.formal_preflight import VAL_FILES_SHA
from tools.exp18.native_adapter import _replay_reference
from tools.exp18.protocol import make_protocol
from tools.exp18.schedule import point
from tools.exp18.storage_journal import StorageJournal, fsync_directory
from tools.exp18.storage_policy import BATCHES, VAL_JOBS, policy
from tools.exp18.storage_v2 import verify_receipt
from . import j1_console_ap50 as console
from .j1_h200_receipts import EVALUATORS, PARITY_FIELDS
from .pilot_packets import FROZEN_ROOT, FROZEN_SUMMARY_SHA256


J1_ROOT = Path("/root/autodl-tmp/exp18_gpu_engineering_v2/formal_h200_seed42/j1")
OWNER_SHA = "0b537caff5cdef70343fdf5e373d293a9e1da3e98ff12f7d0000fa6d27ffc735"
JOURNAL_SHA = "2e803e74aeeb6f114a30414ef415ad230f8171f13207f2b7ba33613666ff4fe6"
CHAIN = {"rows": 8982, "bytes": 16406032, "sha256": "2ba1eb8c4331a4a94dcdcd50519e5adc77bc2183a7fc063f3098903775aa6090"}
EPOCHS = tuple(range(5, 201, 5))
LAST_STEP = 200 * BATCHES
EPOCH0_TO_E50_PARITY = "d7909dad97bca1addd4c660eb4fc76d78c0efe4c9fe9c7be55cd8c5af8394080"
EPOCH0_TO_E50_FROZEN_N = "6626be22a55becae7917644d6c5aa2f6a737611fe2569660f2e889f9f86fb1f1"
TRAIN_MEASURES = ("loss", "yolo_loss", "supcon_loss", "amp_skips", "gradient_norm",
                  "clip_coefficient", "joint_gradient_domains_preclip")


def _read_file(path):
    require(path.resolve(strict=True) == path and path.is_file(), "J1 artifact escaped the sealed source: " + str(path))
    return path.read_bytes()


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _ref(path, raw):
    return {"file": path.as_posix(), "bytes": len(raw), "sha256": _hash(raw)}


def _event(row):
    return {"sequence": row["sequence"], "sha256": row["sha256"]}


def _train_projection(journal, frozen_root):
    updates, abandoned = {}, {}
    for row in journal.rows:
        fields = row["fields"]
        if row["event"] == "UPDATE_EXECUTED":
            step = fields["step"]
            require(step not in updates and (step not in abandoned
                    or fields["replay_sha256"] == abandoned[step]["fields"]["replay_sha256"]),
                    "J1 accepted update duplicates or differs from its abandoned replay")
            updates[step] = row
        elif row["event"] == "SEGMENT_ABANDONED":
            for step in range(fields["anchor"] + 1, fields["step"] + 1):
                abandoned[step] = updates.pop(step)
    require(list(sorted(updates)) == list(range(1, LAST_STEP + 1)) and sorted(abandoned) == list(range(211, 241)),
            "J1 logical updates or original 30 logical replay anchors differ")

    require(frozen_root.is_dir() and frozen_root.resolve(strict=True) == frozen_root, "Frozen replay root escaped")
    protocol = make_protocol(200)
    config = {"replay_summary": frozen_root / "summary.json", "replay_summary_sha256": FROZEN_SUMMARY_SHA256,
              "replay_epochs_root": frozen_root / "epochs"}
    parity, n_projection, full_rows = [], [], []
    for epoch in range(200):
        for batch_index, frozen in enumerate(_replay_reference(config, protocol, epoch)):
            native = frozen["native"]
            step = native["step"]
            accepted = updates[step]
            evidence = accepted["fields"]["evidence"]
            scheduled = point(step, 200)
            require((evidence["epoch"], evidence["batch_position"], native["images"])
                    == (epoch + 1, batch_index + 1, scheduled["images"])
                    and evidence["A_sha256"] == native["augmented_tensors_sha256"]
                    and evidence["images_sha256"] == native["ordered_sources_sha256"]
                    and evidence["matching_sha256"] == frozen["matching"]["sha256"]
                    and evidence["augmentation_sha256"] == digest(frozen["traces"])
                    and evidence["N_sha256"] == digest([]), "J1 accepted input differs from the frozen H200 TRAIN ledger")
            require(evidence["arm_id"] == "j1" and evidence["amp_skips"] == evidence["head_active_updates"] == 0
                    and evidence["head_active"] is False
                    and all(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
                            for actual, expected in zip(evidence["lr"], scheduled["lr"], strict=True)),
                    "J1 H200 LR, AMP or non-auxiliary arm identity differs")
            values = {key: evidence[key] for key in TRAIN_MEASURES}
            require(all(math.isfinite(values[k]) and values[k] >= 0 for k in TRAIN_MEASURES[:-1]),
                    "Nonfinite J1 accepted TRAIN measurement")
            row = dict(zip(PARITY_FIELDS, (step, epoch + 1, batch_index, native["images"], evidence["A_sha256"],
                                          evidence["matching_sha256"], digest([t["trace_sha256"] for t in frozen["traces"]]),
                                          evidence["lr"]), strict=True))
            frozen_n = digest(frozen["N_replay"])
            parity.append(row)
            n_projection.append({"step": step, "n_replay_sha256": frozen_n})
            full_rows.append({**row, **values, "n_replay_sha256": frozen_n, "ordered_sources_sha256": evidence["images_sha256"],
                              "actual_j1_n_replay_sha256": evidence["N_sha256"], "journal_event": _event(accepted),
                              "journal_replay_sha256": accepted["fields"]["replay_sha256"]})
    require(digest(parity[:1050]) == EPOCH0_TO_E50_PARITY and digest(n_projection[:1050]) == EPOCH0_TO_E50_FROZEN_N,
            "J1 E1–E50 projection no longer equals the accepted early comparison")
    raw = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                  for row in full_rows).encode("utf-8")
    return raw, {
        "accepted_updates": len(parity), "physical_updates": len(parity) + len(abandoned),
        "abandoned_replay_count": len(abandoned), "abandoned_replay_steps": sorted(abandoned),
        "steps_with_checked_source_order": len(parity), "first_lr": parity[0]["lr"], "last_lr": parity[-1]["lr"],
        "projection_fields": list(PARITY_FIELDS), "projection_sha256": digest(parity),
        "batch_size_counts": dict(sorted(Counter(row["images"] for row in parity).items())),
        "frozen_normal_replay_projection_sha256": digest(n_projection),
        "frozen_replay_summary_sha256": FROZEN_SUMMARY_SHA256,
        "n_replay_note": "n_replay_sha256 is the frozen paired-arm comparison projection; J1 uses no N inputs",
        "training_steps_sha256": _hash(raw), "training_steps": _ref(Path("training_steps.jsonl"), raw),
        "measurement_fields": list(TRAIN_MEASURES),
    }


def _checkpoint(root, journal, commit, retire):
    record = commit["fields"]
    step, gen, receipt = record["step"], record["generation"], record["receipt"]
    require(re.fullmatch(r"[0-9a-f]{32}", gen) and receipt["file"] == f"update_{step:06d}_r0.pt"
            and receipt["artifact_kind"] == "native_full" and receipt["global_update"] == step,
            "Unexpected J1 checkpoint generation or receipt")
    directory = root / "checkpoints" / gen
    path = directory / receipt["file"]
    sidecar = path.with_suffix(".commit.json")
    owner = directory / "owner.json"
    sidecar_raw, owner_raw = _read_file(sidecar), _read_file(owner)
    require(json.loads(sidecar_raw) == receipt and json.loads(owner_raw) == {
        key: receipt[key] for key in ("schema", "owner_id", "bindings_sha256")}, "J1 checkpoint sidecar or owner changed")
    live = record["kind"] == "permanent"
    require(live == (step in (0, 2100, LAST_STEP)), "J1 checkpoint kind differs from the historical retention policy")
    if live:
        require(retire is None and step not in journal.retired, "J1 permanent checkpoint was unexpectedly retired")
        verify_receipt(directory, receipt)  # byte SHA verification only; no tensor deserialization.
    else:
        require(step in journal.retired and retire is not None and not path.exists() and not path.is_symlink()
                and retire["fields"]["artifact_sha256"] == receipt["sha256"], "J1 rolling checkpoint retirement differs")
    return {"epoch": step // BATCHES, "kind": record["kind"], "generation": gen, "payload_present": live,
            "checkpoint": receipt, "role_state_sha256": record["role_state_sha256"], "checkpoint_commit": _event(commit),
            "checkpoint_sidecar": _ref(sidecar.relative_to(root), sidecar_raw),
            "checkpoint_owner": _ref(owner.relative_to(root), owner_raw), "retire_commit": _event(retire) if retire else None}


def _val_archive(root, journal):
    events = {(row["event"], row["fields"]["step"], row["fields"].get("job")): row for row in journal.rows
              if row["event"] in ("CHECKPOINT_COMMIT", "VALIDATION_BEGIN", "VALIDATION_COMMIT", "RETIRE_COMMIT")}
    checkpoints = {step: _checkpoint(root, journal, events["CHECKPOINT_COMMIT", step, None],
                                     events.get(("RETIRE_COMMIT", step, None))) for step in range(0, LAST_STEP + 1, 5 * BATCHES)}
    require(set(checkpoints) == set(journal.checkpoints), "J1 checkpoint domain differs")
    receipts, configurations, data, summaries = [], {}, {}, {}
    class_support = None
    for epoch in EPOCHS:
        step = epoch * BATCHES
        checkpoint = checkpoints[step]
        evaluator, code = EVALUATORS[epoch >= 15]
        for job in VAL_JOBS:
            role, mode = job.split("_")
            begin, commit = (events[event, step, job] for event in ("VALIDATION_BEGIN", "VALIDATION_COMMIT"))
            artifact = commit["fields"]["artifact"]
            name = f"validation_{epoch:03d}_{job}.json"
            raw = _read_file(root / "artifacts" / name)
            require(_ref(Path(name), raw) == artifact, "J1 VAL wrapper bytes differ: " + name)
            record = json.loads(raw)
            require(set(record) == {"binding", "evaluation"}, "Unexpected J1 VAL wrapper schema")
            binding, evaluation = record["binding"], record["evaluation"]
            expected_binding = {"epoch": epoch, "step": step, "role": role, "mode": mode,
                                "checkpoint_sha256": checkpoint["checkpoint"]["sha256"],
                                "evaluation_state_sha256": checkpoint["role_state_sha256"][role], "evaluator_sha256": evaluator}
            require(binding == expected_binding and evaluator == commit["fields"]["evaluator_sha256"]
                    and (checkpoint["checkpoint"]["sha256"] == begin["fields"]["checkpoint_sha256"]
                         == commit["fields"]["checkpoint_sha256"])
                    and checkpoint["checkpoint_commit"]["sequence"] < begin["sequence"] < commit["sequence"]
                    and (checkpoint["payload_present"] or commit["sequence"] < checkpoint["retire_commit"]["sequence"]),
                    "J1 VAL checkpoint/role/evaluator/source order differs: " + name)
            support = [(r["id"], r["class"], r["support"]) for r in evaluation["per_class"]]
            if class_support is None:
                class_support = support
            require(evaluation["schema"] == "EXP18_VAL_METRICS_V1" and (evaluation["images"], evaluation["instances"]) == (154, 296)
                    and support == class_support and sum(row[2] for row in support) == 296
                    and tuple(row[1] for row in support) == CLASSES, "J1 VAL class population changed")
            config = evaluation["configuration"]
            require(config["precision"] == "FP32" and config["quantize"] is None and config["split"] == "val"
                    and config["imgsz"] == 640 and config["conf"] == {"STANDARD": .001, "FIXED": .25}[mode]
                    and config["fixed_conf"] == .25 and config["matching_iou"] == .5 and config["iou"] == .70
                    and config == configurations.setdefault(mode, config), "J1 native VAL configuration changed")
            receipts.append({"epoch": epoch, "job": job, "checkpoint_kind": checkpoint["kind"],
                             "checkpoint_payload_present": checkpoint["payload_present"], "checkpoint_generation": checkpoint["generation"],
                             "checkpoint": checkpoint["checkpoint"], "binding": binding, "artifact": artifact,
                             "evaluator_checkout_commit": code,
                             "journal_events": {"checkpoint_commit": checkpoint["checkpoint_commit"], "validation_begin": _event(begin),
                                                "validation_commit": _event(commit), "retire_commit": checkpoint["retire_commit"]},
                             "wrapper_has_aggregate_ap50": all(k in evaluation for k in ("box_map50", "mask_map50")),
                             "wrapper_has_per_class_ap50": all({"box_ap50", "mask_ap50"} <= row.keys() for row in evaluation["per_class"])})
            data[name], summaries[epoch, job] = raw, evaluation
    require(set(journal.val) == {(epoch * BATCHES, job) for epoch in EPOCHS for job in VAL_JOBS}
            and len(receipts) == 160, "Incomplete historical J1 H200 evaluation matrix")
    return data, summaries, checkpoints, {"passes": len(receipts), "receipts": receipts, "configurations": configurations,
                                           "class_support": class_support, "val_files_sha256": VAL_FILES_SHA}


def _endpoint(root, journal, done, checkpoints, summaries):
    require(done["status"] == "NATIVE_COMPLETE" and done["journal"] == journal.prefix
            and done["updates"] == LAST_STEP and done["validation_jobs"] == 160
            and done["permanent_checkpoints"] == [0, 2100, LAST_STEP]
            and done["E200_VAL"] == {job: journal.val[LAST_STEP, job]["artifact"] for job in VAL_JOBS}
            and done["best"] == journal.best[LAST_STEP], "J1 DONE receipt or endpoint is inconsistent with the journal")
    terminal, = (row for row in journal.rows if row["event"] == "TRAIN_COMPLETE")
    require(done["last"] == terminal["fields"]["endpoints"], "J1 Last artifact records changed")
    best, last = {}, {}
    for role in ("MASTER", "EMA"):
        artifact_root = root / "artifacts"
        best_path = verify_receipt(artifact_root, done["best"][role])
        best_record = json.loads(_read_file(best_path))
        job = role + "_STANDARD"

        def fitness(epoch):
            summary = summaries[epoch, job]
            return summary["box_map"] + summary["mask_map"], epoch

        score, epoch = max(fitness(epoch) for epoch in EPOCHS)
        chosen = checkpoints[epoch * BATCHES]
        require(best_record["epoch"] == epoch and best_record["fitness"] == score and best_record["role"] == role
                and best_record["evaluation"] == journal.val[epoch * BATCHES, job]["artifact"]
                and best_record["checkpoint"] == chosen["checkpoint"], "J1 Best selection or VAL reference differs")
        require(best_record["permanent_reference"] == chosen["payload_present"], "J1 Best checkpoint retention differs")
        if best_record["weights"] is not None:
            verify_receipt(artifact_root, best_record["weights"])
        best[role] = {"selection": done["best"][role], **best_record}

        last_path = verify_receipt(artifact_root, done["last"][role])
        marker = last_path.with_suffix(".receipt.json")
        marker_raw = _read_file(marker)
        marker_record = json.loads(marker_raw)
        metadata = marker_record["metadata"]
        endpoint = checkpoints[LAST_STEP]
        require(marker_record["payload"] == done["last"][role] and metadata["bindings"] == done["bindings"]
                and metadata["epoch"] == 200 and metadata["checkpoint_sha256"] == endpoint["checkpoint"]["sha256"]
                and metadata["full_role_sha256"] == endpoint["role_state_sha256"][role],
                "J1 Last weight differs from the evaluated E200 role")
        last[role] = {"weights": done["last"][role], "receipt": _ref(marker.relative_to(root), marker_raw), "metadata": metadata}
    return {"terminal_event": _event(terminal), "E200": done["E200_VAL"], "best": best, "last": last,
            "permanent_checkpoints": {str(step // BATCHES): checkpoints[step] for step in (0, 2100, LAST_STEP)}}


def _console_recovery(log_root, summaries):
    records, sources, logs = {}, [], {}
    for phase, (name, expected, count, _) in enumerate(console.PHASES):
        raw = _read_file(log_root / name)
        require(_hash(raw) == expected, "Original J1 console SHA differs: " + name)
        lines = console.ANSI.sub("", raw.decode("utf-8")).splitlines()
        starts = [index for index, line in enumerate(lines) if console.OVERALL.match(line)]
        epochs = EPOCHS[:2] if phase == 0 else EPOCHS[2:]
        keys = [f"validation_{epoch:03d}_{job}.json" for epoch in epochs for job in VAL_JOBS]
        require(len(starts) == count == len(keys), "Original J1 console pass count differs: " + name)
        for ordinal, (start, key) in enumerate(zip(starts, keys, strict=True), 1):
            record = console.from_block(lines, start, summaries / key, name, expected, ordinal)
            records[key] = record
        sources.append({**_ref(Path("console_logs") / name, raw), "original_file": name,
                        "complete_val_blocks_in_log": count, "selected_blocks": count, "display_significant_digits": 3})
        logs[name] = raw
    require(len(records) == 160, "J1 console AP50 coverage differs from the 160 structured VAL receipts")
    return {"schema": "PCSS_J1_H200_CONSOLE_AP50_V1", "source": "native_console_3sigfigs", "records": records,
            "phase_order": "E5/E10 original worker, E15–E200 resumed worker; MASTER Standard, MASTER Fixed, EMA Standard, EMA Fixed",
            "note": "AP50 retains three display significant digits; aggregate/class AP50–95 and support bind each printed block.",
            "sources": sources}, logs


def _publish(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    require(path.stat().st_size == len(raw) and sha256(path) == _hash(raw), "J1 archive byte copy differs")
    return _ref(path, raw)


def archive(root, output, *, log_root=None, frozen_root=FROZEN_ROOT):
    root, output, frozen_root = map(lambda value: Path(value).absolute(), (root, output, frozen_root))
    log_root = root.parent if log_root is None else Path(log_root).absolute()
    require(root.name == "j1" and root.resolve(strict=True) == root and log_root.resolve(strict=True) == log_root
            and output.resolve() == output and not output.exists() and not output.is_relative_to(root.parent)
            and not output.is_relative_to(frozen_root) and not output.is_relative_to(log_root),
            "J1 archive requires a fresh output outside immutable historical TRAIN/VAL roots")
    owner_raw, done_raw, journal_raw = (_read_file(root / name) for name in ("owner.json", "DONE.json", "journal.jsonl"))
    owner, done = json.loads(owner_raw), json.loads(done_raw)
    require(_hash(owner_raw) == OWNER_SHA and _hash(journal_raw) == JOURNAL_SHA and owner["arm"] == "j1"
            and done["bindings"] == owner["bindings"], "J1 archived source, owner or DONE binding differs")
    journal = StorageJournal(root / "journal.jsonl", owner["bindings"], policy(200))
    require(journal.complete and journal.committed == LAST_STEP and journal.prefix == CHAIN and not journal.rolling,
            "J1 journal did not close with 200 epochs and only the permanent checkpoints live")
    data, summaries, checkpoints, validation = _val_archive(root, journal)
    endpoint = _endpoint(root, journal, done, checkpoints, summaries)
    console_ap50, console_logs = _console_recovery(log_root, root / "artifacts")
    require(all(row["provenance"]["structured_summary_sha256"] == _hash(data[name])
                for name, row in console_ap50["records"].items()), "J1 console AP50 anchor changed while reading")
    train_raw, training = _train_projection(journal, frozen_root)

    output.mkdir(parents=True, exist_ok=False)
    for name, raw in {**data, "journal.jsonl": journal_raw, "owner.json": owner_raw, "DONE.json": done_raw,
                      "training_steps.jsonl": train_raw}.items():
        _publish(output / name, raw)
    (output / "console_logs").mkdir()
    for name, raw in console_logs.items():
        _publish(output / "console_logs" / name, raw)
    fsync_directory(output / "console_logs")
    console_receipt = write_json_exclusive(output / "console_ap50.json", console_ap50)
    report = {"schema": "PCSS_V04_J1_H200_E5_E200_SOURCE_V1", "status": "PASS", "source_root": str(root),
              "source_owner_sha256": OWNER_SHA, "source_done_sha256": _hash(done_raw),
              "source_identity": journal.identity, "source_bindings": owner["bindings"],
              "journal": {"file_sha256": JOURNAL_SHA, "chain_prefix": journal.prefix, "complete_effective_updates": LAST_STEP,
                          "complete_val_passes": len(journal.val), "receipt": _ref(Path("journal.jsonl"), journal_raw)},
              "console_ap50": {"file": "console_ap50.json", "bytes": console_receipt["bytes"], "sha256": console_receipt["sha256"],
                               "display_significant_digits": 3, "complete_passes": len(console_ap50["records"])},
              "validation": validation, "training": training, "endpoint": endpoint,
              "audit_calls": {"models": 0, "checkpoint_tensor_loads": 0, "training": 0, "VAL": 0, "TEST": 0}}
    receipt = write_json_exclusive(output / "provenance.json", report)
    fsync_directory(output)
    fsync_directory(output.parent)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=J1_ROOT)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--frozen-root", type=Path, default=FROZEN_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(archive(args.root, args.output, log_root=args.logs, frozen_root=args.frozen_root), sort_keys=True))


if __name__ == "__main__":
    main()
