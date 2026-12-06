"""Resume the approved repair using the original H200 packet worker, trainer and VAL."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from unittest.mock import patch
from uuid import uuid4

import run_isolated_e171 as original

FIRST_EPOCH, LAST_EPOCH, FIRST_STEP, LAST_STEP = 172, 200, 3592, 4200
VAL_EPOCHS = tuple(range(175, 201, 5))
REPAIR_HEAD = "2918b834c9c15371d07384f3e8961f1a08f30ec0"
RESUME_SHA = "cd1e111dac75b2494b31f2fe69b770a998a7b89719ef7c490f0f627dd832d7cd"
PHASE = {"status": "STAGING", "attempted": 0, "accepted": 0, "last_accepted": 3591}


def setup():
    layers = ("recovery", "continuation", "report_repair", "legacy")
    paths = [str(original.MODULES / label) for label in layers] + [str(original.HIST)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    owned = original.ROOT / "pilot_an"
    owned.mkdir()
    (owned / "checkpoints").mkdir()
    from tools.pcss_v04 import pilot_run

    runtime = pilot_run.set_scratch(owned)
    scratch = owned / "r"
    scratch.mkdir()
    home = runtime / "home"
    home.mkdir()
    os.environ["HOME"] = str(home)
    for key in ("TMPDIR", "TMP", "TEMP"):
        os.environ[key] = str(scratch)
    tempfile.tempdir = str(scratch)
    original.require(len(os.fsencode(scratch / "pymp-12345678/listener-12345678")) <= 107,
                     "Native four-worker/VAL tensor IPC address is too long")
    os.chdir(scratch)
    return owned


def restore(run, exact, torch, bound):
    from collections import Counter
    from tools.exp18.checkpoint import _tree, state_hash

    source = original.INPUT / "E171.pt"
    approved = original.read(original.INPUT / "E171_RESUME_RECEIPT.json")
    original.require(original.sha(source) == RESUME_SHA == approved["checkpoint_sha256"]
                     and approved["status"] == "PASS_E171_CHECKPOINT"
                     and approved["cpu_roundtrip"] == "EXACT"
                     and approved["required_continuation_precision"] == "Proto.cv2 local FP32 A/N"
                     and (approved["next_epoch"], approved["next_batch_index"], approved["next_step"]) == (172, 0, 3592)
                     and source.stat().st_size == approved["bytes"], "E171 source and audit receipt differ")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    _tree(payload)
    master, ema = payload["state"], payload["ema"]
    roles = {"MASTER": state_hash(master), "EMA": state_hash(ema["state"])}
    original.require(set(payload) == exact.STATE_KEYS
                     and payload["schema"] == "PCSS_V04_PILOT_CHECKPOINT_V1"
                     and payload["bindings"] == bound
                     and (payload["epoch"], payload["step"], ema["updates"], ema["head_active_updates"])
                     == (171, 3591, 3591, 3340)
                     and payload["scheduler"]["last_epoch"] == 170
                     and payload["scheduler"]["_last_lr"] == original.CANDIDATE_LR
                     and [g["lr"] for g in payload["optimizer"]["param_groups"]] == original.CANDIDATE_LR
                     and payload["scaler"] == approved["scaler"]
                     and state_hash(payload) == approved["payload_sha256"]
                     and roles == payload["role_state_sha256"] == {key: approved[key] for key in roles}
                     and {key: state_hash(payload[key]) for key in approved["domains"]} == approved["domains"],
                     "E171 complete CPU payload or audit fingerprints differ")
    hashes = {"MASTER": roles["MASTER"], "EMA_model": roles["EMA"], "EMA": state_hash(ema),
              "MASTER_BN": state_hash(exact._bn(master, role="MASTER")),
              "EMA_BN": state_hash(exact._bn(ema["state"], role="EMA"))}
    hashes.update({name: state_hash(payload[field]) for name, field in (
        ("AdamW", "optimizer"), ("LambdaLR", "scheduler"), ("GradScaler", "scaler"),
        ("RNG", "rng"), ("backend", "backend"),
    )})
    accepted_init = exact._bound_json(original.ORIGINAL_START / "ACCEPTED.json", exact.ACCEPTANCE_SHA256["pilot_an"])
    initial_start = exact._bound_json(original.ORIGINAL_START / "START.json", accepted_init["start_sha256"])
    adapter, initialization = run.pilot_run.init_state(original.COCO, original.WEIGHTS)
    original.require(all(initial_start[key] == value for key, value in initialization.items()),
                     "Historical model builder identity differs")
    evidence = {"source_checkpoint_sha256": RESUME_SHA, "checkpoint_payload_sha256": state_hash(payload),
                "bindings": bound, "initialization": initialization, "state_hashes": hashes}
    with patch.multiple(exact, EPOCH=171, STEP=3591, ACTIVE_STEPS=3340):
        names, clocks = exact._check_optimizer_mapping(adapter, payload)
        original.require(state_hash(names) == approved["optimizer_parameter_order_sha256"]
                         and dict(Counter(map(str, clocks.values()))) == approved["optimizer_clock_counts"],
                         "E171 optimizer identity or clocks differ")
        restored = exact.restore_adapter(adapter, payload, source_evidence=evidence)
    restored.update(status="EXACT_E171_RESTORE_PASS", epoch=171, step=3591,
                    next_epoch=172, next_batch_index=0, next_step=3592)
    return adapter, payload["backend"], restored


def verify_saved(run, exact, torch, owned, adapter, bindings, saved):
    from collections import Counter
    from tools.exp18.checkpoint import _rng_for_safe_pickle, _tree, backend_state, state_hash

    path = run.pilot_run.verify_file(owned, saved)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _tree(payload)
    step, epoch = saved["step"], saved["epoch"]
    live = {
        "state": _tree(adapter.model.state_dict(), native=True),
        "ema": _tree(adapter.ema.state_dict(), native=True),
        "optimizer": _tree(adapter.optimizer.state_dict(), native=True),
        "scheduler": adapter.scheduler.state_dict(), "scaler": adapter.scaler.state_dict(),
        "rng": _rng_for_safe_pickle(native=True), "backend": backend_state(),
        "model_config": adapter.model.yaml, "class_names": dict(adapter.model.names),
    }
    expected = {"schema": "PCSS_V04_PILOT_CHECKPOINT_V1", "bindings": bindings, "epoch": epoch,
                "step": step, "role_state_sha256": saved["role_state_sha256"], **live}
    original.require(set(payload) == exact.STATE_KEYS and state_hash(payload) == state_hash(expected)
                     and payload["scheduler"]["last_epoch"] == epoch - 1,
                     "Full saved E171 repair continuation checkpoint CPU readback differs")
    with patch.multiple(exact, EPOCH=epoch, STEP=step, ACTIVE_STEPS=adapter.ema.head_active_updates):
        names, clocks = exact._check_optimizer_mapping(adapter, payload)
    return {"cpu_roundtrip": "EXACT", "payload_sha256": state_hash(payload),
            "domains": {key: state_hash(payload[key]) for key in live},
            "optimizer_parameter_order_sha256": state_hash(names),
            "optimizer_clock_counts": dict(Counter(clocks.values())),
            "ema_updates": adapter.ema.updates, "decoder_updates": adapter.ema.head_active_updates,
            "scheduler_last_epoch": epoch - 1, "scaler": payload["scaler"],
            "next_epoch": epoch + 1, "next_batch_index": 0, "next_step": step + 1}


def main():
    source_bindings = original.read(original.OUT / "ISOLATED_INPUT_BINDINGS.json")
    original.check_source_inputs(source_bindings)
    owned = setup()

    import torch
    import torchvision
    import ultralytics
    from tools.exp18 import formal_v2
    from tools.exp18.checkpoint import _rng_for_safe_pickle, backend_state, state_hash
    from tools.exp18.common import digest, write_json_exclusive
    from tools.exp18.storage_journal import fsync_directory
    from tools.pcss_v04 import continuation_run as run, continuation_restore as exact
    from tools.pcss_v04 import train_model
    from tools.pcss_v04.train_packets import _train_index
    from ultralytics.utils.tal import TaskAlignedAssigner
    from precision_patch import ProtoCV2Precision
    from observed_update import update_once

    config = original.read(original.INPUT / "CONFIG.json")
    bound = original.read(original.INPUT / "START.json")["bindings"]
    terminal = original.read(original.INPUT / "HOLD_E171_RECEIPT.json")
    original.require(config["profile"] == run.PROFILE and config["profile"]["lambda"] == 24.0
                     and config["profile"]["amp_dtype"] == "float16"
                     and config["code_commit"] == bound["code_commit"]
                     and config["source_sha256"] == run._overlay_identity() == bound["source_sha256"]
                     and digest(config["profile"]) == bound["config_sha256"]
                     and original.sha(original.INPUT / "CONFIG.json") == bound["approval_sha256"]
                     and terminal["status"] == "HOLD_NONFINITE_YOLO" and terminal["failed_update"] == 3572
                     and terminal["last_executed_step_sha256"] == original.EXPECTED_3571,
                     "Original frozen training profile or HOLD identity differs")
    for module, route in ((run, "continuation"), (exact, "continuation"), (run.pilot_run, "legacy"),
                          (run.pilot_val, "legacy"), (train_model, "legacy")):
        original.require(Path(module.__file__).resolve().is_relative_to(original.MODULES / route),
                         "Historical module route differs")
    frozen = formal_v2.collect_plan(run.HISTORICAL)[0]["VAL"]
    with (original.INPUT / "a_steps.jsonl").open(encoding="utf-8") as stream:
        controls = {row["step"]: row for row in map(json.loads, stream) if row["step"] >= FIRST_STEP}
    original.require(list(controls) == list(range(FIRST_STEP, LAST_STEP + 1)), "Pilot-A control identity differs")
    bindings = {**bound, "execution_id": uuid4().hex, "parent_execution_id": bound["execution_id"],
                "repair_commit": REPAIR_HEAD, "repair_precision": "Proto.cv2 local FP32 A/N",
                "source_e171_sha256": RESUME_SHA,
                "input_bindings_sha256": original.sha(original.OUT / "ISOLATED_INPUT_BINDINGS.json")}
    guard = run.pilot_run.PilotIO(owned, frozen)
    assign = TaskAlignedAssigner._forward

    def require_cuda_tal(assigner, scores, *args):
        original.require(scores.is_cuda, "TAL attempted CPU fallback after CUDA OOM")
        return assign(assigner, scores, *args)

    started, clock = original.stamp(), time.perf_counter()
    with guard.scope(), patch.object(run.pilot_val, "EPOCHS", VAL_EPOCHS), patch.object(
            TaskAlignedAssigner, "_forward", require_cuda_tal):
        PHASE.update(status="RESTORING_E171")
        environment = original.versions(torch, torchvision, ultralytics)
        adapter, backend, restored = restore(run, exact, torch, bound)
        write_json_exclusive(owned / "RESTORE.json", restored)
        write_json_exclusive(owned / "START.json", {
            "status": "E171_VERIFIED", "started_at": started, "bindings": bindings, "environment": environment,
            "next_epoch": FIRST_EPOCH, "next_step": FIRST_STEP, "last_authorized_step": LAST_STEP,
            "val_epochs": VAL_EPOCHS, "original_pilot_status": "HOLD", "TEST": 0,
        })
        print("E171/3591 exact restore verified", flush=True)
        static_keys = tuple(adapter.model.state_dict())
        parameter_ids = tuple(id(p) for p in adapter.model.parameters())
        packets = run.ContinuedPackets(owned, bindings=bindings)
        index = _train_index()
        evaluator = run.pilot_val.PilotValidation(output=owned / "val", scratch=owned / "val_runtime",
                                                 frozen=frozen, guard=guard, bindings=bindings)
        best, transient = {}, None
        totals, val_count, max_reserved, scheduled = [0] * 6, 0, 0, {}
        with (owned / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as steps, \
             (owned / "epochs.jsonl").open("x", encoding="utf-8", newline="\n") as epochs:
            for epoch in range(FIRST_EPOCH, LAST_EPOCH + 1):
                t = time.perf_counter()
                PHASE.update(status="PREPARING_TRAIN", epoch=epoch, planned_step=(epoch - 1) * 21 + 1)
                lr = run._enter_epoch(adapter, epoch)
                scheduler = adapter.scheduler.state_dict()
                rng_before = state_hash(_rng_for_safe_pickle(native=True))
                cursor = packets.open_epoch(epoch - 1)
                original.require(state_hash(_rng_for_safe_pickle(native=True)) == rng_before,
                                 "CPU packet preparation changed resumed RNG")
                with ProtoCV2Precision(adapter.model) as precision:
                    for offset in range(21):
                        step = (epoch - 1) * 21 + 1 + offset
                        PHASE.update(status="TRAIN", planned_step=step)
                        PHASE.pop("active_update", None)
                        original.require(step == PHASE["last_accepted"] + 1 and cursor.next_index == offset,
                                         "TRAIN update or frozen packet cursor out of order")
                        rng_before = state_hash(_rng_for_safe_pickle(native=True))
                        packet, selected, native = run._adapt(cursor, index, step)
                        original.require(state_hash(_rng_for_safe_pickle(native=True)) == rng_before
                                         and scheduler == adapter.scheduler.state_dict()
                                         and [g["lr"] for g in adapter.optimizer.param_groups] == lr
                                         and controls[step]["lr"] == lr,
                                         "TRAIN adaptation changed RNG, H200 scheduler or LR")
                        PHASE["attempted"] += 1
                        evidence = update_once(run, train_model, precision, adapter, packet,
                                               controls[step], step, selected, torch, PHASE)
                        del packet
                        original.require(adapter.scheduler.state_dict() == scheduler and backend_state() == backend
                                         and tuple(adapter.model.state_dict()) == static_keys
                                         and tuple(id(p) for p in adapter.model.parameters()) == parameter_ids,
                                         "Backend, scheduler or parameter mapping changed during TRAIN")
                        evidence.update(epoch=epoch, batch_index=offset, cursor_after=cursor.next_index,
                                        packet_manifest_sha256=cursor.manifest_sha256)
                        run.pilot_run.append_row(steps, evidence)
                        PHASE.update(accepted=PHASE["accepted"] + 1, last_accepted=step)
                        totals = [a + b for a, b in zip(totals, selected, strict=True)]
                        max_reserved = max(max_reserved, evidence["training"]["peak_reserved_bytes"])
                        PHASE.pop("active_update", None)
                        print(f"Update{step} ACCEPTED", flush=True)
                PHASE.update(status="CHECKPOINT", planned_step=step)
                saved = run.pilot_run.checkpoint(owned, adapter, bindings, epoch, step)
                full = verify_saved(run, exact, torch, owned, adapter, bindings, saved)
                summary = {"epoch": epoch, "step": step, "checkpoint": saved, "checkpoint_full_state": full,
                           "replay_manifest_sha256": cursor.manifest_sha256, "lr": lr}
                if epoch in VAL_EPOCHS:
                    PHASE.update(status="FORMAL_VAL")
                    t_val = time.perf_counter()
                    jobs = evaluator.run_epoch(adapter, epoch=epoch, checkpoint_path=run.pilot_run.verify_file(owned, saved),
                                               role_state_sha256=saved["role_state_sha256"])
                    original.require(set(jobs) == set(run.JOBS), "Expected exactly four frozen VAL passes")
                    original.require(verify_saved(run, exact, torch, owned, adapter, bindings, saved) == full,
                                     "VAL changed saved/live training state")
                    summary.update(val=jobs, val_seconds=time.perf_counter() - t_val)
                    run.pilot_run.read_candidate_eval(owned, jobs, saved, epoch, best)
                    val_count += len(jobs)
                    scheduled[epoch] = saved
                summary["seconds"] = time.perf_counter() - t
                run.pilot_run.append_row(epochs, summary)
                packets.release_committed(cursor, summary)
                run._rotate(owned, transient)
                transient = None if epoch in VAL_EPOCHS else saved
                print(f"E{epoch} COMMITTED Update{step}, VAL {'4' if epoch in VAL_EPOCHS else '0'}", flush=True)
        PHASE.update(status="FINAL_GATE")
        expected_exposure = [sum(row["selected_class_exposures"][i] for row in controls.values()) for i in range(6)]
        original.require(step == LAST_STEP and PHASE["accepted"] == PHASE["attempted"] == 609
                         and adapter.ema.updates == 4200 and list(scheduled) == list(VAL_EPOCHS)
                         and val_count == 24 and totals == expected_exposure
                         and not guard.cpu.events["blocked_TEST"] and not guard.train.events["blocked_TEST"],
                         "Final update, VAL, exposure or dataset guard differs")
        write_json_exclusive(owned / "DONE.json", {
            "status": "PASS_E200", "bindings": bindings, "started_at": started, "finished_at": original.stamp(),
            "seconds": time.perf_counter() - clock, "new_updates": 609, "effective_updates": 4200,
            "val_passes": val_count, "TEST": 0, "original_pilot_status": "HOLD", "amp_skips": 0,
            "checkpoint": saved, "checkpoint_full_state": full, "scheduled_checkpoints": scheduled,
            "best_repair_window": best, "last_val": jobs, "frozen_class_exposures": totals,
            "peak_reserved_bytes": max_reserved, "steps_sha256": original.sha(owned / "steps.jsonl"),
            "epochs_sha256": original.sha(owned / "epochs.jsonl"),
            "guards": {"train": guard.train.events, "cpu": guard.cpu.events},
        })
        fsync_directory(owned)


def json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {key: json_safe(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    return value


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        original.publish("CONTINUATION_HOLD.json", json_safe({
            **PHASE, "phase": PHASE["status"], "status": "HOLD", "time": original.stamp(),
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
            "original_pilot_status": "HOLD",
        }))
        raise

