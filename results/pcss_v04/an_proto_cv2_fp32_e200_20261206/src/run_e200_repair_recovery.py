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
    original.require(owned.resolve(strict=True) == owned and owned.is_dir(), "Missing E172 run root")
    runtime = owned / "runtime"
    scratch = owned / "r"
    home = runtime / "home"
    for key, sub in {"YOLO_CONFIG_DIR": "ultralytics", "XDG_CACHE_HOME": "cache", "TORCH_HOME": "torch",
                     "MPLCONFIGDIR": "matplotlib", "TORCHINDUCTOR_CACHE_DIR": "inductor",
                     "TRITON_CACHE_DIR": "triton", "CUDA_CACHE_PATH": "cuda"}.items():
        os.environ[key] = str(runtime / sub)
    os.environ["HOME"] = str(home)
    for key in ("TMPDIR", "TMP", "TEMP"):
        os.environ[key] = str(scratch)
    tempfile.tempdir = str(scratch)
    original.require(len(os.fsencode(scratch / "pymp-12345678/listener-12345678")) <= 107,
                     "Native four-worker/VAL tensor IPC address is too long")
    os.chdir(scratch)
    return owned


def recover_e172(run, exact, torch, owned, bound, bindings, controls):
    from tools.exp18.checkpoint import _tree, state_hash
    from tools.exp18.common import write_json_exclusive

    halt = original.read(original.OUT / "CONTINUATION_HOLD.json")
    original.require(halt["phase"] == "CHECKPOINT" and halt["status"] == "HOLD"
                     and halt["error"] == "Current epoch receipt has not been committed to the continuation journal"
                     and (halt["attempted"], halt["accepted"], halt["last_accepted"], halt["planned_step"])
                     == (21, 21, 3612, 3612), "HOLD was not the verified journal JSON-key representation issue")
    epochs = [json.loads(line) for line in (owned / "epochs.jsonl").read_bytes().splitlines()]
    rows = [json.loads(line) for line in (owned / "steps.jsonl").read_bytes().splitlines()]
    original.require(len(epochs) == 1 and (epochs[0]["epoch"], epochs[0]["step"]) == (172, 3612)
                     and not list((owned / "val").iterdir()) and len(rows) == 21
                     and [row["step"] for row in rows] == list(range(3592, 3613)),
                     "E172 commit or exact update/VAL scope differs")
    for row in rows:
        observed = row["training"]
        control = controls[row["step"]]
        original.require(row["optimizer_calls"] == 1 and row["gradient_observations"] == 2
                         and observed["amp_skips"] == 0 and observed["ema_updates"] == row["step"]
                         and all(observed[key] == control[key] for key in
                                 (*run.pilot_run.IDENTITY_KEYS, "lr", "epoch", "batch_index", "images",
                                  "selected_class_exposures", "class_exposures")),
                         "Already committed E172 step evidence differs")
    summary = epochs[0]
    cpu = summary["checkpoint_full_state"]
    original.require(cpu["cpu_roundtrip"] == "EXACT" and cpu["ema_updates"] == 3612
                     and all(str(int(k)) == k for k in cpu["optimizer_clock_counts"]),
                     "E172 full checkpoint was not accepted before the receipt error")
    demonstrated = {**summary, "checkpoint_full_state": {
        **cpu, "optimizer_clock_counts": {int(k): v for k, v in cpu["optimizer_clock_counts"].items()}}}
    original.require(demonstrated != summary and json.loads(json.dumps(demonstrated, allow_nan=False)) == summary,
                     "Could not isolate journal error to conversion of AdamW counter keys")
    ref = summary["checkpoint"]
    path = run.pilot_run.verify_file(owned, ref)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _tree(payload)
    active = cpu["decoder_updates"]
    original.require(set(payload) == exact.STATE_KEYS and payload["bindings"] == bindings
                     and (payload["epoch"], payload["step"], payload["ema"]["updates"],
                          payload["ema"]["head_active_updates"]) == (172, 3612, 3612, active)
                     and payload["role_state_sha256"] == ref["role_state_sha256"]
                     and state_hash(payload) == cpu["payload_sha256"]
                     and {key: state_hash(payload[key]) for key in cpu["domains"]} == cpu["domains"],
                     "Persisted E172 full state differs")
    master, ema = payload["state"], payload["ema"]
    hashes = {"MASTER": state_hash(master), "EMA_model": state_hash(ema["state"]), "EMA": state_hash(ema),
              "MASTER_BN": state_hash(exact._bn(master, role="MASTER")),
              "EMA_BN": state_hash(exact._bn(ema["state"], role="EMA"))}
    hashes.update({name: state_hash(payload[field]) for name, field in (
        ("AdamW", "optimizer"), ("LambdaLR", "scheduler"), ("GradScaler", "scaler"),
        ("RNG", "rng"), ("backend", "backend"),
    )})
    original.require(hashes["MASTER"] == ref["role_state_sha256"]["MASTER"]
                     and hashes["EMA_model"] == ref["role_state_sha256"]["EMA"],
                     "E172 role state differs")
    accepted_init = exact._bound_json(original.ORIGINAL_START / "ACCEPTED.json", exact.ACCEPTANCE_SHA256["pilot_an"])
    initial_start = exact._bound_json(original.ORIGINAL_START / "START.json", accepted_init["start_sha256"])
    adapter, initialization = run.pilot_run.init_state(original.COCO, original.WEIGHTS)
    original.require(all(initial_start[key] == value for key, value in initialization.items())
                     and bindings["parent_execution_id"] == bound["execution_id"],
                     "E172 historical model builder or execution identity differs")
    evidence = {"source_checkpoint_sha256": ref["sha256"], "checkpoint_payload_sha256": cpu["payload_sha256"],
                "bindings": bindings, "initialization": initialization, "state_hashes": hashes}
    with patch.multiple(exact, EPOCH=172, STEP=3612, ACTIVE_STEPS=active):
        restored = exact.restore_adapter(adapter, payload, source_evidence=evidence)
    restored.update(status="EXACT_E172_ENGINEERING_RESUME_PASS", next_epoch=173, next_step=3613, replayed_updates=0,
                    journal_serialization="Decimal AdamW clock keys represented as strings in JSON")
    write_json_exclusive(owned / "RESTORE_E172.json", restored)
    return adapter, payload["backend"], summary, rows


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
            "optimizer_clock_counts": dict(Counter(map(str, clocks.values()))),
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
    previous_start = original.read(owned / "START.json")
    bindings = previous_start["bindings"]
    original.require(previous_start["status"] == "E171_VERIFIED" and bindings["repair_commit"] == REPAIR_HEAD
                     and bindings["source_e171_sha256"] == RESUME_SHA
                     and all(bindings[k] == bound[k] for k in bound if k != "execution_id"),
                     "Independent E172 execution identity differs")
    guard = run.pilot_run.PilotIO(owned, frozen)
    assign = TaskAlignedAssigner._forward

    def require_cuda_tal(assigner, scores, *args):
        original.require(scores.is_cuda, "TAL attempted CPU fallback after CUDA OOM")
        return assign(assigner, scores, *args)

    started, clock = original.stamp(), time.perf_counter()
    with guard.scope(), patch.object(run.pilot_val, "EPOCHS", VAL_EPOCHS), patch.object(
            TaskAlignedAssigner, "_forward", require_cuda_tal):
        PHASE.update(status="RECOVERY_E172")
        original.versions(torch, torchvision, ultralytics)
        adapter, backend, first_summary, first_rows = recover_e172(run, exact, torch, owned, bound, bindings, controls)
        PHASE.update(attempted=21, accepted=21, last_accepted=3612)
        static_keys = tuple(adapter.model.state_dict())
        parameter_ids = tuple(id(p) for p in adapter.model.parameters())
        packets = run.ContinuedPackets(owned, bindings=bindings)
        old_cursor = packets.open_epoch(171)
        original.require(old_cursor.manifest_sha256 == first_summary["replay_manifest_sha256"]
                         and all(row["packet_manifest_sha256"] == old_cursor.manifest_sha256
                                 and row["cursor_after"] == offset + 1 for offset, row in enumerate(first_rows)),
                         "Already committed E172 cache state differs")
        old_cursor.next_index = 21
        packets.release_committed(old_cursor, first_summary)
        print("E172/3612 exact engineering resume verified; no step replay", flush=True)
        index = _train_index()
        evaluator = run.pilot_val.PilotValidation(output=owned / "val", scratch=owned / "val_runtime",
                                                 frozen=frozen, guard=guard, bindings=bindings)
        best, transient = {}, None
        totals = [sum(row["training"]["selected_class_exposures"][i] for row in first_rows) for i in range(6)]
        val_count, scheduled = 0, {}
        max_reserved = max(row["training"]["peak_reserved_bytes"] for row in first_rows)
        with (owned / "steps.jsonl").open("a", encoding="utf-8", newline="\n") as steps, \
             (owned / "epochs.jsonl").open("a", encoding="utf-8", newline="\n") as epochs:
            for epoch in range(173, LAST_EPOCH + 1):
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
            "status": "PASS_E200", "bindings": bindings, "started_at": previous_start["started_at"],
            "resumed_at": started, "finished_at": original.stamp(), "engineering_restart_after_accepted_step": 3612,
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
        original.publish("CONTINUATION_HOLD_AFTER_E172_RECOVERY.json", json_safe({
            **PHASE, "phase": PHASE["status"], "status": "HOLD", "time": original.stamp(),
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
            "original_pilot_status": "HOLD",
        }))
        raise

