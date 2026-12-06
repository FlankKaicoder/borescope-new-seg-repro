"""E171 precision repair only. Call the original Pilot train_step for all updates."""
import json
import sys
import traceback
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import run_isolated_e171 as original

STATE_SHA = "425b39568533a28819fe263b7c67ef19b19eefa06605c4a67fca55fd072f8f12"
EPOCH = 171
FIRST = 3572
LAST = 3591
LR = original.CANDIDATE_LR
attempted, accepted = [], []
phase = {}


def restore_source(run, exact, torch, bound):
    from tools.exp18.checkpoint import _tree, state_hash

    source = original.INPUT / "UPDATE3571_RECONSTRUCTED_STATE.pt"
    original.require(original.sha(source) == STATE_SHA, "Approved Update3571 file identity differs")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    _tree(payload)
    master, ema = payload["state"], payload["ema"]
    cursor = payload["cursor"]
    original.require(
        payload["schema"] == "PCSS_V04_E171_ISOLATED_RECONSTRUCTION_STATE_V1"
        and payload["bindings"] == bound
        and (payload["epoch"], payload["step"], payload["batch_index"]) == (EPOCH, FIRST - 1, 0)
        and (cursor["epoch"], cursor["next_batch_index"], cursor["next_step"]) == (EPOCH, 1, FIRST)
        and cursor["sealed_packet_manifest_sha256"] == original.sha(original.INPUT / "packets/manifest.json")
        and payload["original_E170_checkpoint_sha256"] == original.ORIGINAL_E170
        and ema["updates"] == FIRST - 1 and ema["head_active_updates"] == 3320
        and payload["scheduler"]["last_epoch"] == 170 and payload["scheduler"]["_last_lr"] == LR
        and [g["lr"] for g in payload["optimizer"]["param_groups"]] == LR
        and payload["scaler"]["scale"] == 2.0 and payload["scaler"]["_growth_tracker"] == 1571,
        "Approved Update3571 state, scheduler or cursor differs",
    )
    roles = {"MASTER": state_hash(master), "EMA": state_hash(ema["state"])}
    original.require(roles == payload["role_state_sha256"], "Approved MASTER or EMA fingerprint differs")
    hashes = {
        "MASTER": roles["MASTER"], "EMA_model": roles["EMA"], "EMA": state_hash(ema),
        "MASTER_BN": state_hash(exact._bn(master, role="MASTER")),
        "EMA_BN": state_hash(exact._bn(ema["state"], role="EMA")),
    }
    hashes.update({name: state_hash(payload[field]) for name, field in (
        ("AdamW", "optimizer"), ("LambdaLR", "scheduler"), ("GradScaler", "scaler"),
        ("RNG", "rng"), ("backend", "backend"),
    )})
    accepted_init = exact._bound_json(original.ORIGINAL_START / "ACCEPTED.json", exact.ACCEPTANCE_SHA256["pilot_an"])
    start = exact._bound_json(original.ORIGINAL_START / "START.json", accepted_init["start_sha256"])
    adapter, found_init = run.pilot_run.init_state(original.COCO, original.WEIGHTS)
    original.require(all(start[key] == value for key, value in found_init.items()), "Original builder identity differs")
    evidence = {
        "source_checkpoint_sha256": STATE_SHA, "checkpoint_payload_sha256": state_hash(payload),
        "bindings": bound, "initialization": found_init, "state_hashes": hashes,
    }
    with patch.multiple(exact, EPOCH=EPOCH, STEP=FIRST - 1, ACTIVE_STEPS=3320):
        restored = exact.restore_adapter(adapter, payload, source_evidence=evidence)
    restored.update(status="EXACT_UPDATE3571_RESTORE_PASS", source_cursor=cursor,
                    epoch_entry_calls=0, scheduler_advance_calls=0)
    original.publish("UPDATE3571_RESTORE_RECEIPT.json", restored)
    return adapter, payload


def cpu_verify(adapter, exact, torch, path, expected, step):
    from tools.exp18.checkpoint import _tree, state_hash

    observed = torch.load(path, map_location="cpu", weights_only=True)
    _tree(observed)
    original.require(state_hash(observed) == state_hash(expected), "Full saved payload CPU readback differs")
    with patch.multiple(exact, EPOCH=EPOCH, STEP=step, ACTIVE_STEPS=adapter.ema.head_active_updates):
        names, clocks = exact._check_optimizer_mapping(adapter, observed)
    return {
        "checkpoint_sha256": original.sha(path), "bytes": path.stat().st_size,
        "payload_sha256": state_hash(observed), "cpu_roundtrip": "EXACT",
        "MASTER": observed["role_state_sha256"]["MASTER"], "EMA": observed["role_state_sha256"]["EMA"],
        "domains": {key: state_hash(observed[key]) for key in ("ema", "optimizer", "scheduler", "scaler", "rng", "backend")},
        "optimizer_parameter_order_sha256": state_hash(names),
        "optimizer_clock_counts": dict(Counter(clocks.values())),
        "scaler": observed["scaler"], "scheduler_last_epoch": observed["scheduler"]["last_epoch"],
        "ema_updates": observed["ema"]["updates"], "decoder_updates": observed["ema"]["head_active_updates"],
    }


def seal_r1(adapter, bound, row, exact, torch, cursor):
    import os

    step = row["step"]
    candidate = original.post_state(adapter, bound, row, step)
    candidate["batch_index"] = row["batch_index"]
    candidate["cursor"].update(stage_step=step, next_batch_index=cursor.next_index, next_step=step + 1)
    candidate["precision_contract"] = "Proto.cv2 Conv-BN-SiLU FP32 A/N then cast to input dtype"
    path = original.OUT / "UPDATE3572_REPAIRED_STATE.pt"
    with path.open("xb") as fp:
        torch.save(candidate, fp)
        fp.flush()
        os.fsync(fp.fileno())
    evidence = cpu_verify(adapter, exact, torch, path, candidate, step)
    original.publish("R1_PASS_RECEIPT.json", {**evidence, "status": "PASS_R1", "cursor": candidate["cursor"]})
    return evidence


def seal_epoch(adapter, bound, row, exact, torch, run, cursor):
    from tools.exp18.checkpoint import state_hash

    original.require(cursor.next_index == 21 and row["step"] == LAST, "E171 did not close at the sealed boundary")
    expected = original.post_state(adapter, bound, row, LAST)
    expected["schema"] = "PCSS_V04_PILOT_CHECKPOINT_V1"
    expected = {key: value for key, value in expected.items() if key in exact.STATE_KEYS}
    original.require(set(expected) == exact.STATE_KEYS, "Native checkpoint schema differs")
    (original.OUT / "checkpoints").mkdir()
    native_receipt = run.pilot_run.checkpoint(original.OUT, adapter, bound, EPOCH, LAST)
    path = original.OUT / native_receipt["file"]
    evidence = cpu_verify(adapter, exact, torch, path, expected, LAST)
    original.require(evidence["checkpoint_sha256"] == native_receipt["sha256"], "Native file receipt differs")
    evidence.update(status="PASS_E171_CHECKPOINT", native_receipt=native_receipt, epoch=EPOCH, step=LAST,
                    next_epoch=172, next_batch_index=0, next_step=3592, replay_manifest_sha256=cursor.manifest_sha256,
                    parameter_names_unchanged=True, required_continuation_precision="Proto.cv2 local FP32 A/N")
    original.publish("E171_RESUME_RECEIPT.json", evidence)
    return evidence



def tracked_counts(model, torch):
    counts = [(name, tensor) for name, tensor in model.named_buffers() if name.endswith(".num_batches_tracked")]
    return dict(zip((name for name, _ in counts), torch.stack([t for _, t in counts]).tolist(), strict=True))



def finite_tensors(torch, values):
    groups = {}
    for tensor in values:
        if tensor.is_floating_point() and tensor.numel():
            groups.setdefault((tensor.device, tensor.dtype), []).append(tensor.detach())
    with torch.no_grad():
        for tensors in groups.values():
            norms = torch._foreach_norm(tensors, float("inf"))
            original.require(bool(torch.stack(norms).isfinite().all()), "Nonfinite parameter, BN or AdamW tensor")
    return sum(map(len, groups.values()))


def update_once(run, train_model, precision, adapter, packet, expected, step, selected, torch):
    pilot = run.pilot_run
    original_forward = train_model.forward_train
    original_roles = pilot.role_gradients
    evidence = {"step": step, "optimizer_calls": 0, "gradient_observations": 0}
    phase["active_update"] = evidence
    evidence["scaler_before"] = adapter.scaler.state_dict()
    counts_before = tracked_counts(adapter.model, torch)
    decoder_before = adapter.ema.head_active_updates
    precision.begin_step(step)
    evidence["proto_cv2"] = precision.evidence

    def forward(*args, **kwargs):
        record = original_forward(*args, **kwargs)
        active = record["decoder_active"]
        precision.forward_receipt(expect_normal=active)
        original.require(record["n_forward"] == active
                         and record["n_bn_unchanged"] is (True if active else None),
                         "Original N BN buffer check failed")
        if active:
            a, n, statistics = record["feature_a"], record["feature_n"], record["a_statistics"]
            original.require(a.requires_grad and a.grad_fn is not None
                             and not n.requires_grad and n.grad_fn is None and statistics,
                             "A/N grad or frozen BN replay route differs")
            for mean, variance in statistics.values():
                original.require(
                    mean.dtype == variance.dtype == torch.float32 and not mean.requires_grad
                    and not variance.requires_grad and bool(mean.isfinite().all())
                    and bool(variance.isfinite().all()) and bool((variance >= 0).all()),
                    "A current FP32 biased BN statistics invalid",
                )
        evidence["A_BN_statistics_fp32_biased_domains"] = len(record["a_statistics"]) if active else 0
        evidence["N_BN_buffers_bitwise_unchanged"] = record["n_bn_unchanged"]
        evidence["N_graph_absent"] = not record["feature_n"].requires_grad if active else None
        evidence["decoder_active"] = active
        evidence["native_loss_parts"] = {k: float(v.detach()) for k, v in record["native_parts"].items()}
        original.require({"box_loss", "seg_loss", "cls_loss", "dfl_loss"} <= evidence["native_loss_parts"].keys()
                         and all(torch.isfinite(v).all().item() for v in record["native_parts"].values()),
                         "Nonfinite or missing native YOLO loss component")
        return record

    def gradient_norms(model):
        evidence["gradient_observations"] += 1
        if evidence["gradient_observations"] == 1:
            precision.backward_receipt(scale=evidence["scaler_before"]["scale"])
        norms = original_roles(model)
        evidence["last_finite_gradients"] = norms
        return norms

    def adamw_call(*_):
        evidence["optimizer_calls"] += 1

    handle = adapter.optimizer.register_step_post_hook(adamw_call)
    try:
        with patch.object(train_model, "forward_train", forward), patch.object(pilot, "role_gradients", gradient_norms):
            row = pilot.train_step(adapter, packet, step, "pilot_an", selected, expected)
    finally:
        handle.remove()
    evidence["training"] = row
    scaler_after = adapter.scaler.state_dict()
    known_scaler = dict(evidence["scaler_before"])
    known_scaler["_growth_tracker"] += 1
    expected_decoder = decoder_before + int(evidence["decoder_active"])
    counts_after = tracked_counts(adapter.model, torch)
    deltas = Counter(counts_after[k] - v for k, v in counts_before.items())
    clock_counts = Counter()
    optimizer_tensors = []
    parameter_names = dict(adapter.model.named_parameters())
    for name, parameter in parameter_names.items():
        slots = adapter.optimizer.state.get(parameter)
        if not parameter.requires_grad:
            original.require(slots is None, "Unexpected optimizer slot for frozen parameter " + name)
            continue
        expected_clock = expected_decoder if name.startswith("pcss_decoder.") else step
        original.require(slots is not None and int(slots["step"]) == expected_clock,
                         "Unexpected AdamW clock for " + name)
        clock_counts[expected_clock] += 1
        optimizer_tensors.extend(slots.values())
    domains = {
        "master_parameters": list(adapter.model.parameters()), "master_buffers": list(adapter.model.buffers()),
        "ema_parameters": list(adapter.ema.ema.parameters()), "ema_buffers": list(adapter.ema.ema.buffers()),
        "optimizer_tensors": optimizer_tensors,
    }
    evidence["state_validation_counts"] = {k: finite_tensors(torch, vs) for k, vs in domains.items()}
    evidence.update(scaler_after=scaler_after, A_bn_counter_deltas=dict(deltas),
                    adamw_clock_counts=dict(clock_counts), amp_skips=row["amp_skips"])
    original.require(
        evidence["optimizer_calls"] == 1 and evidence["gradient_observations"] == 2
        and row["amp_skips"] == 0
        and scaler_after == known_scaler
        and row["ema_updates"] == adapter.ema.updates == step
        and row["decoder_updates"] == adapter.ema.head_active_updates == expected_decoder
        and deltas == Counter({1: len(counts_before)})
        and all(p.grad is None for p in parameter_names.values()),
        "E171 AdamW/AMP/EMA/Decoder/BN state gate failed",
    )
    return evidence



def main():
    import os

    guard = original.activate_guard()
    import torch
    import torchvision
    import ultralytics
    from tools.exp18.checkpoint import _rng_for_safe_pickle, backend_state, state_hash
    from tools.exp18.common import digest
    from tools.exp18.formal_v2_cache import replay_fingerprint
    from tools.pcss_v04 import continuation_run as run, continuation_packets as cp, continuation_restore as exact
    from tools.pcss_v04 import pilot_packets, train_model
    from tools.pcss_v04.train_packets import _train_index
    from ultralytics.utils.tal import TaskAlignedAssigner

    from precision_patch import ProtoCV2Precision

    files = original.read(original.OUT / "ISOLATED_INPUT_BINDINGS.json")
    original.check_source_inputs(files)
    config = original.read(original.INPUT / "CONFIG.json")
    bound = original.read(original.INPUT / "START.json")["bindings"]
    original.require(
        config["profile"] == run.PROFILE and config["profile"]["lambda"] == 24.0
        and config["profile"]["amp_dtype"] == "float16" and config["code_commit"] == bound["code_commit"]
        and config["source_sha256"] == run._overlay_identity() == bound["source_sha256"]
        and digest(config["profile"]) == bound["config_sha256"]
        and original.sha(original.INPUT / "CONFIG.json") == bound["approval_sha256"],
        "Frozen repair bindings differ",
    )
    for module, route in ((run.pilot_run, "legacy"), (run, "continuation"), (cp, "continuation"),
                          (exact, "continuation"), (train_model, "legacy")):
        original.require(Path(module.__file__).resolve().is_relative_to(original.MODULES / route),
                         "Historical module route differs")

    terminal = original.read(original.INPUT / "HOLD_E171_RECEIPT.json")
    original.require(terminal["status"] == "HOLD_NONFINITE_YOLO"
                     and terminal["failed_update"] == FIRST
                     and terminal["last_executed_step_sha256"] == original.EXPECTED_3571,
                     "Original HOLD journal differs")
    with (original.INPUT / "a_steps.jsonl").open(encoding="utf-8") as stream:
        control = [row for row in map(json.loads, stream) if FIRST <= row["step"] <= LAST]
    original.require([row["step"] for row in control] == list(range(FIRST, LAST + 1)), "Pilot-A identity is incomplete")
    first = control[0]
    original.require(all(terminal["failed_batch"][key] == first[key] for key in
                         ("step", "epoch", "batch_index", "images", "lr", "native_batch_sha256",
                          "matching_sha256", "trace_sha256", "n_replay_sha256")), "R1 historical failed-batch identity differs")
    frozen = cp.reference(170)
    identity = original.read(original.INPUT / "packets/train_identity.json")
    manifest = original.read(original.INPUT / "packets/manifest.json")
    spec = original.read(original.INPUT / "packets/spec.json")
    original.require(digest(frozen) == identity["reference_sha256"] == spec["reference_sha256"]
                     == "cc964d88274131368156a7010dd9dd6abd2531685c70e8dd943d7afe4c57c378"
                     and identity["epoch"] == EPOCH and manifest["epoch"] == 170
                     and len(manifest["packets"]) == len(identity["batches"]) == len(frozen) == 21
                     and spec["bindings"] == cp._packet_bindings(bound), "Sealed E171 reference differs")
    cursor = pilot_packets.PilotCursor(original.INPUT / "packets", manifest, cp._packet_bindings(bound),
                                      [replay_fingerprint(row, pilot_packets.SOURCE_ARM) for row in frozen])
    index = _train_index()
    environment = original.versions(torch, torchvision, ultralytics)
    adapter, seed = restore_source(run, exact, torch, bound)
    cursor.next_index = seed["cursor"]["next_batch_index"]
    sealed_parameter_ids = tuple(id(p) for p in adapter.model.parameters())
    sealed_keys = tuple(adapter.model.state_dict())
    cuda_tal = TaskAlignedAssigner._forward

    def no_cpu_fallback(assigner, scores, *args):
        original.require(scores.is_cuda, "TAL attempted CPU fallback after CUDA OOM")
        return cuda_tal(assigner, scores, *args)

    phase["status"] = "READY_R1"
    original.publish("BEGIN_REPAIR.json", {
        "time": original.stamp(), "source_sha256": STATE_SHA, "environment": environment,
        "backend": seed["backend"], "first_step": FIRST, "last_step": LAST,
        "restored_cursor": seed["cursor"], "epoch_entry_calls": 0, "scheduler_advance_calls": 0,
    })
    last_row = None
    with (original.OUT / "STEPS.jsonl").open("x", encoding="utf-8", newline="\n") as journal, \
         ProtoCV2Precision(adapter.model) as precision, patch.object(TaskAlignedAssigner, "_forward", no_cpu_fallback):
        for reference in control:
            step, position = reference["step"], reference["batch_index"]
            phase.update(status="R1" if step == FIRST else "R2", planned_step=step)
            phase.pop("active_update", None)
            original.require(step not in attempted and len(attempted) == step - FIRST and position == step - 3571,
                             "Repeated or out-of-order repair update")
            rng_before = state_hash(_rng_for_safe_pickle(native=True))
            packet, selected, info = original.gate_packet(run, cursor, index, identity, frozen, reference, position, step)
            original.require(state_hash(_rng_for_safe_pickle(native=True)) == rng_before,
                             "Batch preparation modified the restored RNG")
            original.require(adapter.scheduler.state_dict() == seed["scheduler"]
                             and [group["lr"] for group in adapter.optimizer.param_groups] == LR,
                             "E171 scheduler or LR differs before update")
            original.publish(f"BEGIN_{step}.json", {"time": original.stamp(), "input": info})
            attempted.append(step)
            evidence = update_once(run, train_model, precision, adapter, packet, reference, step, selected, torch)
            del packet
            last_row = evidence["training"]
            original.require(adapter.scheduler.state_dict() == seed["scheduler"]
                             and backend_state() == seed["backend"]
                             and tuple(adapter.model.state_dict()) == sealed_keys
                             and tuple(id(p) for p in adapter.model.parameters()) == sealed_parameter_ids,
                             "Backend, scheduler, native tensor names or optimizer mapping changed")
            evidence["cursor_after"] = cursor.next_index
            evidence["input"] = info
            journal.write(json.dumps(evidence, ensure_ascii=False, allow_nan=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            accepted.append(step)
            if step == FIRST:
                r1 = seal_r1(adapter, bound, last_row, exact, torch, cursor)
                print(f"R1 PASS, checkpoint {r1['checkpoint_sha256']}", flush=True)
            print(f"Accepted Update{step}, loss {last_row['loss']:.9f}, elapsed {last_row['seconds']:.2f}s", flush=True)
    original.require(accepted == list(range(FIRST, LAST + 1)), "E171 did not complete every authorized update")
    result = seal_epoch(adapter, bound, last_row, exact, torch, run, cursor)
    phase.clear()
    phase.update(status="PASS_E171_REPAIR", checkpoint=result["native_receipt"])
    original.publish("EXECUTION_RECEIPT.json", {
        "status": phase["status"], "attempted": attempted, "accepted": accepted, "checkpoint": result["native_receipt"],
        "original_pilot_status": "HOLD", "next_epoch_not_entered": 172, "epoch_entry_calls": 0,
        "scheduler_advance_calls": 0, "VAL": 0, "TEST": 0, "guard_counters": guard.events,
    })


def json_safe(value):
    import math

    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return str(value) if isinstance(value, float) and not math.isfinite(value) else value


if __name__ == "__main__":
    try:
        main()
    except Exception:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        original.publish("HOLD_RECEIPT.json", json_safe({
            "status": "HOLD", "attempted": attempted, "accepted": accepted, "phase": phase,
            "error": error, "original_pilot_status": "HOLD", "VAL": 0, "TEST": 0,
        }))
        sys.exit(1)

