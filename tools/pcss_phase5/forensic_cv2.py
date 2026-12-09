"""Reproduce r2 J0 U1986 and validate the existing local Proto.cv2 precision path."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import traceback
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.pcss_phase2.runtime import PRECISION_SHA, precision_wrapper
from tools.pcss_phase3.run import compare_native, read_reference
from tools.pcss_v04 import pilot_run
from tools.pcss_phase5 import packets, run, runtime
from tools.pcss_phase5.forensic import FiniteTarget, sealed_cursor
from tools.pcss_phase5.model import SEMANTIC_FP32_POLICY, initialize


PRIOR = "/root/p5h200_y26_seed42_20261210_r2"
BASE_EPOCH = 90
FIRST = 1891
TARGET = 1986
ARM = "j0"
HOLD_SHA = "ae2501d8448155cb2daf78466d9f5f0e22b329c7ef220d7a1319908b4ca2b6ff"
CHECKPOINT_SHA = "1eb69a975de2adbeab8cc91ac65b787d85a3ec9c489b4e6c112eb95d86f57592"
MANIFEST_SHA = "a2088e9e8ff9101a24c832d18248e8975540078c9775ab1473e46ad4085cdcf2"
PACKET_SHA = "03129e2212197a42d16076db94a34fc370e8f9b50a7e99cc8dcb7685d07bfc10"
TELEMETRY = {"seconds", "peak_allocated_bytes", "peak_reserved_bytes"}


def observe(torch, tensor):
    value = tensor.detach()
    lower, upper = (float(bound) for bound in torch.aminmax(value))
    result = {"dtype": str(value.dtype), "shape": list(value.shape),
              "finite": math.isfinite(lower) and math.isfinite(upper),
              "min": lower if math.isfinite(lower) else str(lower), "max": upper if math.isfinite(upper) else str(upper)}
    if not result["finite"]:
        result.update(nan=int(torch.isnan(value).sum()), posinf=int(torch.isposinf(value).sum()),
                      neginf=int(torch.isneginf(value).sum()))
    return result


def observe_proto(stack, torch, adapter):
    block = adapter.model.model[-1].proto.cv2
    rows = {}
    active = [False]

    def start(_block, args):
        require(not active[0] and not rows, "Expected one J0 Proto.cv2 call")
        active[0] = True
        rows["input"] = observe(torch, args[0])

    def trace(name):
        def hook(_module, _args, value):
            if active[0]:
                require(name not in rows, f"Duplicate Proto.cv2 {name} invocation")
                rows[name] = observe(torch, value)
        return hook

    def close(_block, _args, value):
        active[0] = False
        if value is not None:
            rows["output"] = observe(torch, value)

    stack.callback(block.register_forward_pre_hook(start).remove)
    # Some native Conv modules share the SiLU instance. The scoped hook observes it only inside this block.
    for name, layer in (("conv", block.conv), ("bn", block.bn), ("silu", block.act)):
        stack.callback(layer.register_forward_hook(trace(name)).remove)
    stack.callback(block.register_forward_hook(close, prepend=True, always_call=True).remove)
    return rows


def side_state(adapter):
    from tools.exp18.checkpoint import _tree, state_hash

    return {"ema": state_hash(_tree(adapter.ema.state_dict(), native=True)),
            "optimizer": state_hash(_tree(adapter.optimizer.state_dict(), native=True)),
            "scheduler": state_hash(adapter.scheduler.state_dict()),
            "scaler": state_hash(adapter.scaler.state_dict()),
            "criterion": runtime.criterion_state(adapter.model, 94)}


def trace_failed_target(torch, adapter, packet, selected, config, hold, owner):
    original_forward = runtime._forward
    progress = {}

    def stop_if_finite(*args, **kwargs):
        original_forward(*args, **kwargs)
        raise FiniteTarget("U1986 was finite before backward under original CV2 AMP")

    try:
        with ExitStack() as trace:
            rows = observe_proto(trace, torch, adapter)
            trace.enter_context(patch.object(runtime, "_forward", stop_if_finite))
            runtime.update(adapter, packet, ARM, config, TARGET, selected, smoke=False, progress=progress)
    except (ValueError, FiniteTarget) as error:
        failure = f"{type(error).__name__}: {error}"
    else:
        raise RuntimeError("Unexpected U1986 baseline optimizer update")
    first = next((name for name, info in rows.items() if not info["finite"]), None)
    result = {"error": failure, "stages": rows, "first_nonfinite": first, "observer": progress.get("proto_cv2")}
    write_json_exclusive(owner / "U1986_BASELINE_TRACE.json", result)
    require((failure, result["observer"]) == (hold["error"], hold["proto_cv2"])
            and tuple(rows) == ("input", "conv", "bn", "silu", "output") and rows["input"]["finite"]
            and not rows["output"]["finite"] and first in ("conv", "bn", "silu")
            and progress.get("adamw_calls", 0) == 0,
            "Original U1986 failed forward or Proto stage evidence did not reproduce")
    return result


def verify_target(adapter, packet, selected, config, hold, owner):
    import torch
    from tools.exp18.checkpoint import _restore_rng, _rng_for_safe_pickle, _tree, backend_state, restore_backend, state_hash
    from tools.pcss_phase5.model import FP32_POLICY

    model = adapter.model
    saved_model = _tree(model.state_dict(), native=True)
    saved_rng = _rng_for_safe_pickle(native=True)
    saved_backend = backend_state()
    original = side_state(adapter)
    master = state_hash(saved_model)

    def parameter_hash():
        return state_hash(_tree(dict(model.named_parameters()), native=True))

    parameters_before = parameter_hash()
    baseline = trace_failed_target(torch, adapter, packet, selected, config, hold, owner)
    require(side_state(adapter) == original and parameters_before == parameter_hash()
            and adapter.ema.updates == TARGET - 1 and all(p.grad is None for p in model.parameters()),
            "Original failed forward mutated optimizer, EMA, criterion or MASTER parameters")
    model.load_state_dict(saved_model, strict=True)
    restore_backend(saved_backend)
    _restore_rng(saved_rng)
    require(state_hash(_tree(model.state_dict(), native=True)) == master
            and state_hash(_rng_for_safe_pickle(native=True)) == state_hash(saved_rng)
            and backend_state() == saved_backend and side_state(adapter) == original,
            "The repaired attempt must start from the exact pre-U1986 train state")

    proto = model.model[-1].proto
    before_bn = {name: int(layer.num_batches_tracked) for name, layer in
                 (("proto_cv2", proto.cv2.bn), ("native_semantic0", proto.semseg[0].bn))}
    require(model._phase5_proto_fp32 is False and config["proto_fp32"] is False,
            "The original target is not on its registered CV2 AMP policy")
    model._phase5_proto_fp32 = True
    adapter.precision = precision_wrapper(model)
    repaired_config = {**config, "proto_fp32": True, "master_proto_cv2": FP32_POLICY}
    progress = {}
    file = owner / "U1986_REPAIRED_TRACE.json"
    try:
        row = runtime.update(adapter, packet, ARM, repaired_config, TARGET, selected, smoke=False, progress=progress)
    except Exception as exc:
        write_json_exclusive(file, {"status": "HOLD", "phase": progress.get("phase"),
                                    "adamw_calls": progress.get("adamw_calls", 0), "proto_cv2": progress.get("proto_cv2"),
                                    "error": f"{type(exc).__name__}: {exc}"})
        raise
    write_json_exclusive(file, {"status": "UPDATED", "step": row})
    recorded = row["proto_cv2"]
    require(len(recorded["cv2_calls"]) == len(recorded["cv3"]) == 1
            and set(recorded["a_backward"]) == {"conv_fp32", "recast"}, "Local wrapper A-only route or full gradients differ")
    call, = recorded["cv2_calls"]
    expected = {"input": "torch.float16", "conv_fp32": "torch.float32", "bn_fp32": "torch.float32",
                "silu_fp32": "torch.float32", "recast": "torch.float16"}
    after_bn = {name: int(layer.num_batches_tracked) for name, layer in
                (("proto_cv2", proto.cv2.bn), ("native_semantic0", proto.semseg[0].bn))}
    require(call["branch"] == "A" and all(call[name]["dtype"] == dtype and call[name]["finite"]
                                        for name, dtype in expected.items())
            and all(record["finite"] for record in recorded["a_backward"].values())
            and recorded["cv3"][0]["output"]["finite"]
            and all(call["input"][key] == value for key, value in baseline["stages"]["input"].items())
            and after_bn == {name: count + 1 for name, count in before_bn.items()},
            "Local wrapper altered the pre-CV2 tensor or missed a finite activation, gradient or single BN update")
    require((row["adamw_calls"], row["amp_skips"], row["ema_updates"], row["decoder_updates"]) == (1, 0, TARGET, 0)
            and all(math.isfinite(row[key]) for key in ("yolo_loss", "loss"))
            and all(math.isfinite(value) for value in row["native_loss_parts"].values())
            and all(row[stage]["proto_cv2"] > 0 for stage in ("preclip", "postclip"))
            and parameters_before != parameter_hash(), "The targeted update did not advance a finite AdamW/EMA step")
    repaired = {"step": TARGET, "precision_wrapper_sha256": PRECISION_SHA,
                "proto_cv2": recorded, "native_loss_parts": row["native_loss_parts"],
                "j0_loss": row["loss"], "amp_scale": row["amp_scale"], "amp_skips": row["amp_skips"],
                "adamw_calls": row["adamw_calls"], "ema_updates": row["ema_updates"],
                "cv2_grad_l2": {key: row[key]["proto_cv2"] for key in ("preclip", "postclip")},
                "bn_clock": {"before": before_bn, "after": after_bn},
                "same_repaired_starting_master_sha256": master,
                "repaired_master_sha256": state_hash(_tree(model.state_dict(), native=True)),
                "repaired_ema_sha256": state_hash(_tree(adapter.ema.ema.state_dict(), native=True)),
                "trace_sha256": sha256(file)}
    return {"baseline": baseline, "repair": repaired}


def replay_prefix(adapter, config, inputs, final_cursor, original, closed_c2, hold, owner):
    comparisons = []
    with (owner / "epochs.jsonl").open("x", encoding="utf-8", newline="\n") as journals:
        for epoch in range(BASE_EPOCH + 1, 96):
            runtime.enter_epoch(adapter, epoch)
            cursor = inputs.open_epoch(epoch - 1) if epoch < 95 else final_cursor
            for ordinal in range(21):
                step = (epoch - 1) * 21 + ordinal + 1
                raw = cursor.next_batch()
                packet, selected = packets.prepared_packet(raw, ARM)
                expected, evidence = closed_c2[step - 1], packet["evidence"]
                require(raw["native"]["step"] == step
                        and evidence["native_batch_sha256"] == expected["native_batch_sha256"]
                        and evidence["replay_trace_sha256"] == expected["trace_sha256"],
                        f"U{step} input differs from the frozen Seed42 replay")
                if step == TARGET:
                    result = verify_target(adapter, packet, selected, config, hold, owner)
                    return comparisons, evidence, result
                row = runtime.update(adapter, packet, ARM, config, step, selected, smoke=False, progress={})
                compare_native(row, expected)
                reference = original[step - 1]
                observed = {key: value for key, value in row.items() if key not in TELEMETRY}
                prior = {key: value for key, value in reference.items() if key not in TELEMETRY}
                if observed != prior:
                    keys = sorted(key for key in observed.keys() | prior.keys() if observed.get(key) != prior.get(key))
                    write_json_exclusive(owner / "PARITY_MISMATCH.json", {"step": step, "differences": {
                        key: {"r2": prior.get(key), "replayed": observed.get(key)} for key in keys}})
                    raise ValueError(f"Exact r2 trajectory parity failed at U{step}: {keys}")
                comparisons.append({"step": step, "row_sha256_without_resource_telemetry": digest(observed),
                                    "native_batch_sha256": row["native_batch_sha256"], "trace_sha256": row["trace_sha256"]})
                print(f"U{step} exact parity", flush=True)
                del raw, packet
            runtime.close_epoch(adapter, epoch)
            summary = {"epoch": epoch, "step": epoch * 21, "replayed_updates": 21, "purpose": "U1986_FORENSIC_PREFIX"}
            pilot_run.append_row(journals, summary)
            inputs.release_committed(cursor, summary)
    raise RuntimeError("Forensic replay did not reach its registered target")


def investigate(prior, work):
    require(prior.as_posix() == PRIOR and run.SOURCE == prior / "source",
            "Run the standalone script with the sealed r2 code on PYTHONPATH")
    require(work.parent == Path("/root") and re.fullmatch(r"p5h200_y26_seed42_[a-z0-9_]+", work.name)
            and not work.exists() and not work.is_symlink(), "Expected a fresh forensic work directory")
    owner = work / "fixtures" / ARM
    owner.mkdir(parents=True, exist_ok=False)
    scratch = pilot_run.set_scratch(owner)
    os.chdir(scratch / "tmp")
    os.environ["PYTHONPATH"] = str(run.SOURCE)
    from ultralytics.utils.tal import TaskAlignedAssigner

    marker, config = run.read_config(prior, formal=True)
    binding = run.binding(prior, marker, config, "formal", ARM)
    prior_arm = prior / "formal" / ARM
    hold_path = prior_arm / "HOLD.json"
    exit_path = prior / "FORMAL_EXIT_j0.json"
    receipt_path = prior_arm / "checkpoints/E090.receipt.json"
    steps_path = prior_arm / "steps.jsonl"
    terminal = pilot_run.json_read(exit_path)
    hold = pilot_run.json_read(hold_path)
    saved = pilot_run.json_read(receipt_path)
    require(sha256(hold_path) == terminal["terminal_sha256"] == HOLD_SHA
            and terminal["status"] == "HOLD" and terminal["terminal_file"] == "HOLD.json"
            and (hold["arm"], hold["stage"], hold["phase"], hold["attempted_step"], hold["last_committed_step"], hold["adamw_calls"])
            == (ARM, "formal", "TRAIN_FORWARD", TARGET, TARGET - 1, 0)
            and (saved["epoch"], saved["step"], saved["sha256"]) == (BASE_EPOCH, FIRST - 1, CHECKPOINT_SHA)
            and config["proto_fp32"] is False and config["semantic_precision"] == SEMANTIC_FP32_POLICY,
            "Registered exact r2 HOLD, E090 or precision policy differs")
    steps_sha = sha256(steps_path)
    original = run.jsonl(steps_path)
    require(len(original) == TARGET - 1 and original[-1]["step"] == TARGET - 1, "Original step ledger contradicts the HOLD")
    _, closed_c2 = read_reference()

    val_root = work / "forbidden_val"
    guard = pilot_run.PilotIO(owner, {"val_metadata": {"val_config": {"path": str(val_root)},
                                "val_config_path": str(val_root / "val.yaml"),
                                "val_metadata_path": str(val_root / "manifest.json")}})
    native_tal = TaskAlignedAssigner._forward

    def require_cuda(instance, scores, *args):
        require(scores.is_cuda, "CUDA OOM: native TAL attempted CPU fallback")
        return native_tal(instance, scores, *args)

    with guard.scope(), patch.object(TaskAlignedAssigner, "_forward", require_cuda):
        final_cursor, manifest_sha = sealed_cursor(prior_arm, binding, 94)
        target_meta = final_cursor.manifest["packets"][(TARGET - 1) % 21]
        require(manifest_sha == MANIFEST_SHA and final_cursor.directory.name == "000094_542c6c49d42e4dce8ebebe1eb8ae4f0b"
                and (target_meta["file"], target_meta["sha256"], target_meta["bytes"]) ==
                ("batch_011.packet", PACKET_SHA, 47459349), "Original E095 target packet identity differs")
        protected = {hold_path: HOLD_SHA, exit_path: sha256(exit_path), steps_path: steps_sha,
                     prior / "CONFIG.json": sha256(prior / "CONFIG.json"), receipt_path: sha256(receipt_path),
                     prior_arm / "checkpoints/E090.pt": CHECKPOINT_SHA,
                     final_cursor.directory / "manifest.json": MANIFEST_SHA,
                     final_cursor.directory / target_meta["file"]: PACKET_SHA}
        inputs = packets.Packets(owner, bindings={"arm_id": ARM, "source_sha256": marker["source_sha256"],
                                                 "scope": "PHASE5_U1986_CV2_FORENSIC"})
        adapter, _ = initialize(ARM, config)
        restored = runtime.restore(prior_arm, adapter, binding, saved)
        print("E090 restored and original E095 target identity sealed", flush=True)
        comparisons, identity, evidence = replay_prefix(adapter, config, inputs, final_cursor, original, closed_c2, hold, owner)
    require([row["step"] for row in comparisons] == list(range(FIRST, TARGET))
            and guard.cpu.events["blocked_TEST"] == guard.train.events["blocked_TEST"] == 0
            and all(sha256(path) == expected for path, expected in protected.items()),
            "The parity sequence, I/O guard or protected r2 files differ")
    baseline_file = owner / "U1986_BASELINE_TRACE.json"
    return {"status": "PASS", "schema": "PCSS_PHASE5_CV2_FORENSIC_V1", "TEST": 0, "VAL": 0,
            "source_r2": prior.as_posix(), "code_commit": marker["code_commit"], "source_sha256": marker["source_sha256"],
            "restored": restored, "target": TARGET, "native_semantic_precision_retained": config["semantic_precision"],
            "committed_prefix": comparisons, "prefix_updates": len(comparisons),
            "native_batch_sha256": identity["native_batch_sha256"], "trace_sha256": identity["replay_trace_sha256"],
            "baseline_trace_sha256": sha256(baseline_file), "native_failure_adamw_calls": 0,
            "verified_original_files": {path.relative_to(prior).as_posix(): expected for path, expected in protected.items()},
            **evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    prior = args.prior.resolve(strict=True)
    work = args.work.absolute()
    fresh = not work.exists()
    try:
        result = investigate(prior, work)
    except Exception as exc:
        if fresh and work.is_dir():
            write_json_exclusive(work / "CV2_FORENSIC_HOLD.json", {"status": "HOLD",
                "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        raise
    write_json_exclusive(work / "CV2_FORENSIC_RESULT.json", result)
    print(json.dumps({"status": result["status"], "target": TARGET, "prefix": result["prefix_updates"],
                      "original_first_nonfinite": result["baseline"]["first_nonfinite"],
                      "repaired_loss": result["repair"]["j0_loss"]}), flush=True)


if __name__ == "__main__":
    main()
