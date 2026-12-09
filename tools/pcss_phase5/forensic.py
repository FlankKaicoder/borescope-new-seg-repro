"""Replay the accepted J0 history and trace r1's observed U2756 failure."""
import argparse
from contextlib import ExitStack
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import re
import traceback
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.pcss_phase3.packets import NativeCursor, native_fingerprint
from tools.pcss_phase3.run import compare_native, read_reference
from tools.pcss_v04 import pilot_run
from tools.pcss_phase5 import packets, run, runtime


TARGET = 2756
BASE_EPOCH = 130
ARM = "j0"
REFERENCE = "/root/p5h200_y26_seed42_20261210"
TELEMETRY = {"seconds", "peak_allocated_bytes", "peak_reserved_bytes"}
SEMANTIC_BLOCK = "model.23.proto.semseg.0"
BASELINE_TRACE = Path("/root/p5h200_y26_seed42_20261210_fu2756r2/fixtures/j0/U2756_TRACE.json")
BASELINE_TRACE_SHA256 = "741e25c11521fb53ab3d74d19a7d9ded4d027f298643ebdfc91d804290642e12"


class FiniteTarget(RuntimeError):
    """Stop before backward or optimizer update if the target is finite."""


def sealed_cursor(owner, binding, epoch):
    cache = owner / "epoch_cache"
    candidates = tuple(cache.glob(f"{epoch:06d}_*"))
    require(len(candidates) == 1, "Expected the single original sealed E132 generation")
    folder, = candidates
    require(folder.resolve(strict=True) == folder and not any(folder.glob("retire_*.json")),
            "Original E132 packet generation is not intact")
    file = folder / "manifest.json"
    manifest = pilot_run.json_read(file)
    commit = pilot_run.json_read(cache / "_commits" / f"{folder.name}.json")
    bound = packets.packet_bindings(binding)
    expected = [native_fingerprint(row["native"], row["traces"]) for row in packets.reference(epoch)]
    require(manifest["epoch"] == epoch and manifest["bindings"] == digest(bound)
            and commit == {"manifest_sha256": digest(manifest)}
            and [entry["content_sha256"] for entry in manifest["packets"]] == expected,
            "Original E132 manifest, commit or accepted TRAIN identity differs")
    return NativeCursor(folder, manifest, bound, expected), sha256(file)


def tensors(torch, value, name=""):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            yield name or "tensor", value.detach()
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from tensors(torch, child, f"{name}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            yield from tensors(torch, child, f"{name}[{index}]")


class Trace:
    def __init__(self, torch):
        self.torch = torch
        self.events = []
        self.native = None

    def stats(self, tensor, *, ranges=False):
        torch = self.torch
        finite = bool(torch.isfinite(tensor).all())
        row = {"dtype": str(tensor.dtype), "shape": list(tensor.shape), "finite": finite}
        if tensor.numel() == 1 and finite:
            row["value"] = float(tensor)
        if not finite:
            row.update(nan=int(torch.isnan(tensor).sum()), posinf=int(torch.isposinf(tensor).sum()),
                       neginf=int(torch.isneginf(tensor).sum()))
        elif ranges and tensor.numel():
            minimum, maximum = torch.aminmax(tensor)
            row.update(min=float(minimum), max=float(maximum))
        return row

    def capture(self, name, inputs, output, *, ranges=False):
        values = {key: self.stats(value, ranges=ranges) for key, value in tensors(self.torch, output)}
        if not values:
            return
        row = {"index": len(self.events), "name": name, "outputs": values}
        if not all(value["finite"] for value in values.values()):
            row["inputs"] = {key: self.stats(value, ranges=True) for key, value in tensors(self.torch, inputs)}
        self.events.append(row)

    def hooks(self, stack, model):
        from ultralytics.utils import loss as native_loss

        for name, module in model.named_modules():
            top = (name.startswith("model.") and name.count(".") == 1) or name == SEMANTIC_BLOCK
            if name and (top or not any(module.children())):
                def hook(_module, args, result, label=name, report_range=top):
                    self.capture("module." + label, args, result, ranges=report_range)
                stack.callback(module.register_forward_hook(hook).remove)

        def wrap(obj, method, name):
            function = getattr(obj, method, None)
            if callable(function):
                def call(*args, **kwargs):
                    result = function(*args, **kwargs)
                    self.capture(name, (args, kwargs), result, ranges=True)
                    return result
                stack.enter_context(patch.object(obj, method, call))

        for path, component in (("o2m", model.criterion.one2many), ("o2o", model.criterion.one2one)):
            for method in ("loss", "get_assigned_targets_and_loss", "bbox_decode",
                           "calculate_segmentation_loss", "single_mask_loss"):
                wrap(component, method, f"criterion.{path}.{method}")
            for method in ("_forward", "get_box_metrics", "iou_calculation"):
                wrap(component.assigner, method, f"criterion.{path}.assigner.{method}")
            for slot in ("bbox_loss", "bce"):
                module = getattr(component, slot, None)
                if isinstance(module, self.torch.nn.Module):
                    def loss_hook(_module, args, result, label=f"criterion.{path}.{slot}"):
                        self.capture(label, args, result, ranges=True)
                    stack.callback(module.register_forward_hook(loss_hook).remove)
        wrap(native_loss, "bbox_iou", "criterion.bbox_iou")


def target_forward(torch, adapter, packet, selected, config, owner, hold):
    from tools.pcss_v04 import integration_cuda

    probe = Trace(torch)
    original_finite = integration_cuda.finite_loss
    original_forward = runtime._forward
    step_progress = {}

    def loss(result):
        probe.native = {"yolo": probe.stats(result["yolo"].detach()),
                        "o2m_o2o": {name: probe.stats(value.detach()) for name, value in result["native_parts"].items()}}
        return original_finite(result)

    def forbid_backward(*args, **kwargs):
        original_forward(*args, **kwargs)
        raise FiniteTarget("U2756 is finite under exact native AMP")

    try:
        with ExitStack() as stack:
            probe.hooks(stack, adapter.model)
            stack.enter_context(patch.object(integration_cuda, "finite_loss", loss))
            stack.enter_context(patch.object(runtime, "_forward", forbid_backward))
            runtime.update(adapter, packet, ARM, config, TARGET, selected, smoke=False, progress=step_progress)
    except (ValueError, FiniteTarget) as error:
        observed = f"{type(error).__name__}: {error}"
    else:
        raise RuntimeError("Target forward unexpectedly reached the optimizer")
    require(adapter.ema.updates == TARGET - 1 and all(p.grad is None for p in adapter.model.parameters()),
            "Target forward must not change optimizer, EMA or gradients")
    bad = [row for row in probe.events if any(not v["finite"] for v in row["outputs"].values())]
    modules = [row for row in bad if row["name"].startswith("module.")]
    trace = {"events": probe.events, "native": probe.native, "first_nonfinite": bad[0] if bad else None,
             "first_nonfinite_module": modules[0] if modules else None, "nonfinite_events": len(bad),
             "error": observed, "proto_cv2": step_progress.get("proto_cv2"), "optimizer_updates_at_target": 0}
    write_json_exclusive(owner / "U2756_TRACE.json", trace)
    require(observed == hold["error"] and probe.native is not None and not probe.native["yolo"]["finite"]
            and step_progress.get("proto_cv2") == hold["proto_cv2"], "R1 U2756 failure or original Proto evidence did not reproduce")
    return {"error": observed, "first_nonfinite": trace["first_nonfinite"], "first_nonfinite_module": trace["first_nonfinite_module"],
            "native": probe.native, "optimizer_updates_at_target": 0, "trace_sha256": sha256(owner / "U2756_TRACE.json")}


def install_candidate(model, source, expected_sha):
    content = source.read_bytes()
    require(source.name == "model.py" and hashlib.sha256(content).hexdigest() == expected_sha,
            "Production precision module differs from the supplied SHA256")
    spec = spec_from_file_location("tools.pcss_phase5.forensic_candidate", source)
    require(spec is not None, "Cannot load the sealed production precision module")
    candidate = module_from_spec(spec)
    exec(compile(content, str(source), "exec"), candidate.__dict__)
    candidate.install_native_semantic_fp32(model)


def repaired_target(torch, adapter, packet, selected, config, owner, hold, repair):
    from tools.exp18.checkpoint import _tree, state_hash

    source, expected_sha, baseline_path = repair
    baseline = pilot_run.json_read(baseline_path)
    require(sha256(baseline_path) == BASELINE_TRACE_SHA256 and baseline["error"] == hold["error"]
            and baseline["first_nonfinite"]["name"] == f"module.{SEMANTIC_BLOCK}.conv"
            and baseline["native"]["yolo"]["finite"] is False, "Native AMP failure trace is unauthenticated")
    before = {"master": state_hash(_tree(adapter.model.state_dict(), native=True)),
              "ema": state_hash(_tree(adapter.ema.ema.state_dict(), native=True))}
    semantic_bn = adapter.model.get_submodule(f"{SEMANTIC_BLOCK}.bn")
    bn_before = int(semantic_bn.num_batches_tracked)
    install_candidate(adapter.model, source, expected_sha)
    progress = {}
    trace = Trace(torch)
    try:
        with ExitStack() as hooks:
            trace.hooks(hooks, adapter.model)
            row = runtime.update(adapter, packet, ARM, config, TARGET, selected, smoke=False, progress=progress)
    except Exception as error:
        write_json_exclusive(owner / "SEMANTIC_REPAIR_TRACE.json",
                             {"status": "HOLD", "events": trace.events, "progress": progress,
                              "error": f"{type(error).__name__}: {error}"})
        raise
    after = {"master": state_hash(_tree(adapter.model.state_dict(), native=True)),
             "ema": state_hash(_tree(adapter.ema.ema.state_dict(), native=True))}
    bn_after = int(semantic_bn.num_batches_tracked)
    trace_file = owner / "SEMANTIC_REPAIR_TRACE.json"
    write_json_exclusive(trace_file, {"events": trace.events, "step": row})
    prefix = f"module.{SEMANTIC_BLOCK}"
    seen = {event["name"]: event["outputs"] for event in trace.events if event["name"].startswith(prefix)}
    require(all(seen[f"{prefix}.{leaf}"]["tensor"]["dtype"] == "torch.float32" for leaf in ("conv", "bn"))
            and all(value["finite"] for event in trace.events for value in event["outputs"].values()),
            "The local FP32 block or a downstream native tensor is nonfinite or has unexpected precision")
    original = baseline["native"]["o2m_o2o"]
    losses = row["native_loss_parts"]
    unchanged = {key: losses[key] for key in original if key.endswith(("box_loss", "cls_loss", "l1_loss", "seg_loss", "_weight"))}
    require(all(original[key]["value"] == value for key, value in unchanged.items())
            and all(row["proto_cv2"][key] == hold["proto_cv2"][key] for key in ("cv2_calls", "cv3"))
            and all(math.isfinite(losses[key]) for key in ("sem_loss", "o2m_sem_loss", "o2o_sem_loss")),
            "The repair changed a nonsemantic forward path or did not resolve the native semantic loss")
    require((row["step"], row["adamw_calls"], row["amp_skips"], row["ema_updates"], row["decoder_updates"])
            == (TARGET, 1, 0, TARGET, 0) and bn_after == bn_before + 1 and all(before[role] != after[role] for role in before)
            and all(math.isfinite(row[stage]["native_semseg"]) and row[stage]["native_semseg"] > 0
                    for stage in ("preclip", "postclip")),
            "Repaired semantic update did not advance one finite AdamW and EMA step")
    return {"status": "PASS", "candidate_model_sha256": expected_sha, "amp_baseline_trace_sha256": BASELINE_TRACE_SHA256,
            "trace_sha256": sha256(trace_file), "isolated_state_sha256_before": before,
            "isolated_state_sha256_after": after, "unchanged_native_components": unchanged,
            "first_conv": seen[f"{prefix}.conv"], "first_bn": seen[f"{prefix}.bn"],
            "after_first_block": seen[prefix], "native_components": losses,
            "first_block_bn_count": {"before": bn_before, "after": bn_after},
            "weighted_loss": row["loss"], "semantic_grad_l2_before_clip": row["preclip"]["native_semseg"],
            "semantic_grad_l2_after_clip": row["postclip"]["native_semseg"],
            "optimizer_updates_at_target": 1, "amp_skips": 0, "ema_updates": row["ema_updates"]}


def replay_prefix(adapter, config, first, second, steps, closed_c2, owner, hold, repair):
    import torch

    cursor = first
    begin = BASE_EPOCH * 21 + 1
    runtime.enter_epoch(adapter, BASE_EPOCH + 1)
    comparisons = []
    for step in range(begin, TARGET + 1):
        if step == begin + 21:
            runtime.close_epoch(adapter, BASE_EPOCH + 1)
            runtime.enter_epoch(adapter, BASE_EPOCH + 2)
            cursor = second
        raw = cursor.next_batch()
        packet, selected = packets.prepared_packet(raw, ARM)
        ref, identity = closed_c2[step - 1], packet["evidence"]
        require(raw["native"]["step"] == step and identity["native_batch_sha256"] == ref["native_batch_sha256"]
                and identity["replay_trace_sha256"] == ref["trace_sha256"],
                f"U{step} raw TRAIN tensor or trace identity differs")
        if step == TARGET:
            if repair is None:
                observation = target_forward(torch, adapter, packet, selected, config, owner, hold)
            else:
                observation = repaired_target(torch, adapter, packet, selected, config, owner, hold, repair)
            return comparisons, identity, observation
        row = runtime.update(adapter, packet, ARM, config, step, selected, smoke=False, progress={})
        compare_native(row, ref)
        ref = steps[step - 1]
        mismatches = {key: {"expected": ref.get(key), "observed": row.get(key)} for key in row.keys() | ref.keys()
                      if key not in TELEMETRY and row.get(key) != ref.get(key)}
        if mismatches:
            write_json_exclusive(owner / "PARITY_MISMATCH.json", {"step": step, "mismatches": mismatches})
            raise ValueError(f"Exact trajectory parity failed at U{step}: {sorted(mismatches)}")
        comparisons.append({"step": step, "native_batch_sha256": row["native_batch_sha256"],
                            "trace_sha256": row["trace_sha256"], "loss": row["yolo_loss"],
                            "row_sha256_without_timing_memory": digest({k: v for k, v in row.items() if k not in TELEMETRY})})
        print(f"U{step} exact parity", flush=True)
        del raw, packet
    raise RuntimeError("The target was not attempted")


def investigate(prior, work, repair=None):
    require(prior.as_posix() == REFERENCE and run.SOURCE == prior / "source",
            "Use the original pinned r1 dependencies via PYTHONPATH and execute this script directly")
    require(work.parent == Path("/root") and re.fullmatch(r"p5h200_y26_seed42_[a-z0-9_]+", work.name)
            and not work.exists() and not work.is_symlink(), "Expected a fresh isolated forensic base")
    owner = work / "fixtures" / ARM
    owner.mkdir(parents=True, exist_ok=False)
    scratch = pilot_run.set_scratch(owner)
    os.chdir(scratch / "tmp")
    os.environ["PYTHONPATH"] = str(run.SOURCE)
    from ultralytics.utils.tal import TaskAlignedAssigner
    from tools.pcss_phase5.model import initialize
    prior_owner = prior / "formal" / ARM
    marker, config = run.read_config(prior, formal=True)
    binding = run.binding(prior, marker, config, "formal", ARM)
    hold_path = prior_owner / "HOLD.json"
    hold = pilot_run.json_read(hold_path)
    require((hold["arm"], hold["phase"], hold["attempted_step"], hold["last_committed_step"], hold["adamw_calls"])
            == (ARM, "TRAIN_FORWARD", TARGET, TARGET - 1, 0) and config["proto_fp32"] is False,
            "Prior failure or original precision policy differs")
    receipt_path = prior_owner / "checkpoints/E130.receipt.json"
    receipt = pilot_run.json_read(receipt_path)
    ledger = prior_owner / "steps.jsonl"
    ledger_sha = sha256(ledger)
    original = {prior / "CONFIG.json": sha256(prior / "CONFIG.json"), hold_path: sha256(hold_path),
                receipt_path: sha256(receipt_path), prior_owner / "checkpoints/E130.pt": receipt["sha256"],
                ledger: ledger_sha}
    source_rows = ledger.read_bytes()
    require(source_rows.endswith(b"\n"), "R1 step ledger is not fully committed")
    historical = [json.loads(row) for row in source_rows.splitlines()]
    require(len(historical) == TARGET - 1 and historical[-1]["step"] == TARGET - 1,
            "R1 ledger end differs from HOLD")
    _, closed_c2 = read_reference()
    val_root = work / "forbidden_val"
    guard = pilot_run.PilotIO(owner, {"val_metadata": {"val_config": {"path": str(val_root)},
                               "val_config_path": str(val_root / "val.yaml"),
                               "val_metadata_path": str(val_root / "manifest.json")}})
    tal = TaskAlignedAssigner._forward

    def require_cuda(instance, scores, *args):
        require(scores.is_cuda, "CUDA OOM: native TAL attempted CPU fallback")
        return tal(instance, scores, *args)

    with guard.scope(), patch.object(TaskAlignedAssigner, "_forward", require_cuda):
        replay = packets.Packets(owner, bindings={"arm_id": ARM, "source_sha256": marker["source_sha256"],
                                                 "scope": "PHASE5_U2756_FORENSIC"})
        first = replay.open_epoch(BASE_EPOCH)
        second, sealed_e132 = sealed_cursor(prior_owner, binding, BASE_EPOCH + 1)
        original[second.directory / "manifest.json"] = sealed_e132
        target = second.manifest["packets"][(TARGET - 1) % 21]
        original[second.directory / target["file"]] = target["sha256"]
        print("E131 rebuilt and E132 identity sealed", flush=True)
        adapter, _ = initialize(ARM, config)
        restored = runtime.restore(prior_owner, adapter, binding, receipt)
        comparisons, identity, observation = replay_prefix(adapter, config, first, second,
                                                            historical, closed_c2, owner, hold, repair)
    require(guard.train.events["blocked_TEST"] == guard.cpu.events["blocked_TEST"] == 0 and len(comparisons) == 25
            and all(sha256(path) == expected for path, expected in original.items()),
            "Original evidence or the access/parity guard changed")
    return {"status": "REPRODUCED", "TEST": 0, "source_r1": prior.as_posix(), "source_sha256": marker["source_sha256"],
            "original_hold_sha256": sha256(hold_path), "original_steps_sha256": ledger_sha,
            "original_files_rehashed": {path.relative_to(prior).as_posix(): expected for path, expected in original.items()},
            "original_e132_manifest_sha256": sealed_e132, "restored": restored, "committed_step_parity": comparisons,
            "target": TARGET, "target_native_batch_sha256": identity["native_batch_sha256"],
            "target_trace_sha256": identity["replay_trace_sha256"], **observation}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--verify-semantic-fp32", action="store_true")
    cli.add_argument("--repair-source", type=Path)
    cli.add_argument("--repair-sha256")
    cli.add_argument("--baseline-trace", type=Path, default=BASELINE_TRACE)
    args = cli.parse_args()
    prior = args.prior.resolve(strict=True)
    work = args.work.absolute()
    originally_fresh = not work.exists()
    repair = None
    if args.verify_semantic_fp32:
        if not args.repair_source or not re.fullmatch(r"[a-f0-9]{64}", args.repair_sha256 or ""):
            cli.error("--verify-semantic-fp32 requires --repair-source and the exact --repair-sha256")
        repair = (args.repair_source.resolve(strict=True), args.repair_sha256, args.baseline_trace.resolve(strict=True))
    elif args.repair_source or args.repair_sha256:
        cli.error("--repair-source and --repair-sha256 require --verify-semantic-fp32")
    try:
        result = investigate(prior, work, repair)
    except Exception as error:
        if originally_fresh and work.is_dir():
            write_json_exclusive(work / "FORENSIC_HOLD.json", {"status": "HOLD",
                "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        raise
    filename = "SEMANTIC_REPAIR_RESULT.json" if repair else "FORENSIC_RESULT.json"
    write_json_exclusive(work / filename, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
