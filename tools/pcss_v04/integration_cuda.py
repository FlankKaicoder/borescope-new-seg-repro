"""Bounded PCSS TRAIN integration measurements. This module has no epoch loop."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import torch
from torch._functorch import config as functorch_config
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
from ultralytics.utils.tal import TaskAlignedAssigner
from ultralytics.utils.torch_utils import init_seeds

from tools.exp15.regions import add_projection
from tools.exp18.checkpoint import state_hash
from tools.exp18.data import AUGMENTATION, CLASSES, require, sha256
from tools.exp18.lambda_profile import J1_ROOT, STATES
from tools.exp18.native_adapter import COCO_SHA256
from tools.exp18.schedule import point

from .core import bn_buffers_bitwise_equal, bn_snapshot, weighted_instance_loss
from .train_model import attach_pcss, forward_train

SEED = 42
TENSOR_DOMAINS = {
    "backbone": tuple(f"model.{i}." for i in range(11)),
    "neck": tuple(f"model.{i}." for i in range(11, 17)),
    "proto_cv2": ("model.23.proto.cv2.",),
    "neck16": ("model.16.",),
}
WEIGHTS_SHA = "81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe"
ARMS = {"PCSS-Aonly": "a_only", "PCSS-Pair": "pcss"}


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def memory():
    free, total = torch.cuda.mem_get_info()
    return {"free_bytes": free, "total_bytes": total, "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def timed(action):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    value = action()
    torch.cuda.synchronize()
    return value, {"ms": (time.perf_counter() - t0) * 1000, **memory()}


def tensor_tree_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: tensor_tree_cpu(item) for key, item in value.items()}
    return value


def weights_from_file(path):
    require(sha256(path) == WEIGHTS_SHA, "Frozen PCSS weights file differs")
    weights = json.loads(path.read_text(encoding="utf-8"))["weights_by_decoder_index"]
    require(len(weights) == 7 and weights[0] == 0 and all(w > 0 for w in weights[1:]),
            "Unexpected decoder weight mapping")
    return torch.tensor(weights, dtype=torch.float32, device="cuda")


def optimizer_for(model):
    # AdamW is explicit: the upstream builder needs no trainer state in this branch.
    optimizer = BaseTrainer.build_optimizer(None, model, name="AdamW", lr=.01, momentum=.937,
                                            decay=.0005, iterations=4200)
    require([g["param_group"] for g in optimizer.param_groups] == ["weight", "bn", "bias"],
            "Native AdamW groups changed")
    return optimizer


def optimizer_signature(model, optimizer, *, native_only=False):
    names = {id(value): name for name, value in model.named_parameters()}
    return [{
        **{key: value for key, value in group.items() if key != "params"},
        "params": [names[id(p)] for p in group["params"]
                   if not native_only or not names[id(p)].startswith("pcss_decoder.")],
    } for group in optimizer.param_groups]


def create_model(coco):
    require(sha256(coco) == COCO_SHA256, "Pinned local COCO initialization bytes differ")
    init_seeds(SEED, deterministic=True)
    source, _ = load_checkpoint(str(coco))
    require(len(source.names) == 80, "Expected frozen 80-class COCO initialization")
    model = SegmentationModel(deepcopy(source.yaml), nc=7, ch=3, verbose=False)
    model.names = dict(enumerate(CLASSES))
    model.load(source)
    model.args = get_cfg(overrides={"task": "segment", "model": str(coco),
        "data": "EXP18_FROZEN_TRAIN_ONLY", "device": "0", "seed": SEED, "epochs": 200, "batch": 32,
        "nbs": 32, "imgsz": 640, "workers": 2, "optimizer": "AdamW", "lr0": .01, "lrf": .01,
        "momentum": .937, "weight_decay": .0005, "cos_lr": False, "warmup_epochs": 3.,
        "warmup_bias_lr": .1, "warmup_momentum": .8, "amp": True, "deterministic": True,
        "compile": False, "patience": 0, "val": False, "plots": False, "save": False,
        "resume": False, "cache": False, "fraction": 1., "single_cls": False,
        "overlap_mask": True, "mask_ratio": 4, **AUGMENTATION})
    add_projection(model)
    for name, value in model.named_parameters():
        if value.is_floating_point():
            value.requires_grad_(".dfl" not in name)
    model.cuda().train()
    native_optimizer = optimizer_for(model)
    native_signature = optimizer_signature(model, native_optimizer)
    del native_optimizer
    decoder = attach_pcss(model, decoder_seed=SEED)
    decoder.to("cuda")
    optimizer = optimizer_for(model)
    signature = optimizer_signature(model, optimizer, native_only=True)
    require(signature == native_signature, "Attaching PCSS changed native J1 parameter groups/settings")
    all_groups = optimizer_signature(model, optimizer)
    return model, optimizer, {
        "native_optimizer_preserved": True,
        "native_optimizer_signature_sha256": state_hash(native_signature),
        "groups": [{**g, "parameter_tensors": len(g["params"]), "decoder": [
            name for name in g["params"] if name.startswith("pcss_decoder.")]} for g in all_groups],
        "decoder_parameters": sum(p.numel() for p in decoder.parameters()),
        "decoder_seed": SEED, "class_names": list(CLASSES), "augmentation": AUGMENTATION,
        "training_cfg": {name: getattr(model.args, name) for name in (
            "model", "task", "imgsz", "batch", "nbs", "epochs", "amp", "optimizer", "lr0", "lrf",
            "weight_decay", "warmup_epochs", "warmup_bias_lr", "warmup_momentum", "deterministic",
            "box", "cls", "dfl", "overlap_mask", "mask_ratio", "channels_last", "cls_pw")},
        "yolo_plus_supcon": "native YOLO + 8 * native J1 P3 SupCon", "train_scope": "fixed TRAIN Batch32",
    }


def historical_master(spec):
    state, position, filename, digest, master_digest = spec
    path = Path(J1_ROOT) / filename
    require(sha256(path) == digest, f"Pinned J1 MASTER input changed: {state}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    require(data["effective_updates"] == position and data["model_state_sha256"] == master_digest,
            f"Wrong J1 MASTER input: {state}")
    return data["state"], {"state": state, "state_position": position, "file": filename, "file_sha256": digest,
                           "published_master_sha256": master_digest,
                           "source": "EXP15 J1 MASTER weights, projection and BN only"}


def calibration_states(model, coco):
    fresh = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
             if not name.startswith("pcss_decoder.")}
    yield fresh, {"state": "fresh", "state_position": 0, "file": coco.name,
                  "file_sha256": COCO_SHA256, "source": "fresh seed42 COCO initialization and native J1 projection"}
    del fresh
    for spec in STATES[1:3]:
        yield historical_master(spec)


def move(value):
    if isinstance(value, torch.Tensor):
        return value.to("cuda")
    if isinstance(value, dict):
        return {key: move(item) for key, item in value.items()}
    return value


def for_cuda(packet, *, empty=False):
    batch = move(packet["native_batch"])
    require(tuple(batch["img"].shape) == (32, 3, 640, 640) and batch["img"].dtype == torch.uint8,
            "Expected an unchanged native uint8 TRAIN Batch32")
    batch["img"] = batch["img"].float() / 255.
    auxiliary = move(packet["auxiliary"])
    normal = auxiliary["normal_images"]
    if normal is not None and normal.dtype == torch.uint8:
        auxiliary["normal_images"] = normal.float() / 255.
    target = auxiliary["target"]
    require(target.shape[1:] == (16, 16) and (len(target) == 0) == empty,
            "Fixed TRAIN packet pair activity or 16x16 geometry differs")
    return batch, packet["regions"], auxiliary


def scaled_vjp(loss, inputs, scaler, *, retain_graph=False):
    value = scaler.scale(loss)
    gradients = torch.autograd.grad(value, inputs, retain_graph=retain_graph, allow_unused=True)
    # J1 H200 uses a fixed initial scale of 1. Retain the explicit unscale in receipts.
    return tuple(g.detach().float() / scaler.get_scale() if g is not None else None for g in gradients)


def domain_metrics(names, main, aux):
    metrics = {}
    for domain, prefixes in TENSOR_DOMAINS.items():
        sums = [0., 0., 0.]
        active = [0, 0]
        for name, base, extra in zip(names, main, aux, strict=True):
            if not name.startswith(prefixes):
                continue
            base = None if base is None else base.double().flatten()
            extra = None if extra is None else extra.double().flatten()
            if base is not None:
                sums[0] += float(torch.dot(base, base))
                active[0] += 1
            if extra is not None:
                sums[1] += float(torch.dot(extra, extra))
                active[1] += 1
            if base is not None and extra is not None:
                sums[2] += float(torch.dot(base, extra))
        main_norm, aux_norm = math.sqrt(sums[0]), math.sqrt(sums[1])
        require(all(math.isfinite(s) for s in sums), f"Nonfinite {domain} gradient")
        cosine = None if main_norm * aux_norm == 0 else max(-1., min(1., sums[2] / (main_norm * aux_norm)))
        metrics[domain] = {"main_norm": main_norm, "aux_norm": aux_norm, "cosine": cosine,
                           "main_tensors": active[0], "aux_tensors": active[1]}
    return metrics


def finite_loss(result):
    for name in ("yolo", "supcon", "main"):
        require(bool(torch.isfinite(result[name]).all()), "Nonfinite J1 " + name)
    native_parts = result["native_parts"]
    require(native_parts and all(bool(torch.isfinite(value)) for value in native_parts.values()),
            "Nonfinite native YOLO component")
    for aux in result["auxiliary"].values():
        for name in ("loss", "ce", "dice"):
            require(bool(torch.isfinite(aux[name])), "Nonfinite PCSS " + name)


def norm_of(value):
    require(value is not None, "Expected an active gradient")
    norm = float(value.double().norm())
    require(math.isfinite(norm) and norm > 0, "Nonfinite or zero expected active gradient")
    return norm


def run_case(model, packet, weights, state, decoder_digest):
    require(all(p.grad is None for p in model.parameters()), "Case inherited a gradient")
    batch, regions, auxiliary = for_cuda(packet)
    normal_input = auxiliary["normal_images"].requires_grad_(True)
    decoder = model.pcss_decoder
    require(state_hash(tensor_tree_cpu(decoder.state_dict())) == decoder_digest, "Decoder initialization differs")
    scaler = torch.amp.GradScaler("cuda", init_scale=1.)
    target_modules = tuple((n, p) for n, p in model.named_parameters()
                           if p.requires_grad and (n.startswith("pcss_decoder.") or any(
                               n.startswith(prefixes) for prefixes in TENSOR_DOMAINS.values())))
    names, inputs = zip(*target_modules, strict=True)
    bn_before = bn_snapshot(model)
    torch.cuda.reset_peak_memory_stats()

    def forward():
        with torch.autocast("cuda", dtype=torch.float16):
            return forward_train(model, batch, regions, arm="paired", auxiliary=auxiliary,
                                 class_weights=weights, output_size=(16, 16))

    result, forward_time = timed(forward)
    finite_loss(result)
    feature_a, feature_n = result["feature_a"], result["feature_n"]
    require(result["decoder_active"] and result["n_forward"] and result["n_bn_unchanged"],
            "Missing active PCSS or N changed native BN")
    require(tuple(feature_a.shape) == (32, 64, 160, 160) and feature_a.dtype == torch.float16
            and feature_n.dtype == torch.float16 and tuple(feature_n.shape[1:]) == (64, 160, 160)
            and feature_n.shape[0] == len(auxiliary["normal_images"])
            and feature_a.requires_grad and not feature_n.requires_grad and feature_n.grad_fn is None,
            "Proto.cv2 shape, AMP dtype or N stop gradient differs")
    bn_after = bn_snapshot(model)
    counters = [name for name in bn_before if name.endswith(".num_batches_tracked")]
    require(counters and len(bn_before) == len(bn_after) == 3 * len(counters)
            and all(int(bn_after[name] - bn_before[name]) == 1 for name in counters),
            "A did not update each native BN exactly once")
    statistics = result["a_statistics"]
    require(statistics and all(
        mean.dtype == var.dtype == torch.float32 and not mean.requires_grad and not var.requires_grad
        and bool(torch.isfinite(mean).all()) and bool(torch.isfinite(var).all()) and bool((var >= 0).all())
        for mean, var in statistics.values()), "N replay statistics differ from finite detached FP32 A statistics")
    base, timing_j = timed(lambda: scaled_vjp(result["main"], inputs, scaler, retain_graph=True))
    per_arm, losses, timing, decoder_gradient, activations = {}, {}, {}, {}, {}
    for arm, key in ARMS.items():
        loss = result["auxiliary"][key]
        keep = key == "a_only"
        all_gradients, timing[arm] = timed(
            lambda: scaled_vjp(loss["loss"], (*inputs, feature_a), scaler, retain_graph=keep))
        aux, a_grad = all_gradients[:-1], all_gradients[-1]
        per_arm[arm] = domain_metrics(names, base, aux)
        for domain in ("backbone", "neck", "neck16", "proto_cv2"):
            require(per_arm[arm][domain]["aux_norm"] > 0, f"PCSS gradient did not reach {domain}")
        gradients = {name: grad for name, grad in zip(names, aux, strict=True) if name.startswith("pcss_decoder.")}
        activations[arm] = {"proto_cv2_l2": norm_of(a_grad), "decoder_l2": {
            name: norm_of(grad) for name, grad in gradients.items()}}
        losses[arm] = {key: float(loss[key].detach()) for key in ("loss", "ce", "dice")}
        losses[arm]["valid_instances"] = int(loss["valid_instances"])
        if not keep:
            decoder_gradient = {name: grad.cpu() for name, grad in gradients.items()}
        del all_gradients, aux, a_grad, gradients

    require(bn_buffers_bitwise_equal(bn_after, bn_snapshot(model)), "Backward mutated native BN buffers")
    require(all(p.grad is None for p in model.parameters()), "VJP wrote master parameter gradients")
    require(normal_input.grad is None, "N input received a gradient")
    require(state_hash(tensor_tree_cpu(decoder.state_dict())) == decoder_digest, "VJP mutated Decoder")
    evidence = packet["evidence"]
    receipt = {
        **state, "case_id": f"{state['state']}_{evidence['step']}", "batch_id": str(evidence["step"]),
        "batch_sha256": evidence["native_batch_sha256"], "amp": "float16", "gradient_scale": scaler.get_scale(),
        "decoder_initial_sha256": decoder_digest, "metrics": per_arm, "losses": losses,
        "main_losses": {key: float(result[key].detach()) for key in ("yolo", "supcon", "main")},
        "native_parts": {name: float(value.detach()) for name, value in result["native_parts"].items()},
        "feature_a_shape": list(feature_a.shape), "feature_n_shape": list(feature_n.shape),
        "n_has_grad_fn": feature_n.grad_fn is not None, "n_requires_grad": feature_n.requires_grad,
        "n_input_gradient_sentinel_is_none": True,
        "a_bn_modules_updated_once": len(counters), "n_bn_buffer_count": len(bn_after),
        "n_replayed_fp32_bn_modules": len(statistics), "n_variance_correction": 0,
        "n_bn_bitwise_unchanged": result["n_bn_unchanged"], "backward_bn_bitwise_unchanged": True,
        "gradient_receipt": activations, "times_memory": {"forward": forward_time, "main_vjp": timing_j, **timing},
        "packet_evidence": evidence,
    }
    return receipt, decoder_gradient


def loss_contract(weights):
    # Verify ignore in both parts of Dice, one weight application, and an empty foreground.
    logits = torch.zeros((3, 7, 2, 2), dtype=torch.float32, device="cuda", requires_grad=True)
    classes = torch.tensor([1, 3, 2], device="cuda")
    target = torch.tensor([[[1, 0], [-100, -100]], [[0, 0], [-100, -100]],
                           [[-100, -100], [-100, -100]]], device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        evaluated = weighted_instance_loss(logits, target, classes, weights[classes])
    expected_ce = math.log(7.) * float(weights[1] + weights[3]) / 2.
    expected_dice = (1. - (2. / 7.) / (1. + 2. / 7.)) * float(weights[1]) / 2.
    require(int(evaluated["valid_instances"]) == 2
            and math.isclose(float(evaluated["ce"].detach()), expected_ce, rel_tol=1e-6)
            and math.isclose(float(evaluated["dice"].detach()), expected_dice, rel_tol=1e-6),
            "PCSS CE/Dice weighting differs")
    grad, = torch.autograd.grad(evaluated["loss"], logits)
    ignored_gradient = grad.masked_select(target[:, None].eq(-100))
    require(bool(torch.isfinite(grad).all()) and not bool(ignored_gradient.any())
            and evaluated["loss"].dtype == torch.float32, "Ignore produced gradient or FP32 reduction changed")
    return {"two_valid_instances": True, "empty_foreground_only_ce": True, "all_ignore_excluded": True,
            "ignore_gradient_exact_zero": True, "ce": expected_ce, "dice": expected_dice}


def state_for_optimizer(params, optimizer):
    return {name: {"parameter": p.detach().cpu().clone(),
                   "optimizer_state": tensor_tree_cpu(optimizer.state.get(p, {}))}
            for name, p in params.items()}


def empty_adamw(model, optimizer, packet, weights, gradients):
    batch, regions, empty = for_cuda(packet, empty=True)
    named = dict(model.named_parameters())
    decoder = {name: p for name, p in named.items() if name.startswith("pcss_decoder.")}
    require(not optimizer.state and set(decoder) == set(gradients), "Empty probe needs fresh optimizer with all decoder grads")
    scaler = torch.amp.GradScaler("cuda", init_scale=1.)
    step_events = []
    hook = optimizer.register_step_post_hook(lambda *_: step_events.append(len(optimizer.state)))
    scheduled = point(packet["evidence"]["step"])
    for group, lr, decay in zip(optimizer.param_groups, scheduled["lr"], scheduled["weight_decay"], strict=True):
        require(list(group["betas"]) == scheduled["betas"] and group["weight_decay"] == decay
                and group["eps"] == 1e-8, "Native AdamW schedule/group settings differ")
        group["lr"] = lr
    try:
        init = state_for_optimizer(decoder, optimizer)
        # Seed real (nonzero) AdamW moments with the measured PCSS VJP. No shared parameter is stepped here.
        for name, parameter in decoder.items():
            parameter.grad = gradients[name].to(parameter.device)
        torch.nn.utils.clip_grad_norm_(decoder.values(), 10., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before = state_for_optimizer(decoder, optimizer)
        require(all(state["optimizer_state"] for state in before.values()) and state_hash(init) != state_hash(before),
                "PCSS moment-priming step did not execute")
        require(set(optimizer.state.keys()) == set(decoder.values()), "Moment priming touched native J1 state")
        decoder_calls = []
        decoder_hook = model.pcss_decoder.register_forward_hook(lambda *_: decoder_calls.append(True))
        native_parameter = named["model.0.conv.weight"]
        native_before = native_parameter.detach().cpu().clone()
        try:
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", dtype=torch.float16):
                result, forward_time = timed(lambda: forward_train(model, batch, regions, arm="paired",
                                                    auxiliary=empty, class_weights=weights))
            finite_loss(result)
            require(not result["decoder_active"] and not result["n_forward"] and not decoder_calls
                    and all(float(result["auxiliary"][name]["loss"]) == 0. for name in ARMS.values()),
                    "Empty pairs executed an auxiliary update")
            _, backward_time = timed(lambda: scaler.scale(result["main"]).backward())
            require(all(p.grad is None for p in decoder.values()), "Empty pair left a Decoder gradient tensor")
            unscaled = []
            def native_step():
                scaler.unscale_(optimizer)
                unscaled.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            _, update_time = timed(native_step)
        finally:
            decoder_hook.remove()
        after = state_for_optimizer(decoder, optimizer)
        before_sha, after_sha = state_hash(before), state_hash(after)
        require(before_sha == after_sha, "Real empty pair changed Decoder parameter/state bytes")
        require(len(step_events) == 2 and not torch.equal(native_before, native_parameter.detach().cpu())
                and int(optimizer.state[native_parameter]["step"]) == 1,
                "Empty probe did not execute an actual native J1 AMP update")
        return {"batch_step": packet["evidence"]["step"], "images": 32, "pairing": "archived real TRAIN empty-pair batch",
                "packet_evidence": packet["evidence"],
                "decoder_calls": len(decoder_calls), "n_forward": result["n_forward"], "decoder_all_grad_none": True,
                "empty_auxiliary_losses": {arm: 0. for arm in ARMS},
                "decoder_tensors": len(decoder), "adamw_state_before_sha256": before_sha,
                "adamw_state_after_sha256": after_sha, "adamw_state_and_parameters_bitwise_equal": True,
                "decoder_adamw_steps": {name: int(value["optimizer_state"]["step"]) for name, value in before.items()},
                "native_parameter_advanced": True, "native_preclip_norm": unscaled[0],
                "optimizer_steps": {"decoder_moments_fixture": 1, "empty_pair_J1_only": 1},
                "native_schedule_point": scheduled, "times_memory": {"forward": forward_time,
                    "backward": backward_time, "optimizer": update_time}}
    finally:
        hook.remove()


def main():
    from .train_packets import load_packet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, action="append", required=True)
    parser.add_argument("--empty-packet", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(1 <= len(set(args.packet)) == len(args.packet) <= 3, "Provide up to three distinct, fixed Batch32 packets")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    observed = []
    try:
        require(torch.__version__ == "2.8.0+cu128" and ultralytics.__version__ == "8.4.117"
                and torch.cuda.device_count() == 1, "Pinned single-CUDA native runtime differs")
        require(not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,
                "CUDA TF32 switches differ from the native J1 AMP settings")
        torch.set_num_threads(2)
        weights = weights_from_file(args.weights)
        model, optimizer, native = create_model(args.coco)
        decoder_initial = tensor_tree_cpu(model.pcss_decoder.state_dict())
        decoder_digest = state_hash(decoder_initial)
        runtime = {"torch": torch.__version__, "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(), "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                   "cudnn_tf32": torch.backends.cudnn.allow_tf32, "amp_dtype": "float16", "amp_scale": 1.,
                   "calibration_roi_align_donated_buffers": False,
                   "created": datetime.now().astimezone().isoformat(), "initial_memory": memory()}
        write_json(args.output / "native_contract.json", {**native, "runtime": runtime})
        independent = loss_contract(weights)
        counts = {"A": 0, "N": 0, "VJP": 0, "optimizer_steps": 0, "VAL": 0, "TEST": 0}
        tal_forward = TaskAlignedAssigner._forward
        cuda_tal_calls = []

        def cuda_tal(assigner, scores, *rest):
            require(scores.is_cuda, "Native TAL attempted CPU fallback")
            cuda_tal_calls.append(True)
            return tal_forward(assigner, scores, *rest)

        with patch.object(TaskAlignedAssigner, "_forward", cuda_tal):
            for master, state in calibration_states(model, args.coco):
                for packet_path in args.packet:
                    packet = load_packet(packet_path)
                    missing, extra = model.load_state_dict(master, strict=False)
                    require(set(missing) == {"pcss_decoder." + name for name in decoder_initial} and not extra,
                            "Historical J1 MASTER does not fit exact native graph")
                    counts["A"] += 1
                    counts["N"] += 1
                    counts["VJP"] += 3
                    # Deterministic CUDA ROIAlign compiles its backward. Paired VJPs retain
                    # the same A graph, so that backward may not donate its saved buffers.
                    with functorch_config.patch(donated_buffer=False):
                        row, decoder_gradient = run_case(model, packet, weights, state, decoder_digest)
                    require(not optimizer.state, "Calibration unexpectedly populated optimizer")
                    observed.append(row)
                    write_json(args.output / f"{row['case_id']}.json", row)
                    print(row["case_id"], row["losses"], row["times_memory"], flush=True)
                    del packet
            write_json(args.output / "lambda_raw.json", {"split": "TRAIN", "execution_counts": counts.copy(),
                                                         "cases": observed})
            packet = load_packet(args.empty_packet)
            empty = empty_adamw(model, optimizer, packet, weights, decoder_gradient)
            counts["A"] += 1
            counts["optimizer_steps"] = 2
        write_json(args.output / "integration.json", {"status": "INTEGRATION_CUDA_PASS_AWAITING_AUDIT",
            "runtime": runtime, "case_count": len(observed), "training_epochs": 0, "execution_counts": counts,
            "cuda_tal_calls": len(cuda_tal_calls), "loss_contract": independent, "empty_adamw": empty,
            "wall_seconds_after_imports": time.perf_counter() - started, "lambda_frozen": None})
    except Exception:
        write_json(args.output / "hold.json", {"status": "HOLD", "completed_cases": [row["case_id"] for row in observed],
                   "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
