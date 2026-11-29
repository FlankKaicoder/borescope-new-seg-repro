"""Run one bounded, synthetic CUDA smoke of the PCSS v0.4 candidate.

The caller must supply frozen TRAIN exposure weights and an isolated output
directory. No dataset, optimizer, evaluator, pretrained weights, or checkpoint
is used. Both ROI sizes are exercised as engineering candidates.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import time

import torch
from torch.nn import functional as F
import torchvision
import ultralytics

from tools.pcss_v04.core import (
    PCSSDecoder,
    bn_buffers_bitwise_equal,
    bn_snapshot,
    build_model,
    decode_roi,
    weighted_instance_loss,
)


CLASSES = ("Background", "Burn", "Crack", "Dent", "Material missing", "Tears", "corrosion")
ROI_SIZES = (16, 28)
SEED = 4029


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, message, **kwargs):
    try:
        torch.testing.assert_close(actual, expected, **kwargs)
    except AssertionError as error:
        raise AssertionError(f"{message}\n{error}") from error


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_snapshot():
    fields = "index,name,memory.total,memory.used,memory.free,utilization.gpu,driver_version"
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    return subprocess.check_output(command, text=True).strip().splitlines()


def memory():
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def timed(operation):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def amp():
    return torch.autocast("cuda", dtype=torch.float16, cache_enabled=False)


def finite_scalar(tensor, label):
    require(tensor.ndim == 0 and bool(torch.isfinite(tensor)), f"{label} must be finite and scalar")
    return float(tensor.detach().item())


def gradient_report(gradients, label, require_nonzero=True):
    tensors = [gradient.detach() for gradient in gradients if gradient is not None]
    require(tensors, f"{label} has no gradient tensors")
    require(all(bool(torch.isfinite(gradient).all()) for gradient in tensors), f"{label} has nonfinite gradients")
    squared = sum(float(gradient.float().square().sum(dtype=torch.float64)) for gradient in tensors)
    maximum = max(float(gradient.abs().max()) for gradient in tensors)
    if require_nonzero:
        require(maximum > 0.0, f"{label} has no nonzero gradient")
    return {"gradient_tensors": len(tensors), "l2_norm": squared ** 0.5, "max_abs": maximum}


def class_weights(path, device):
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(tuple(payload["decoder_classes"]) == CLASSES, "Frozen decoder class order differs")
    weight_map = payload["weights_by_class"]
    require(set(weight_map) == set(CLASSES[1:]), "Expected the six exposure-derived class weights")
    vector = [0.0, *(float(weight_map[name]) for name in CLASSES[1:])]
    require(vector == [float(weight) for weight in payload["weights_by_decoder_index"]], "Weight vector differs from named weights")
    weights = torch.tensor(vector, device=device, dtype=torch.float32)
    require(bool(torch.isfinite(weights).all()) and bool((weights[1:] > 0).all()), "Invalid exposure weights")
    expected_weight = sum(float(payload["p_by_class"][name]) * weight_map[name] for name in CLASSES[1:])
    require(abs(expected_weight - 1.0) < 1e-12, "Exposure-weighted expectation differs from one")
    return weights, {"sha256": sha256(path), "decoder_classes": list(CLASSES), "weights_by_decoder_index": vector,
                     "total_train_pair_exposures": payload["total_paired_exposures"], "expected_weight": expected_weight}


def fixtures(device):
    """Two seeded normalized images plus synthetic local changes and six ROIs."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    a = torch.rand((2, 3, 640, 640), generator=generator)
    n = (a * .78 + .08).clone()
    n[0, 0, 83:171, 70:167] *= .41
    n[1, 2, 425:540, 440:594] = 1 - n[1, 2, 425:540, 440:594]
    boxes = torch.tensor(
        [[0, 45.5, 63.5, 199.5, 192.0], [0, 320, 142, 394, 245], [0, 80, 413, 200, 505],
         [1, 33, 87, 110, 198], [1, 165, 222, 487, 323], [1, 429, 412, 630, 590]],
        device=device, dtype=torch.float32,
    )
    foreground = torch.arange(1, 7, device=device)
    return a.to(device).requires_grad_(), n.to(device).requires_grad_(), boxes, foreground


def roi_target(foreground, size):
    target = torch.zeros((len(foreground), size, size), device=foreground.device, dtype=torch.long)
    target[:, size // 4:size * 3 // 4, size // 3:size * 2 // 3] = foreground[:, None, None]
    target[:, :2] = -100
    target[:, :, 0] = -100
    return target


def reference_terms(logits, target, foreground):
    """Independent explicit valid-pixel CE and one foreground-class Dice."""
    mask = target != -100
    pixels = logits.permute(1, 2, 0)[mask].float()
    labels = target[mask]
    ce = F.cross_entropy(pixels, labels)
    target_foreground = (labels == foreground).float()
    if not bool(target_foreground.any()):
        return ce, ce.new_zeros(())
    predicted_foreground = pixels.softmax(dim=-1)[:, foreground]
    numerator = 2 * (predicted_foreground * target_foreground).sum()
    denominator = predicted_foreground.sum() + target_foreground.sum()
    return ce, (denominator - numerator) / denominator


def loss_checks(device, frozen_weights):
    """Check masking, count reduction, and empty inputs with exact fixtures."""
    labels = torch.tensor([[[1, -100], [0, 1]], [[0, -100], [0, 0]],
                           [[2, 2], [0, 0]], [[-100, -100], [-100, -100]]], device=device)
    foreground = torch.tensor([1, 6, 2, 3], device=device)
    per_row_weights = frozen_weights[foreground]
    valid_pairs = torch.tensor([True, True, False, True], device=device)
    logits = torch.linspace(-2.5, 2.5, 4 * 7 * 2 * 2, device=device, dtype=torch.float32).reshape(4, 7, 2, 2)
    logits = logits.half().requires_grad_()
    with amp():
        observed = weighted_instance_loss(logits, labels, foreground, per_row_weights, valid_pairs)
    ref_ce, ref_dice = zip(*(reference_terms(logits[i], labels[i], int(foreground[i])) for i in range(2)))
    expected_ce = (torch.stack(ref_ce) * per_row_weights[:2]).sum() / 2
    expected_dice = (torch.stack(ref_dice) * per_row_weights[:2]).sum() / 2
    require(int(observed["valid_instances"]) == 2, "Pair mask / all-ignore filtering differs")
    close(observed["ce"], expected_ce, "CE applies weights once and uses count denominator", rtol=1e-5, atol=1e-5)
    close(observed["dice"], expected_dice, "Dice applies weights once and uses count denominator", rtol=1e-5, atol=1e-5)
    close(observed["loss"], expected_ce + expected_dice, "Total loss identity", rtol=1e-5, atol=1e-5)
    changed = logits.detach().clone()
    changed[labels[:, None].expand_as(changed) == -100] = 11
    changed[:, 1][labels == -100] = -24
    with amp():
        changed_result = weighted_instance_loss(changed, labels, foreground, per_row_weights, valid_pairs)
    for term in ("ce", "dice", "loss"):
        close(observed[term], changed_result[term], f"ignored logits do not affect {term}", rtol=0, atol=0)
    joined_grad, = torch.autograd.grad(observed["loss"], logits)
    masked_grad = joined_grad[labels[:, None].expand_as(joined_grad) == -100]
    require(not bool(masked_grad.any()), "Ignore pixels received gradients")
    require(not bool(joined_grad[2:].any()), "Inactive or all-ignore rows received gradients")
    with amp():
        background = weighted_instance_loss(logits[1:2], labels[1:2], foreground[1:2], per_row_weights[1:2])
        empty_pool = weighted_instance_loss(logits[:0], labels[:0], foreground[:0], per_row_weights[:0])
        empty_pairs = weighted_instance_loss(logits, labels, foreground, per_row_weights, torch.zeros_like(valid_pairs))
        all_ignore = weighted_instance_loss(logits[3:], labels[3:], foreground[3:], per_row_weights[3:])
    require(int(background["valid_instances"]) == 1, "Background-only valid pair must participate in CE")
    require(finite_scalar(background["ce"], "background CE") > 0, "Background CE must be nonzero")
    require(finite_scalar(background["dice"], "background Dice") == 0.0, "Missing current foreground must have zero Dice")
    for name, result in (("empty_pool", empty_pool), ("empty_pairs", empty_pairs), ("all_ignore", all_ignore)):
        require(int(result["valid_instances"]) == 0, f"{name} counted a valid pair")
        require(all(finite_scalar(result[k], name) == 0.0 for k in ("ce", "dice", "loss")), f"{name} loss must be zero")
        g, = torch.autograd.grad(result["loss"], logits, retain_graph=True)
        require(not bool(g.any()), f"{name} produced nonzero gradients")
    return {"weighted_ce": float(observed["ce"].detach()), "weighted_dice": float(observed["dice"].detach()),
            "reference_weighted_ce": float(expected_ce.detach()), "reference_weighted_dice": float(expected_dice.detach()),
            "valid_count": 2, "valid_weight_sum": float(per_row_weights[:2].sum()), "background_only_ce": float(background["ce"].detach()),
            "background_only_dice": 0.0, "all_ignore_loss": 0.0, "empty_roi_loss": 0.0, "empty_pair_batch_loss": 0.0,
            "ignored_logits_invariant_both_terms": True, "ignored_and_inactive_gradients_zero": True}


def model_smoke(device, weights):
    setup_ms = {}
    model, setup_ms["model_build_and_device_ms"] = timed(lambda: build_model().to(device).train())
    decoder = PCSSDecoder().to(device).train()
    decoder_a = deepcopy(decoder)
    decoder_param_count = sum(p.numel() for p in decoder.parameters())
    require(decoder_param_count == sum(p.numel() for p in decoder_a.parameters()), "Decoder parameter count differs")
    require(all(torch.equal(x, y) for x, y in zip(decoder.state_dict().values(), decoder_a.state_dict().values())),
            "A-only and PCSS decoders did not start identically")
    a, n, boxes, foreground = fixtures(device)
    observations = {"A": [], "N": []}
    context = {"path": "A"}
    cv2_stats = {}
    hook_handles = []

    monitored = {"p3": model.model[model.p3_index], "proto.cv1": model.proto.cv1,
                 "proto.upsample": model.proto.upsample, "proto.cv2": model.proto.cv2,
                 "proto.cv3": model.proto.cv3, "segment": model.model[-1]}

    def mark(name):
        def hook(module, _args, output):
            parameters = list(module.parameters())
            observations[context["path"]].append({
                "module": name, "grad_enabled": torch.is_grad_enabled(),
                "first_parameter_ptr": parameters[0].data_ptr() if parameters else None,
                "output_requires_grad": output.requires_grad if torch.is_tensor(output) else None,
            })
        return hook

    def inspect_cv2_bn(_module, args, output):
        x = args[0].detach().float()
        with torch.autocast("cuda", enabled=False):
            if context["path"] == "A":
                variance, mean = torch.var_mean(x, dim=(0, 2, 3), correction=0)
                cv2_stats.update({"variance": variance, "mean": mean})
                return
            bn = model.proto.cv2.bn
            reference = F.batch_norm(x, cv2_stats["mean"], cv2_stats["variance"], bn.weight.detach(),
                                     bn.bias.detach(), training=False, momentum=0.0, eps=bn.eps).to(output.dtype)
        close(output, reference, "N Proto.cv2 BN uses current A FP32 biased statistics", rtol=0, atol=0)
        cv2_stats["n_reference_verified"] = True

    for name, module in monitored.items():
        hook_handles.append(module.register_forward_hook(mark(name)))
    hook_handles.append(model.proto.cv2.bn.register_forward_hook(inspect_cv2_bn))
    before = bn_snapshot(model)
    torch.cuda.reset_peak_memory_stats()
    try:
        with amp():
            (feature_a, stats), setup_ms["full_A_training_forward_ms"] = timed(lambda: model.forward_a(a))
            after_a = bn_snapshot(model)
            context["path"] = "N"
            feature_n, setup_ms["prefix_N_no_grad_forward_ms"] = timed(lambda: model.forward_n(n, stats))
            after_n = bn_snapshot(model)
    finally:
        for handle in hook_handles:
            handle.remove()
    require(tuple(feature_a.shape) == tuple(feature_n.shape) == (2, 64, 160, 160), "Proto.cv2 feature shape differs")
    require(feature_a.dtype == feature_n.dtype == torch.float16, "CUDA feature AMP dtype differs")
    require(feature_a.requires_grad and not feature_n.requires_grad and feature_n.grad_fn is None, "Invalid A/N grad path")
    require(bool(torch.isfinite(feature_a).all() and torch.isfinite(feature_n).all()), "Feature contains NaN or Inf")
    require(len(stats) > 0 and all(x.dtype == torch.float32 and not x.requires_grad and bool(torch.isfinite(x).all())
                                  for pair in stats.values() for x in pair), "A replay statistics were not finite detached FP32")
    close(stats["model.23.proto.cv2.bn"][0], cv2_stats["mean"], "Captured A Proto.cv2 mean", rtol=0, atol=0)
    close(stats["model.23.proto.cv2.bn"][1], cv2_stats["variance"], "Captured A Proto.cv2 biased variance", rtol=0, atol=0)
    require(bn_buffers_bitwise_equal(after_a, after_n), "N modified BN buffers")
    require(before.keys() == after_a.keys(), "BN snapshot keys changed")
    delta = [int((after_a[key] - before[key]).item()) for key in before if key.endswith("num_batches_tracked")]
    require(delta and all(value == 1 for value in delta), "A did not update all BN training counts exactly once")
    require(any(not torch.equal(before[key], after_a[key]) for key in before if key.endswith("running_mean")), "A running means did not update")
    require(any(not torch.equal(before[key], after_a[key]) for key in before if key.endswith("running_var")), "A running variances did not update")
    require(cv2_stats.get("n_reference_verified"), "No independent N Proto.cv2 BN reference check ran")
    trace_a = [record["module"] for record in observations["A"]]
    trace_n = [record["module"] for record in observations["N"]]
    require(trace_a == ["p3", "proto.cv1", "proto.upsample", "proto.cv2", "proto.cv3", "segment"], "A full route differs")
    require(trace_n == ["p3", "proto.cv1", "proto.upsample", "proto.cv2"], "N did not stop exactly at Proto.cv2")
    for record_a, record_n in zip(observations["A"], observations["N"]):
        require(record_a["grad_enabled"] and not record_n["grad_enabled"], "N path must execute under no_grad")
        require(record_a["first_parameter_ptr"] == record_n["first_parameter_ptr"], "A/N did not reuse weights")

    feature_a.retain_grad()
    per_size = []
    per_instance_weights = weights[foreground]
    graph_peak_before_heads = memory()
    for size in ROI_SIZES:
        model.zero_grad(set_to_none=True)
        decoder.zero_grad(set_to_none=True)
        feature_a.grad = None
        a.grad = None
        target = roi_target(foreground, size)
        inputs = {}
        hook_pcss = decoder.register_forward_pre_hook(lambda _module, args: inputs.update(pcss=args[0].detach()))
        hook_a = decoder_a.register_forward_pre_hook(lambda _module, args: inputs.update(a_only=args[0].detach()))
        try:
            with amp():
                logits, decoder_ms = timed(lambda: decode_roi(decoder, feature_a, boxes, size, feature_n=feature_n))
                result, loss_ms = timed(lambda: weighted_instance_loss(logits, target, foreground, per_instance_weights))
                # A-only uses the same A tensor and equal-parameter decoder; it has no N tensor.
                with torch.no_grad():
                    logits_a, a_only_decode_ms = timed(lambda: decode_roi(decoder_a, feature_a, boxes, size))
                    result_a = weighted_instance_loss(logits_a, target, foreground, per_instance_weights)
        finally:
            hook_pcss.remove()
            hook_a.remove()
        with torch.no_grad():
            align_args = dict(output_size=size, spatial_scale=.25, sampling_ratio=2, aligned=True)
            expected_pcss = torchvision.ops.roi_align(feature_a.float() - feature_n.float(), boxes, **align_args)
            expected_a = torchvision.ops.roi_align(feature_a.float(), boxes, **align_args)
            close(inputs["pcss"], expected_pcss, "PCSS decoder input follows F_A - F_N path", rtol=0, atol=0)
            close(inputs["a_only"], expected_a, "A-only decoder input follows F_A path", rtol=0, atol=0)
            del expected_pcss, expected_a
        require(tuple(logits.shape) == tuple(logits_a.shape) == (6, 7, size, size), "Decoder outputs wrong class/ROI shape")
        require(logits.dtype == logits_a.dtype == torch.float16, "Decoder AMP dtype differs")
        require(bool(torch.isfinite(logits).all() and torch.isfinite(logits_a).all()), "Decoder produced nonfinite logits")
        require(int(result["valid_instances"]) == int(result_a["valid_instances"]) == 6, "Active ROI count differs")
        _, backward_ms = timed(lambda: result["loss"].backward(retain_graph=(size != ROI_SIZES[-1])))
        require(n.grad is None, "Gradient leaked to N input")
        require(all(p.grad is None for p in decoder_a.parameters()), "A-only control unexpectedly participated in PCSS backward")
        backbone = [p.grad for name, p in model.named_parameters() if name.startswith("model.") and int(name.split(".")[1]) <= 10]
        neck = [p.grad for name, p in model.named_parameters() if name.startswith("model.") and 11 <= int(name.split(".")[1]) <= 22]
        grad = {
            "A_Input": gradient_report([a.grad], "A input"),
            "A_Proto_cv2_feature": gradient_report([feature_a.grad], "A Proto.cv2 feature"),
            "Shared_Proto_cv2": gradient_report([p.grad for p in model.proto.cv2.parameters()], "Proto.cv2"),
            "Shared_Neck": gradient_report(neck, "shared Neck"),
            "Shared_Backbone": gradient_report(backbone, "shared Backbone"),
            "PCSS_Decoder": gradient_report([p.grad for p in decoder.parameters()], "PCSS decoder"),
            "N_input_gradient_is_none": n.grad is None,
        }
        per_size.append({
            "roi_size": size, "pcss_amp_logits_dtype": str(logits.dtype), "logits_shape": list(logits.shape),
            "valid_instances": int(result["valid_instances"]), "pcss_loss": finite_scalar(result["loss"], "PCSS loss"),
            "pcss_ce": finite_scalar(result["ce"], "PCSS CE"), "pcss_dice": finite_scalar(result["dice"], "PCSS Dice"),
            "a_only_loss": finite_scalar(result_a["loss"], "A-only loss"),
            "pcss_decoder_ms": decoder_ms, "loss_ms": loss_ms, "a_only_decoder_ms": a_only_decode_ms,
            "pcss_backward_ms": backward_ms, "decoder_input_paths_match_roi_align_reference": True,
            "gradients": grad, "memory": memory(),
        })
    for name, p in model.named_parameters():
        if p.grad is not None:
            require(bool(torch.isfinite(p.grad).all()), f"Nonfinite grad {name}")
    require(bn_buffers_bitwise_equal(after_a, bn_snapshot(model)), "Post-A BN state changed by decoder/backward")
    # Parameter addresses prove sharing during the run. Omit machine-dependent addresses from the receipt.
    for rows in observations.values():
        for row in rows:
            del row["first_parameter_ptr"]
    return {
        "synthetic_A_shape": list(a.shape), "synthetic_N_shape": list(n.shape),
        "proto_cv2_shape": list(feature_a.shape), "feature_dtype": str(feature_a.dtype), "p3_index": model.p3_index,
        "bn_buffers_count": len(before), "bn_module_counters_count": len(delta),
        "replayed_bn_count": len(stats),
        "A_updates_every_bn_counter_by_one": True, "N_bn_running_stats_and_counters_bitwise_unchanged": True,
        "N_cv2_matches_independent_FP32_biased_A_bn_reference": True,
        "A_N_reuse_identical_parameter_storage": True, "A_N_route": observations,
        "pcss_decoder_parameters": decoder_param_count, "a_only_decoder_parameters": decoder_param_count,
        "A_only_starts_with_equal_decoder_values": True,
        "timing_ms": setup_ms, "graph_before_decoder_memory": graph_peak_before_heads,
        "roi_size_trials": per_size, "final_memory": memory(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output_json.exists(), "Smoke result already exists")
    start = time.perf_counter()
    device = torch.device("cuda:0")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "One visible CUDA device required")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu_before = gpu_snapshot()
    properties = torch.cuda.get_device_properties(device)
    weights, weight_metadata = class_weights(args.weights_json, device)
    print(json.dumps({"phase": "new_smoke_start", "gpu": gpu_before, "weight_input": weight_metadata}), flush=True)
    edge_cases, checks_ms = timed(lambda: loss_checks(device, weights))
    print(json.dumps({"phase": "loss_checks_pass", "elapsed_ms": checks_ms, "results": edge_cases}), flush=True)
    model = model_smoke(device, weights)
    script = Path(__file__).resolve()
    summary = {
        "schema": "PCSS_V04_MINIMAL_CUDA_SMOKE_V1", "status": "PASS", "seed": SEED,
        "provenance": {"smoke_cuda.py": sha256(script), "core.py": sha256(script.with_name("core.py")),
                       "weights_json": weight_metadata, "ultralytics_path": str(Path(ultralytics.__file__).resolve())},
        "environment": {"gpu_name": properties.name, "gpu_total_memory_bytes": properties.total_memory,
                        "gpu_compute_capability": [properties.major, properties.minor], "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda,
                        "ultralytics": ultralytics.__version__, "nvidia_smi_before": gpu_before,
                        "nvidia_smi_after": gpu_snapshot(), "shape_only_random_model": True},
        "execution_counts": {"actual_A_forward": 1, "actual_N_forward": 1, "pcss_model_backwards": 2,
                             "optimizer_steps": 0, "training_epochs": 0, "VAL": 0, "TEST": 0,
                             "checkpoint_loads": 0, "dataset_image_reads": 0, "historical_validation_repeats": 0},
        "weight_definition": "one per-instance exposure weight applied to CE and Dice; mean over active non-all-ignore pairs",
        "loss_checks": edge_cases, "loss_checks_ms": checks_ms, "model_smoke": model,
        "elapsed_seconds_excluding_import": time.perf_counter() - start,
    }
    with args.output_json.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"phase": "smoke_pass", "elapsed_s": summary["elapsed_seconds_excluding_import"],
                      "peak_allocated_bytes": model["final_memory"]["peak_allocated_bytes"],
                      "peak_reserved_bytes": model["final_memory"]["peak_reserved_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
