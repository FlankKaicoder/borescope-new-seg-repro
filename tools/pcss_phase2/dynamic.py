"""Current-batch Proto.cv2 gradient-norm limit for the C4 training arm."""

from contextlib import contextmanager, nullcontext
import math
from time import perf_counter

import torch

from tools.exp18.common import require
from tools.pcss_v04.core import bn_buffers_bitwise_equal, bn_snapshot

LAMBDA_CAP = 24.0
EPSILON = 1e-12
SMOKE_JOINT_REL_TOL = 0.01
SMOKE_JOINT_ABS_TOL = 1e-7


def lambda_for_norms(yolo_l2, pcss_l2):
    """Compute the detached weight and report the realized local strength ratio."""
    require(all(math.isfinite(x) and x >= 0. for x in (yolo_l2, pcss_l2)),
            "C4 requires finite nonnegative gradient norms")
    weight = min(LAMBDA_CAP, yolo_l2 / (pcss_l2 + EPSILON))
    weighted_l2 = weight * pcss_l2
    return {
        "active": True,
        "lambda_eff": weight,
        "triggered": weight < LAMBDA_CAP,
        "epsilon": EPSILON,
        "lambda_cap": LAMBDA_CAP,
        "yolo_grad_l2": yolo_l2,
        "pcss_grad_l2": pcss_l2,
        "weighted_pcss_grad_l2": weighted_l2,
        "raw_pcss_over_yolo": pcss_l2 / yolo_l2 if yolo_l2 else None,
        "weighted_pcss_over_yolo": weighted_l2 / yolo_l2 if yolo_l2 else None,
    }


def dynamic_vjp_context():
    """Scope retained-graph ROIAlign to the two VJPs and actual joint backward."""
    from torch._functorch import config

    return config.patch(donated_buffer=False)


@contextmanager
def _isolated_precision_hooks(precision):
    # The historical hooks close over this dictionary during the native A pass.
    # Keep that object and free it for recording the actual joint backward.
    record = precision.evidence["a_backward"]
    saved = dict(record)
    require(not saved, "C4 VJPs must precede the actual joint backward")
    try:
        yield record
    finally:
        record.clear()
        record.update(saved)


def _proto_parameters(model):
    params = tuple(model.model[-1].proto.cv2.parameters())
    require(params and all(p.requires_grad and p.dtype == torch.float32 for p in params),
            "C4 requires the original trainable FP32 MASTER Proto.cv2 parameters")
    return params


def _gradient_l2(values):
    maximum = values.abs().amax()
    require(bool(torch.isfinite(maximum)), "Nonfinite C4 unscaled Proto.cv2 gradient")
    if bool(maximum == 0):
        return 0.0
    # Keep sub-epsilon FP32 values and avoid squaring a large unscaled component.
    norm = float(torch.linalg.vector_norm(values / maximum) * maximum)
    require(math.isfinite(norm), "Nonfinite C4 Proto.cv2 gradient L2")
    return norm


def _component_norm(loss, params, scaler, amp_scale, *, keep_vector):
    require(loss.ndim == 0 and bool(torch.isfinite(loss.detach())), "Nonfinite or nonscalar C4 component loss")
    scaled = scaler.scale(loss)
    require(bool(torch.isfinite(scaled.detach())), "Nonfinite scaled C4 component loss")
    gradients = torch.autograd.grad(scaled, params, retain_graph=True, allow_unused=False)
    values = torch.cat([grad.detach().reshape(-1).float() / amp_scale for grad in gradients])
    return _gradient_l2(values), values if keep_vector else None


def _inactive():
    return {
        "active": False,
        "lambda_eff": 0.0,
        "triggered": False,
        "epsilon": EPSILON,
        "lambda_cap": LAMBDA_CAP,
        "yolo_grad_l2": None,
        "pcss_grad_l2": None,
        "weighted_pcss_grad_l2": None,
        "raw_pcss_over_yolo": None,
        "weighted_pcss_over_yolo": None,
        "amp_scale": None,
        "vjp_count": 0,
        "vjp_seconds": 0.0,
        "cuda_allocated_before_vjp": None,
        "cuda_reserved_before_vjp": None,
        "cuda_peak_allocated_before_vjp": None,
        "cuda_peak_reserved_before_vjp": None,
        "cuda_vjp_peak_allocated": None,
        "cuda_vjp_peak_reserved": None,
        "cuda_vjp_extra_allocated": 0,
        "cuda_vjp_extra_reserved": 0,
        "vjp_bn_bitwise_unchanged": None,
    }


def dynamic_joint_loss(model, forward, scaler, *, precision=None, verify=None):
    """Return the C4 loss and receipt from the caller's existing TRAIN graph.

    The caller owns the one native joint backward and optimizer update.
    Report and merge the saved forward peaks into the caller's whole-step
    peaks because CUDA allocator peak markers are restarted for this sample.
    """
    require(verify is None or not verify, "C4 smoke verification mapping must be empty before the step")
    if not forward["decoder_active"]:
        return forward["main"], _inactive()

    require(torch.is_grad_enabled() and model.training, "C4 requires the native TRAIN autograd graph")
    require(all(param.grad is None for param in model.parameters()), "C4 expected an untouched .grad before VJPs")
    params = _proto_parameters(model)
    amp_scale = float(scaler.get_scale())
    require(math.isfinite(amp_scale) and amp_scale > 0., "Invalid current C4 AMP scale")
    yolo, pcss = forward["yolo"], forward["auxiliary"]["pcss"]["loss"]
    require(yolo.device == pcss.device == params[0].device, "C4 loss devices differ")
    bn_before = bn_snapshot(model)
    pending = _isolated_precision_hooks(precision) if precision is not None else nullcontext()
    device = yolo.device
    cuda = device.type == "cuda"
    metrics = {key: value for key, value in _inactive().items() if key.startswith("cuda_")}
    if cuda:
        torch.cuda.synchronize(device)
        metrics.update(cuda_allocated_before_vjp=torch.cuda.memory_allocated(device),
                       cuda_reserved_before_vjp=torch.cuda.memory_reserved(device),
                       cuda_peak_allocated_before_vjp=torch.cuda.max_memory_allocated(device),
                       cuda_peak_reserved_before_vjp=torch.cuda.max_memory_reserved(device))
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with pending as record:
        yolo_l2, yolo_vector = _component_norm(yolo, params, scaler, amp_scale, keep_vector=verify is not None)
        if record is not None:
            require(set(record) == {"conv_fp32", "recast"}, "C4 YOLO VJP missed the repaired Proto.cv2 path")
            record.clear()
        pcss_l2, pcss_vector = _component_norm(pcss, params, scaler, amp_scale, keep_vector=verify is not None)
        if record is not None:
            require(set(record) == {"conv_fp32", "recast"}, "C4 PCSS VJP missed the repaired Proto.cv2 path")
    if cuda:
        torch.cuda.synchronize(device)
        metrics.update(cuda_vjp_peak_allocated=torch.cuda.max_memory_allocated(device),
                       cuda_vjp_peak_reserved=torch.cuda.max_memory_reserved(device))
        metrics.update(cuda_vjp_extra_allocated=metrics["cuda_vjp_peak_allocated"] - metrics["cuda_allocated_before_vjp"],
                       cuda_vjp_extra_reserved=metrics["cuda_vjp_peak_reserved"] - metrics["cuda_reserved_before_vjp"])
    elapsed = perf_counter() - start
    require(amp_scale == float(scaler.get_scale()) and all(param.grad is None for param in model.parameters()),
            "C4 VJPs changed AMP scale or parameter .grad")
    require(bn_buffers_bitwise_equal(bn_before, bn_snapshot(model)), "C4 VJPs changed the native BN buffers")
    decision = lambda_for_norms(yolo_l2, pcss_l2)
    loss = forward["main"] + decision["lambda_eff"] * pcss
    require(bool(torch.isfinite(loss.detach())), "Nonfinite C4 joint loss")
    if verify is not None:
        verify.update(yolo=yolo_vector, pcss=pcss_vector, decision=decision)
    return loss, {**decision, **metrics, "amp_scale": amp_scale, "vjp_count": 2,
                  "vjp_seconds": elapsed, "vjp_bn_bitwise_unchanged": True}



def verify_unscaled_joint_proto(model, verify):
    """Smoke-only audit after the real joint unscale and before Clip10."""
    if not verify:
        return None
    yolo, pcss, decision = verify["yolo"], verify["pcss"], verify["decision"]
    verify.clear()
    params = _proto_parameters(model)
    require(all(p.grad is not None and p.grad.dtype == torch.float32 for p in params),
            "Missing unscaled FP32 C4 joint Proto.cv2 gradient")
    actual = torch.cat([p.grad.detach().reshape(-1) for p in params])
    expected = yolo + decision["lambda_eff"] * pcss
    require(actual.shape == expected.shape, "C4 component and joint Proto.cv2 coordinates differ")
    error = _gradient_l2(actual - expected)
    actual_l2, expected_l2 = _gradient_l2(actual), _gradient_l2(expected)
    sum_l2 = decision["yolo_grad_l2"] + decision["weighted_pcss_grad_l2"]
    tolerance = SMOKE_JOINT_ABS_TOL + SMOKE_JOINT_REL_TOL * sum_l2
    require(error <= tolerance,
            f"C4 joint Proto.cv2 gradient exceeds AMP rounding tolerance: L2 error {error}, bound {tolerance}")
    return {
        "scope": "unscaled joint Proto.cv2 before Clip10",
        "actual_l2": actual_l2,
        "component_sum_l2": expected_l2,
        "absolute_l2_error": error,
        "relative_l2_error": error / expected_l2 if expected_l2 > EPSILON else None,
        "relative_l2_error_over_component_strength": error / sum_l2 if sum_l2 > EPSILON else None,
        "absolute_tolerance": SMOKE_JOINT_ABS_TOL,
        "relative_tolerance_over_component_strength": SMOKE_JOINT_REL_TOL,
        "realized_error_tolerance": tolerance,
    }
