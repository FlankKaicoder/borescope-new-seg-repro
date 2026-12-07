"""One H200 training update for the five authorized Phase 2 arms."""

from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import math
import time
import warnings

from tools.exp18.common import require, sha256
from tools.exp18.schedule import point
from tools.pcss_v04 import pilot_run

ROOT = Path(__file__).resolve().parents[2]
PRECISION_FILE = ROOT / ("results/pcss_v04/an_proto_cv2_fp32_e200_20261206/src/precision_patch.py")
PRECISION_SHA = "9fef55f13b1f7c7e1a9c6e09b844b065124cdce298b39bdb627c852ec4510f4c"
DECODER_PREFIXES = ("pcss_decoder.", "pcss_p3_decoder.")


def precision_wrapper(model):
    require(sha256(PRECISION_FILE) == PRECISION_SHA, "Audited Proto.cv2 precision source differs")
    spec = spec_from_file_location("phase2_historical_precision_patch", PRECISION_FILE)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ProtoCV2Precision(model)


def initialize(arm, config):
    import torch
    import torchvision
    import ultralytics
    from ultralytics.utils.torch_utils import ModelEMA

    from tools.exp18.checkpoint import _tree, state_hash
    from tools.exp18.native_adapter import INITIAL_NATIVE, INITIAL_PROJECTION, _legacy_state_hash
    from tools.exp18.optimizer import HeadAwareEMA
    from tools.pcss_v04.integration_cuda import optimizer_for, weights_from_file
    from tools.pcss_v04.lambda_audit_cuda import build_j1

    require((torch.__version__, torchvision.__version__, ultralytics.__version__, torch.version.cuda)
            == ("2.8.0+cu128", "0.23.0+cu128", "8.4.117", "12.8") and torch.cuda.device_count() == 1,
            "The pinned single-CUDA native environment differs")
    require(torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3080 Ti"
            and not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,
            "The pinned training GPU or TF32 policy differs")
    torch.set_num_threads(2)
    coco, weights = Path(config["coco_path"]), Path(config["class_weights_path"])
    require(sha256(coco) == config["coco_sha256"] and sha256(weights) == config["class_weights_sha256"],
            "Frozen COCO or class-weight identity differs")
    model = build_j1(coco)
    if arm == "c0":
        del model.pcss_decoder
    if arm == "c3":
        from .multiscale import attach_multiscale
        attach_multiscale(model, decoder_seed=config["decoder_seed"])

    native = {key: value for key, value in model.state_dict().items()
              if not key.startswith(("region_projection.", *DECODER_PREFIXES))}
    projection = {name: p for name, p in model.named_parameters() if name.startswith("region_projection.")}
    ids = {"initial_native_sha256": _legacy_state_hash(native),
           "initial_projection_sha256": _legacy_state_hash(projection),
           "coco_sha256": config["coco_sha256"], "initial_decoder_sha256": None, "initial_decoder_p3_sha256": None}
    require(ids["initial_native_sha256"] == INITIAL_NATIVE and ids["initial_projection_sha256"] == INITIAL_PROJECTION,
            "Fresh COCO J1 native/projection state differs")
    if arm != "c0":
        ids["initial_decoder_sha256"] = state_hash(_tree(model.pcss_decoder.state_dict(), native=True))
        require(ids["initial_decoder_sha256"] == "c3960257500ac87103702fd9b2a9bc042e691779008832f4d6d81643eb6d24fb",
                "Fresh shared Proto Decoder differs")
    if arm == "c3":
        ids["initial_decoder_p3_sha256"] = state_hash(_tree(model.pcss_p3_decoder.state_dict(), native=True))
        require(not ({id(p) for p in model.pcss_decoder.parameters()}
                     & {id(p) for p in model.pcss_p3_decoder.parameters()}), "C3 shares Decoder parameters")

    optimizer = optimizer_for(model)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: (1 - e / 200.) * .99 + .01)
    scheduler.last_epoch = -1
    ema = HeadAwareEMA(ModelEMA(model), head_prefix=DECODER_PREFIXES)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["amp_initial_scale"])
    return SimpleNamespace(model=model, optimizer=optimizer, scheduler=scheduler, ema=ema,
                           scaler=scaler, weights=weights_from_file(weights),
                           precision=precision_wrapper(model)), ids


def enter_epoch(adapter, epoch):
    adapter.model.train()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        adapter.scheduler.step()
    base = .01 * ((1 - (epoch - 1) / 200.) * .99 + .01)
    require(adapter.scheduler.last_epoch == epoch - 1 and adapter.scheduler.get_last_lr() == [base] * 3,
            "H200 Scheduler epoch clock differs")


def branch_exposures(auxiliary, evidence, selected):
    import torch
    from tools.pcss_v04.core import IGNORE_INDEX

    valid = auxiliary["target"].ne(IGNORE_INDEX).flatten(1).any(dim=1)
    if "pair_valid" in auxiliary:
        valid &= auxiliary["pair_valid"]
    classes = torch.bincount(auxiliary["foreground_class"][valid], minlength=7).tolist()
    require(len(classes) == 7 and classes[0] == 0 and sum(selected) == evidence["selected_pair_count"]
            and all(x <= y for x, y in zip(classes[1:], selected, strict=True)), "PCSS class exposure differs")
    return classes[1:]


def tracked_bn(model):
    import torch

    counters = [v for name, v in model.named_buffers() if name.endswith(".num_batches_tracked")]
    return torch.stack(counters)


def finite_payload(torch, tensors):
    groups = {}
    for value in tensors:
        if value.is_floating_point() and value.numel():
            groups.setdefault((value.device, value.dtype), []).append(value.detach())
    for group in groups.values():
        require(bool(torch.stack(torch._foreach_norm(group, float("inf"))).isfinite().all()),
                "Nonfinite MASTER, EMA, BN or AdamW state")


def assert_optimizer_clocks(torch, adapter, step, active_steps):
    states = {}
    for name, param in adapter.model.named_parameters():
        state = adapter.optimizer.state.get(param)
        if not param.requires_grad:
            require(state is None, "Frozen parameter acquired AdamW state")
            continue
        expected = active_steps if name.startswith(DECODER_PREFIXES) else step
        if expected == 0:
            require(state is None, "Never-active auxiliary parameter acquired AdamW state")
            continue
        require(state is not None, f"Trainable parameter lacks AdamW state: {name}")
        states.setdefault(expected, []).append(state["step"])
    for expected, group in states.items():
        require(bool(torch.stack(group).eq(expected).all()), "AdamW parameter clocks differ")
    values = [x for state in adapter.optimizer.state.values() for x in state.values()]
    finite_payload(torch, values)
    for role in (adapter.model, adapter.ema.ema):
        finite_payload(torch, [*role.parameters(), *role.buffers()])
    require(adapter.ema.updates == step and adapter.ema.head_active_updates == active_steps,
            "EMA clock differs")


def gradient_norms(torch, model):
    groups = {"joint": [], "native": [], "backbone": [], "neck": [], "neck16": [],
              "proto_cv2": [], "decoder": [], "proto_decoder": [], "p3_decoder": []}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        groups["joint"].append(grad)
        if name.startswith(DECODER_PREFIXES):
            groups["decoder"].append(grad)
            groups["proto_decoder" if name.startswith(DECODER_PREFIXES[0]) else "p3_decoder"].append(grad)
            continue
        groups["native"].append(grad)
        if name.startswith("model."):
            index = int(name.split(".", 2)[1])
            if index < 11:
                groups["backbone"].append(grad)
            if 11 <= index <= 16:
                groups["neck"].append(grad)
            if index == 16:
                groups["neck16"].append(grad)
            if name.startswith("model.23.proto.cv2."):
                groups["proto_cv2"].append(grad)
    norms = {key: float(torch.stack(torch._foreach_norm(values, 2.)).norm()) if values else 0.
             for key, values in groups.items()}
    require(all(math.isfinite(v) for v in norms.values()), "NaN/Inf in Phase 2 gradients")
    return norms


def decoder_fingerprint(adapter):
    from tools.exp18.checkpoint import _tree, state_hash

    master = {k: v for k, v in adapter.model.state_dict().items() if k.startswith(DECODER_PREFIXES)}
    ema = {k: v for k, v in adapter.ema.ema.state_dict().items() if k.startswith(DECODER_PREFIXES)}
    optimizer = {k: adapter.optimizer.state.get(p) for k, p in adapter.model.named_parameters()
                 if k.startswith(DECODER_PREFIXES)}
    return state_hash(_tree({"master": master, "ema": ema, "optimizer": optimizer}, native=True))



def scalar_tensor_fields(values, fields):
    return [float(values[name].detach()) if values is not None else None for name in fields]


def train_step(adapter, packet, arm, config, step, selected, *, previous, smoke, progress, p3_validity=None):
    import torch
    from tools.pcss_v04.integration_cuda import finite_loss, move
    from tools.pcss_v04.train_model import forward_train, require_decoder_grad_state

    cfg = config["arms"][arm]
    branch = cfg["branch"]
    mixed = branch == "multiscale"
    dynamic = cfg["dynamic"]
    clock = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    schedule = point(step, 200)
    evidence = packet["evidence"]
    identity = {"native_batch_sha256": evidence["native_batch_sha256"], "matching_sha256": evidence["matching_sha256"],
                "roi_target_sha256": evidence["target_bytes_sha256"], "n_replay_sha256": evidence["normal_replay_sha256"],
                "trace_sha256": evidence["replay_trace_sha256"]}
    classes = branch_exposures(packet["auxiliary"], evidence, selected)
    if previous is not None:
        require(all(previous[key] == identity[key] for key in pilot_run.IDENTITY_KEYS)
                and previous["selected_class_exposures"] == selected and previous["eligible_class_exposures"] == classes,
                "Phase 2 cross-arm sealed TRAIN identity differs")

    for group, lr, decay in zip(adapter.optimizer.param_groups, schedule["lr"], schedule["weight_decay"], strict=True):
        require(list(group["betas"]) == schedule["betas"] and group["weight_decay"] == decay
                and group["eps"] == 1e-8, "H200 AdamW group differs")
        group["lr"] = lr
    batch, regions = move(packet["native_batch"]), packet["regions"]
    require(tuple(batch["img"].shape) == (schedule["images"], 3, 640, 640) and batch["img"].dtype == torch.uint8,
            "Native Phase 2 batch shape or dtype differs")
    batch["img"] = batch["img"].float().div_(255.)
    auxiliary = None
    normal_count = 0
    if branch != "j1":
        auxiliary_source = packet["auxiliary"]
        if branch == "a_only":
            auxiliary_source = {**auxiliary_source, "normal_images": None}
        auxiliary = move(auxiliary_source)
        normal = auxiliary["normal_images"]
        if normal is not None:
            normal_count = len(normal)
            if normal.dtype == torch.uint8:
                auxiliary["normal_images"] = normal.float().div_(255.)

    active = branch != "j1" and bool(sum(classes))
    has_normal = active and branch not in ("j1", "a_only")
    inactive_before = decoder_fingerprint(adapter) if smoke and not active else None
    before_bn = tracked_bn(adapter.model)
    before_scaler = adapter.scaler.state_dict()
    expected_clock = adapter.ema.head_active_updates + int(active)
    adapter.optimizer.zero_grad(set_to_none=True)
    vjp_receipt = joint_check = None
    with adapter.precision as precision:
        precision.begin_step(step)
        progress["proto_cv2"] = precision.evidence
        if dynamic:
            from .dynamic import dynamic_vjp_context, dynamic_joint_loss, verify_unscaled_joint_proto
            vjp_context = dynamic_vjp_context()
        else:
            vjp_context = nullcontext()
        with vjp_context:
            with torch.autocast("cuda", dtype=torch.float16):
                extras = dict(auxiliary=auxiliary, class_weights=adapter.weights, output_size=tuple(config["roi_size"]))
                if mixed:
                    from .multiscale import forward_multiscale, require_multiscale_grad_state
                    forward = forward_multiscale(adapter.model, batch, regions, **extras)
                else:
                    forward = forward_train(adapter.model, batch, regions, arm=branch, **extras)
                proto = forward["auxiliary"].get("a_only" if branch == "a_only" else "pcss")
                p3 = forward["auxiliary"].get("pcss_p3")
                total = forward["main"]
                if mixed:
                    total = total + forward["weighted_auxiliary"]
                elif not dynamic and proto is not None:
                    total = total + cfg["proto_weight"] * proto["loss"]
            finite_loss(forward)
            precision.forward_receipt(expect_normal=has_normal)
            require(forward["decoder_active"] is active and forward["n_forward"] is has_normal
                    and forward["n_bn_unchanged"] is (True if has_normal else None)
                    and (proto is None or int(proto["valid_instances"]) == (sum(classes) if active else 0))
                    and (not mixed or int(p3["valid_instances"]) == int(proto["valid_instances"])),
                    "A/N route, buffers, Decoder activity or valid ROI population differs")
            if has_normal:
                require(not forward["feature_n"].requires_grad and forward["feature_n"].grad_fn is None,
                        "N gradient path is present")
            verify = {} if smoke and dynamic else None
            if dynamic:
                total, vjp_receipt = dynamic_joint_loss(adapter.model, forward, adapter.scaler,
                                                        precision=precision, verify=verify)
                progress["dynamic"] = vjp_receipt
            require(bool(torch.isfinite(total)), "Nonfinite joint loss")
            progress["phase"] = "JOINT_BACKWARD"
            adapter.scaler.scale(total).backward()
            precision.backward_receipt(scale=before_scaler["scale"])
            adapter.scaler.unscale_(adapter.optimizer)
            if verify is not None:
                joint_check = verify_unscaled_joint_proto(adapter.model, verify)
            if mixed:
                require_multiscale_grad_state(adapter.model, active=active)
            else:
                require_decoder_grad_state(adapter.model, active=active)
            pre = gradient_norms(torch, adapter.model)
            torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), config["clip_global_norm"], error_if_nonfinite=True)
            post = gradient_norms(torch, adapter.model)
        updates = []
        hook = adapter.optimizer.register_step_post_hook(lambda *_: updates.append(True))
        progress["phase"] = "ADAMW"
        try:
            adapter.scaler.step(adapter.optimizer)
            progress["adamw_calls"] = len(updates)
            adapter.scaler.update()
        finally:
            hook.remove()
        require(len(updates) == 1, "AMP Skip or repeated AdamW update")
        after_scaler = adapter.scaler.state_dict()
        expected_scaler = dict(before_scaler)
        expected_scaler["_growth_tracker"] += 1
        if expected_scaler["_growth_tracker"] == expected_scaler["growth_interval"]:
            expected_scaler["_growth_tracker"] = 0
            expected_scaler["scale"] *= expected_scaler["growth_factor"]
        require(after_scaler == expected_scaler, "AMP scaler clock differs")
        adapter.optimizer.zero_grad(set_to_none=True)
        progress["phase"] = "EMA_AND_STATE_CHECK"
        adapter.ema.set_head_active(active)
        adapter.ema.update(adapter.model)
        assert_optimizer_clocks(torch, adapter, step, expected_clock)
        require(bool((tracked_bn(adapter.model) - before_bn).eq(1).all()),
                "Expected each native BN counter to advance once on A only")
        require(all(p.grad is None for p in adapter.model.parameters()), "Native grad not cleared after update")
        if inactive_before is not None:
            require(decoder_fingerprint(adapter) == inactive_before,
                    "Inactive Decoder MASTER, EMA or AdamW changed in smoke")
    torch.cuda.synchronize()
    peak_a, peak_r = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    if dynamic and active:
        peak_a = max(peak_a, vjp_receipt["cuda_peak_allocated_before_vjp"])
        peak_r = max(peak_r, vjp_receipt["cuda_peak_reserved_before_vjp"])
    proto_loss, proto_ce, proto_dice = scalar_tensor_fields(proto, ("loss", "ce", "dice"))
    p3_loss, p3_ce, p3_dice = scalar_tensor_fields(p3, ("loss", "ce", "dice"))
    return {
        "step": step, "epoch": schedule["epoch"], "batch_index": schedule["batch_index"],
        "images": schedule["images"], "lr": schedule["lr"], **identity,
        "selected_rois": sum(selected), "selected_class_exposures": selected, "eligible_class_exposures": classes,
        "class_exposures": classes if active else [0] * 6, "active_rois": sum(classes) if active else 0,
        "normal_images": normal_count if has_normal else 0, "n_bn_unchanged": forward["n_bn_unchanged"],
        "loss": float(total.detach()), "yolo_loss": float(forward["yolo"].detach()),
        "supcon_loss": float(forward["supcon"].detach()), "pcss_loss": proto_loss, "pcss_ce": proto_ce,
        "pcss_dice": proto_dice, "pcss_p3_loss": p3_loss, "pcss_p3_ce": p3_ce, "pcss_p3_dice": p3_dice,
        "native_loss_parts": {k: float(v.detach()) for k, v in forward["native_parts"].items()},
        "dynamic": vjp_receipt, "joint_amp_check": joint_check, "p3_validity": p3_validity,
        "inactive_decoder_bitwise_unchanged": True if inactive_before is not None else None, "amp_scale": before_scaler["scale"], "amp_skips": 0, "adamw_calls": 1,
        "ema_updates": step, "decoder_updates": adapter.ema.head_active_updates,
        "preclip": pre, "postclip": post, "proto_cv2": precision.evidence,
        "peak_allocated_bytes": peak_a, "peak_reserved_bytes": peak_r, "seconds": time.perf_counter() - clock,
    }
