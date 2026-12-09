"""Controlled YOLO26 TRAIN updates, E2E epoch clock and exact recovery."""

from contextlib import nullcontext
from itertools import combinations
import math
import os
from pathlib import Path
import time
import warnings

from tools.exp18.common import digest, require, write_json_exclusive
from tools.exp18.schedule import point
from tools.exp18.storage_journal import fsync_directory
from tools.pcss_phase2.runtime import (
    assert_optimizer_clocks, branch_exposures, decoder_fingerprint, tracked_bn,
)
from tools.pcss_v04 import pilot_run


ARMS = ("j0", "j1", "pcss")
HORIZON = 200
STEPS = 21
SCHEMA = "PCSS_PHASE5_FULL_CHECKPOINT_V1"
DOMAINS = {
    "backbone": tuple(f"model.{i}." for i in range(11)),
    "p3": ("model.16.",),
    "p4": ("model.19.",),
    "p5": ("model.22.",),
    "proto_fusion": ("model.23.proto.feat_refine.", "model.23.proto.feat_fuse."),
    "proto_cv2": ("model.23.proto.cv2.",),
    "native_semseg": ("model.23.proto.semseg.",),
}
NECK = tuple(f"model.{index}." for index in range(11, 23))
DIAGNOSTIC_DOMAINS = ("p3", "proto_cv2")
NATIVE_LOSSES = ("box_loss", "seg_loss", "cls_loss", "l1_loss", "sem_loss")


def _criterion(model):
    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    return model.criterion


def criterion_state(model, closed_epochs):
    """Inspect the next TRAIN epoch's native one-to-many and one-to-one gains."""
    criterion = _criterion(model)
    require(type(closed_epochs) is int and 0 <= closed_epochs <= HORIZON, "Invalid E2E epoch clock")
    require(model.end2end and criterion.updates == closed_epochs
            and criterion.one2one.hyp.epochs == criterion.one2many.hyp.epochs == HORIZON
            and (criterion.total, criterion.o2m_copy, criterion.final_o2m) == (1.0, .8, .1)
            and (criterion.one2many.assigner.topk, criterion.one2many.assigner.topk2,
                 criterion.one2one.assigner.topk, criterion.one2one.assigner.topk2) == (10, 10, 7, 1),
            "Native YOLO26 E2E criterion or TAL contract differs")
    expected = max(1. - closed_epochs / (HORIZON - 1), 0.) * (.8 - .1) + .1
    require((criterion.o2m, criterion.o2o) == (expected, 1. - expected),
            "Native YOLO26 E2E weights differ at the epoch boundary")
    return {"updates": closed_epochs, "o2m": criterion.o2m, "o2o": criterion.o2o,
            "o2m_copy": criterion.o2m_copy, "final_o2m": criterion.final_o2m, "total": criterion.total}


def enter_epoch(adapter, epoch):
    require(type(epoch) is int and 1 <= epoch <= HORIZON
            and adapter.ema.updates == (epoch - 1) * STEPS and adapter.scheduler.last_epoch == epoch - 2,
            "Starting a YOLO26 epoch from a different optimizer or scheduler clock")
    expected = criterion_state(adapter.model, epoch - 1)
    adapter.model.train()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        adapter.scheduler.step()
    base = .01 * ((1 - (epoch - 1) / HORIZON) * .99 + .01)
    require(adapter.scheduler.last_epoch == epoch - 1 and adapter.scheduler.get_last_lr() == [base] * 3,
            "YOLO26 H200 scheduler clock differs")
    return expected


def close_epoch(adapter, epoch):
    require(type(epoch) is int and 1 <= epoch <= HORIZON
            and adapter.ema.updates == epoch * STEPS and adapter.scheduler.last_epoch == epoch - 1,
            "Cannot close a partially credited YOLO26 epoch")
    criterion_state(adapter.model, epoch - 1)
    adapter.model.criterion.update()
    return criterion_state(adapter.model, epoch)


def _batch(torch, packet, arm, selected, images):
    from tools.pcss_v04.integration_cuda import move

    require(arm in ARMS, "Unknown YOLO26 Phase 5 arm")
    evidence = packet["evidence"]
    identity = {"native_batch_sha256": evidence["native_batch_sha256"], "trace_sha256": evidence["replay_trace_sha256"],
                "matching_sha256": evidence.get("matching_sha256"), "roi_target_sha256": evidence.get("target_bytes_sha256"),
                "n_replay_sha256": evidence.get("normal_replay_sha256")}
    require(isinstance(selected, (list, tuple)) and len(selected) == 6
            and all(type(v) is int and v >= 0 for v in selected), "Invalid PCSS selected counts")
    source = packet["auxiliary"]
    if arm == "pcss":
        classes = branch_exposures(source, evidence, selected)
        auxiliary = move(source)
        normal = auxiliary["normal_images"]
        if normal is not None and normal.dtype == torch.uint8:
            auxiliary["normal_images"] = normal.float().div_(255.)
        active = bool(sum(classes))
        require(not active or normal is not None and len(normal) > 0, "An active PCSS batch lacks its true N input")
        normal_count = len(normal) if active else 0
    else:
        require(source is None and not any(selected), "The native or J1 control acquired a PCSS input")
        require(all(identity[name] is None for name in ("matching_sha256", "roi_target_sha256", "n_replay_sha256")),
                "A non-PCSS arm acquired a pair identity")
        classes, auxiliary, active, normal_count = [0] * 6, None, False, 0
    batch = move(packet["native_batch"])
    require(tuple(batch["img"].shape) == (images, 3, 640, 640) and batch["img"].dtype == torch.uint8
            and "sem_masks" in batch, "Frozen YOLO26 A, Polygon or semantic raster input differs")
    batch["img"] = batch["img"].float().div_(255.)
    return batch, packet["regions"], auxiliary, identity, classes, active, normal_count


def _forward(torch, adapter, batch, regions, aux, arm, config, active, classes):
    from tools.pcss_v04.integration_cuda import finite_loss
    from .model import forward_train

    arm_config = config["arms"][arm]
    supcon_weight = config["supcon"]
    pcss_weight = arm_config["proto_weight"]
    require(supcon_weight == adapter.model._phase5_supcon and pcss_weight == adapter.model._phase5_proto_weight
            and config["clip_global_norm"] == 10,
            "The fixed Phase 5 loss weights or clipping contract differs")
    with torch.autocast("cuda", dtype=torch.float16):
        result = forward_train(adapter.model, batch, regions, arm=arm, auxiliary=aux,
                               class_weights=adapter.weights, output_size=tuple(config["roi_size"]))
        pcss = result["auxiliary"].get("pcss")
        total = result["main"] if pcss is None else result["main"] + pcss_weight * pcss["loss"]
    finite_loss(result)
    require(set(NATIVE_LOSSES).issubset(result["native_parts"]), "Native YOLO26 loss component logging differs")
    require(result["decoder_active"] is active and result["n_forward"] is active
            and result["n_bn_unchanged"] is (True if active else None)
            and (pcss is not None if arm == "pcss" else not result["auxiliary"])
            and (pcss is None or int(pcss["valid_instances"]) == (sum(classes) if active else 0)),
            "YOLO26 actual A/N route or active ROI population differs")
    if active:
        normal = result["feature_n"]
        require(not normal.requires_grad and normal.grad_fn is None, "The N feature has a gradient graph")
    if arm == "j0":
        require(bool(result["main"].detach().eq(result["yolo"].detach())), "Native J0 acquired an auxiliary loss")
    require(bool(torch.isfinite(total.detach())), "Nonfinite YOLO26 joint loss")
    weights = {"yolo": 1., "supcon": 0. if arm == "j0" else supcon_weight, "pcss": pcss_weight}
    return result, pcss, total, weights


def _training_norms(torch, model):
    groups = {key: [] for key in ("joint", "native", "neck", "neck16", "decoder", *DOMAINS)}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        groups["joint"].append(grad)
        groups["decoder" if name.startswith("pcss_decoder.") else "native"].append(grad)
        if name.startswith(NECK):
            groups["neck"].append(grad)
        if name.startswith("model.16."):
            groups["neck16"].append(grad)
        for key, prefixes in DOMAINS.items():
            if name.startswith(prefixes):
                groups[key].append(grad)
    norms = {k: float(torch.stack(torch._foreach_norm(v, 2.)).norm()) if v else 0. for k, v in groups.items()}
    require(all(map(math.isfinite, norms.values())), "Nonfinite YOLO26 gradient norm")
    return norms


def _component_vjps(torch, adapter, result, pcss, weights, amp_scale, *, names=None):
    """Extract unscaled component VJPs from one already-materialized TRAIN graph."""
    from tools.pcss_v04.core import bn_buffers_bitwise_equal, bn_snapshot

    names = DIAGNOSTIC_DOMAINS if names is None else tuple(names)
    require(names and len(set(names)) == len(names) and set(names) <= set(DOMAINS), "Unknown gradient analysis domain")
    groups = {key: [] for key in names}
    parameters = []
    for path, parameter in adapter.model.named_parameters():
        included = [key for key in names if path.startswith(DOMAINS[key])]
        if included:
            require(parameter.requires_grad and parameter.dtype == torch.float32, "Gradient scope is not native FP32 MASTER")
            for key in included:
                groups[key].append(len(parameters))
            parameters.append(parameter)
    require(all(groups.values()), "A requested YOLO26 parameter domain is empty")
    losses = {"yolo": result["yolo"], "supcon": result["supcon"], "pcss": None if pcss is None else pcss["loss"]}
    bn = bn_snapshot(adapter.model)
    backward = adapter.precision.evidence["a_backward"]
    require(not backward and all(p.grad is None for p in adapter.model.parameters()), "VJP starts after a prior backward")
    require(math.isfinite(amp_scale) and amp_scale > 0, "Invalid gradient diagnostic AMP scale")
    started = time.perf_counter()
    gradients = {}
    try:
        for key, value in losses.items():
            if value is None or not value.requires_grad or not weights[key] or (
                    key == "pcss" and not result["decoder_active"]):
                gradients[key] = (None,) * len(parameters)
                continue
            scaled = value * value.new_tensor(amp_scale, dtype=torch.float32)
            require(scaled.ndim == 0 and bool(torch.isfinite(scaled.detach())), "Nonfinite diagnostic loss")
            raw = torch.autograd.grad(scaled, parameters, retain_graph=True, allow_unused=True)
            gradients[key] = tuple(g.detach().float().div(amp_scale) if g is not None else None for g in raw)
            backward.clear()
    finally:
        backward.clear()
    require(all(p.grad is None for p in adapter.model.parameters())
            and bn_buffers_bitwise_equal(bn, bn_snapshot(adapter.model)),
            "Same-graph VJPs changed MASTER .grad or BN state")
    metrics = {}
    for key, indices in groups.items():
        vectors, summary = {}, {}
        for loss_name, values in gradients.items():
            connected = sum(values[i] is not None for i in indices)
            vector = torch.cat([(values[i] if values[i] is not None else torch.zeros_like(parameters[i])).reshape(-1)
                                for i in indices]) if connected else None
            vectors[loss_name] = vector
            magnitude = float(torch.linalg.vector_norm(vector.double())) if vector is not None else None
            require(magnitude is None or math.isfinite(magnitude), "Nonfinite diagnostic VJP")
            summary[loss_name] = {"l2": magnitude, "weighted_l2": None if magnitude is None else magnitude * weights[loss_name],
                                  "connected_parameter_tensors": connected}
        directions = {}
        for a, b in combinations(vectors, 2):
            va, vb = vectors[a], vectors[b]
            na, nb = summary[a]["l2"], summary[b]["l2"]
            cosine = float(torch.dot(va.double()/na, vb.double()/nb)) if na and nb else None
            directions[f"{a}_{b}"] = None if cosine is None else min(1., max(-1., cosine))
        yolo = summary["yolo"]["l2"]
        ratios = {name: summary[name]["weighted_l2"]/yolo if yolo and summary[name]["weighted_l2"] is not None
                  else None for name in ("supcon", "pcss")}
        metrics[key] = {"parameter_tensors": len(indices), "components": summary,
                        "cosines": directions, "weighted_over_yolo": ratios}
    return {"scope": "same TRAIN graph, FP32 unscaled, before Clip10", "amp_scale": amp_scale, "loss_weights": weights,
            "parameter_tensors": len(parameters), "vjp_seconds": time.perf_counter() - started, "domains": metrics}


def _autograd_context(enabled):
    if enabled:
        from tools.pcss_phase2.dynamic import dynamic_vjp_context

        return dynamic_vjp_context()
    return nullcontext()


def update(adapter, packet, arm, config, step, selected, *, previous=None, smoke, progress, diagnostic=False):
    """Commit exactly one AdamW update with the native criterion still on its epoch clock."""
    import torch
    from tools.pcss_v04.train_model import require_decoder_grad_state

    require(arm in ARMS and arm == adapter.model._phase5_arm, "Unknown or mismatched YOLO26 Phase 5 arm")
    schedule = point(step, HORIZON)
    epoch = schedule["epoch"]
    require(packet.get("source_step", step) == step, "Loaded TRAIN packet is from a different update")
    require(adapter.model.training and adapter.ema.updates == step - 1 and adapter.scheduler.last_epoch == epoch - 1,
            "YOLO26 TRAIN update starts from a different clock")
    current = criterion_state(adapter.model, epoch - 1)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    batch, regions, aux, identity, classes, active, normal_count = _batch(torch, packet, arm, selected, schedule["images"])
    if previous is not None:
        require(previous["step"] == step and all(previous[key] == identity[key] for key in ("native_batch_sha256", "trace_sha256")),
                "Phase 5 cross-arm real TRAIN or augmentation identity differs")
    for group, lr, decay in zip(adapter.optimizer.param_groups, schedule["lr"], schedule["weight_decay"], strict=True):
        require(list(group["betas"]) == schedule["betas"] and group["weight_decay"] == decay
                and group["eps"] == 1e-8, "YOLO26 H200 AdamW group differs")
        group["lr"] = lr
    inactive = decoder_fingerprint(adapter) if smoke and not active and arm == "pcss" else None
    before_bn = tracked_bn(adapter.model)
    before_scaler = adapter.scaler.state_dict()
    expected_head = adapter.ema.head_active_updates + int(active)
    adapter.optimizer.zero_grad(set_to_none=True)
    with adapter.precision as precision, _autograd_context(diagnostic):
        precision.begin_step(step)
        progress["proto_cv2"] = precision.evidence
        result, pcss, total, weights = _forward(torch, adapter, batch, regions, aux, arm, config, active, classes)
        precision.forward_receipt(expect_normal=active)
        vjps = _component_vjps(torch, adapter, result, pcss, weights, before_scaler["scale"]) if diagnostic else None
        progress["phase"] = "JOINT_BACKWARD"
        adapter.scaler.scale(total).backward()
        precision.backward_receipt(scale=before_scaler["scale"])
        adapter.scaler.unscale_(adapter.optimizer)
        require_decoder_grad_state(adapter.model, active=active)
        pre = _training_norms(torch, adapter.model)
        torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), config["clip_global_norm"], error_if_nonfinite=True)
        post = _training_norms(torch, adapter.model)
    calls = []
    hook = adapter.optimizer.register_step_post_hook(lambda *_: calls.append(True))
    progress["phase"] = "ADAMW"
    try:
        adapter.scaler.step(adapter.optimizer)
        progress["adamw_calls"] = len(calls)
        adapter.scaler.update()
    finally:
        hook.remove()
    require(len(calls) == 1, "AMP skip or repeated YOLO26 AdamW update")
    expected_scaler = dict(before_scaler)
    expected_scaler["_growth_tracker"] += 1
    if expected_scaler["_growth_tracker"] == expected_scaler["growth_interval"]:
        expected_scaler["_growth_tracker"] = 0
        expected_scaler["scale"] *= expected_scaler["growth_factor"]
    require(adapter.scaler.state_dict() == expected_scaler, "YOLO26 AMP clock differs")
    adapter.optimizer.zero_grad(set_to_none=True)
    progress["phase"] = "EMA_AND_STATE_CHECK"
    adapter.ema.set_head_active(active)
    adapter.ema.update(adapter.model)
    assert_optimizer_clocks(torch, adapter, step, expected_head)
    require(bool((tracked_bn(adapter.model) - before_bn).eq(1).all())
            and all(p.grad is None for p in adapter.model.parameters()),
            "Native YOLO26 BN clock or clear-grad differs after A")
    if inactive is not None:
        require(decoder_fingerprint(adapter) == inactive, "Inactive PCSS Decoder state changed")
    require(criterion_state(adapter.model, epoch - 1) == current, "The E2E schedule advanced within an epoch")
    torch.cuda.synchronize()
    return {
        "step": step, "epoch": epoch, "batch_index": schedule["batch_index"], "images": schedule["images"],
        "lr": schedule["lr"], **identity, "criterion": current, "selected_rois": sum(selected),
        "selected_class_exposures": selected, "eligible_class_exposures": classes, "class_exposures": classes,
        "active_rois": sum(classes), "normal_images": normal_count, "n_bn_unchanged": result["n_bn_unchanged"],
        "loss": float(total.detach()), "yolo_loss": float(result["yolo"].detach()), "loss_weights": weights,
        "supcon_loss": None if arm == "j0" else float(result["supcon"].detach()),
        **{f"pcss_{k}": None if pcss is None else float(pcss[k].detach()) for k in ("loss", "ce", "dice")},
        "native_loss_parts": {k: float(v.detach()) for k, v in result["native_parts"].items()},
        "gradient_diagnostic": vjps, "inactive_decoder_bitwise_unchanged": None if inactive is None else True,
        "amp_scale": before_scaler["scale"], "amp_skips": 0, "adamw_calls": 1,
        "ema_updates": step, "decoder_updates": expected_head, "preclip": pre, "postclip": post,
        "proto_cv2": precision.evidence, "seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def diagnose(adapter, packet, arm, config, *, names=None):
    """Measure one frozen TRAIN batch and restore every potentially changed live buffer."""
    import torch
    from tools.exp18.checkpoint import _restore_rng, _rng_for_safe_pickle, _tree, backend_state, state_hash

    model = adapter.model
    require(arm in ARMS and arm == model._phase5_arm, "Unknown or mismatched diagnostic arm")
    original = getattr(model, "criterion", None)
    had_criterion = hasattr(model, "criterion")
    closed_epochs = 0 if original is None else original.updates
    modes = [(module, module.training) for module in model.modules()]
    rng = _rng_for_safe_pickle(native=True)
    master = state_hash(_tree(model.state_dict(), native=True))
    buffers = [(value, value.detach().clone()) for value in model.buffers()]
    old_precision = getattr(adapter.precision, "evidence", None)
    scaler = adapter.scaler.state_dict()
    optimizer = state_hash(_tree(adapter.optimizer.state_dict(), native=True))
    ema = state_hash(_tree(adapter.ema.state_dict(), native=True))
    backend = backend_state()
    scheduler = adapter.scheduler.state_dict()
    require(all(p.grad is None for p in model.parameters()), "Frozen diagnostic inherited parameter gradients")
    try:
        model.criterion = model.init_criterion()
        if closed_epochs:
            model.criterion.updates = closed_epochs
            model.criterion.o2m = model.criterion.decay(closed_epochs)
            model.criterion.o2o = model.criterion.total - model.criterion.o2m
        state = criterion_state(model, closed_epochs)
        model.train()
        source_step = packet["source_step"]
        expected = point(source_step, HORIZON)
        selected = packet.get("selected_class_exposures")
        if selected is None and arm != "pcss":
            selected = [0] * 6
        images = expected["images"]
        batch, regions, aux, identity, classes, active, _ = _batch(torch, packet, arm, selected, images)
        with adapter.precision as precision, _autograd_context(True), torch.enable_grad():
            precision.begin_step(source_step)
            result, pcss, _, weights = _forward(torch, adapter, batch, regions, aux, arm, config, active, classes)
            precision.forward_receipt(expect_normal=active)
            metrics = _component_vjps(torch, adapter, result, pcss, weights, scaler["scale"], names=names)
        return {"arm": arm, "source_step": source_step, "criterion": state, "train_identity": identity,
                "active_rois": sum(classes), "gradient_diagnostic": metrics, "optimizer_updates": 0,
                "ema_updates": 0, "master_before_and_after_sha256": master}
    finally:
        with torch.no_grad():
            for value, saved in buffers:
                value.copy_(saved)
        for module, mode in modes:
            module.training = mode
        if had_criterion:
            model.criterion = original
        else:
            del model.criterion
        adapter.precision.evidence = old_precision
        _restore_rng(rng)
        require(state_hash(_tree(model.state_dict(), native=True)) == master
                and adapter.scaler.state_dict() == scaler
                and state_hash(_tree(adapter.optimizer.state_dict(), native=True)) == optimizer
                and state_hash(_tree(adapter.ema.state_dict(), native=True)) == ema
                and adapter.scheduler.state_dict() == scheduler and backend_state() == backend
                and state_hash(_rng_for_safe_pickle(native=True)) == state_hash(rng)
                and all(p.grad is None for p in model.parameters()),
                "Frozen diagnostic changed native training, backend or RNG state")


def _owned_checkpoint(owned, bindings, epoch):
    owned = Path(owned).absolute()
    directory = owned / "checkpoints"
    require(type(epoch) is int and 0 <= epoch <= HORIZON and owned.name == bindings["arm_id"]
            and owned.resolve(strict=True) == owned and directory.resolve(strict=True) == directory
            and directory.is_dir(), "Checkpoint escaped its independently bound Phase 5 arm")
    return owned, directory / f"E{epoch:03d}.pt"


def _policy(model):
    policy = {"arm": model._phase5_arm, "supcon": model._phase5_supcon,
              "pcss": model._phase5_proto_weight, "proto_fp32": model._phase5_proto_fp32}
    if model._phase5_semantic_precision:
        policy["semantic_precision"] = model._phase5_semantic_precision
    return policy


def _read_checkpoint(owned, bindings, saved, *, committed):
    import torch
    from tools.exp18.checkpoint import state_hash

    epoch = saved["epoch"]
    owned, path = _owned_checkpoint(owned, bindings, epoch)
    require(saved["file"] == path.relative_to(owned).as_posix() and saved["step"] == epoch*STEPS,
            "Owned checkpoint or completed epoch differs")
    if committed:
        sidecar = path.with_suffix(".receipt.json")
        require(sidecar.resolve(strict=True) == sidecar and pilot_run.json_read(sidecar) == saved,
                "Checkpoint is missing its exact committed receipt")
    value = torch.load(pilot_run.verify_file(owned, saved), map_location="cpu", weights_only=True)
    require(value["schema"] == SCHEMA and value["bindings"] == bindings and value["owner"] == owned.as_posix()
            and value["policy"]["arm"] == bindings["arm_id"] and digest(value["policy"]) == saved["policy_sha256"]
            and value["epoch"] == epoch and value["step"] == saved["step"]
            and state_hash(value) == saved["payload_state_sha256"]
            and value["role_state_sha256"] == saved["role_state_sha256"]
            and state_hash(value["state"]) == saved["role_state_sha256"]["MASTER"]
            and state_hash(value["ema"]["state"]) == saved["role_state_sha256"]["EMA"]
            and digest(value["criterion"]) == saved["criterion_state_sha256"] and value["criterion"]["updates"] == epoch,
            "Phase 5 checkpoint failed the full state, role or criterion readback")
    return value


def checkpoint(owned, adapter, bindings, epoch, step):
    """Publish one immutable full-state checkpoint and exact round-trip receipt."""
    import torch
    from tools.exp18.checkpoint import _rng_for_safe_pickle, _tree, backend_state, optimizer_names, state_hash

    owned, path = _owned_checkpoint(owned, bindings, epoch)
    require(adapter.model._phase5_arm == bindings["arm_id"] and step == epoch * STEPS == adapter.ema.updates
            and adapter.scheduler.last_epoch == epoch - 1
            and all(p.grad is None for p in adapter.model.parameters()), "Checkpoint must follow full epoch credit")
    criterion = criterion_state(adapter.model, epoch)
    state = _tree(adapter.model.state_dict(), native=True)
    ema = _tree(adapter.ema.state_dict(), native=True)
    role = {"MASTER": state_hash(state), "EMA": state_hash(ema["state"])}
    data = {"schema": SCHEMA, "owner": owned.as_posix(), "bindings": bindings, "epoch": epoch, "step": step,
            "state": state, "ema": ema, "role_state_sha256": role, "criterion": criterion,
            "policy": _policy(adapter.model),
            "optimizer": _tree(adapter.optimizer.state_dict(), native=True),
            "optimizer_names": optimizer_names(adapter.model, adapter.optimizer),
            "scheduler": adapter.scheduler.state_dict(), "scaler": adapter.scaler.state_dict(),
            "rng": _rng_for_safe_pickle(native=True), "backend": backend_state(),
            "model_config": adapter.model.yaml, "class_names": dict(adapter.model.names),
            "training_modes": {name: module.training for name, module in adapter.model.named_modules()},
            "ema_modes": {name: module.training for name, module in adapter.ema.ema.named_modules()}}
    require(not path.with_suffix(".receipt.json").exists(), "Checkpoint receipt already exists")
    with path.open("xb") as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    sealed = {**pilot_run.receipt(owned, path), "epoch": epoch, "step": step, "role_state_sha256": role,
              "criterion_state_sha256": digest(criterion), "policy_sha256": digest(data["policy"]),
              "payload_state_sha256": state_hash(data)}
    _read_checkpoint(owned, bindings, sealed, committed=False)
    write_json_exclusive(path.with_suffix(".receipt.json"), sealed)
    fsync_directory(path.parent)
    return sealed


def read_checkpoint(owned, bindings, saved):
    """Return a CPU verified committed payload to an isolated evaluator."""
    return _read_checkpoint(owned, bindings, saved, committed=True)


def restore(owned, adapter, bindings, saved):
    """Restore an owner-bound checkpoint into a fresh private adapter."""
    import torch
    from tools.exp18.checkpoint import _restore_rng, _rng_for_safe_pickle, _tree, backend_state, optimizer_names, restore_backend, state_hash

    payload = read_checkpoint(owned, bindings, saved)
    model = adapter.model
    require(_policy(model) == payload["policy"] and all(p.grad is None for p in model.parameters())
            and optimizer_names(model, adapter.optimizer) == payload["optimizer_names"]
            and adapter.ema.updates == 0 and not adapter.optimizer.state
            and model.yaml == payload["model_config"] and dict(model.names) == payload["class_names"],
            "Exact restore needs a fresh private adapter with the original architecture")
    modes = dict(model.named_modules())
    ema_modes = dict(adapter.ema.ema.named_modules())
    require(set(modes) == set(payload["training_modes"]) and set(ema_modes) == set(payload["ema_modes"]),
            "YOLO26 restore module topology differs")
    model.load_state_dict(payload["state"], strict=True)
    adapter.ema.load_state_dict(payload["ema"])
    adapter.optimizer.load_state_dict(payload["optimizer"])
    adapter.scheduler.load_state_dict(payload["scheduler"])
    adapter.scaler.load_state_dict(payload["scaler"])
    for name, value in payload["criterion"].items():
        setattr(_criterion(model), name, value)
    for name, module in modes.items():
        module.training = payload["training_modes"][name]
    for name, module in ema_modes.items():
        module.training = payload["ema_modes"][name]
    restore_backend(payload["backend"])
    _restore_rng(payload["rng"])
    role = {"MASTER": state_hash(_tree(model.state_dict(), native=True)),
            "EMA": state_hash(_tree(adapter.ema.ema.state_dict(), native=True))}
    require(role == saved["role_state_sha256"]
            and adapter.scheduler.last_epoch == saved["epoch"] - 1
            and criterion_state(model, saved["epoch"]) == payload["criterion"]
            and state_hash(_tree(adapter.optimizer.state_dict(), native=True)) == state_hash(payload["optimizer"])
            and adapter.scheduler.state_dict() == payload["scheduler"]
            and adapter.scaler.state_dict() == payload["scaler"] and backend_state() == payload["backend"]
            and state_hash(_rng_for_safe_pickle(native=True)) == state_hash(payload["rng"]),
            "Restored Phase 5 checkpoint state differs")
    assert_optimizer_clocks(torch, adapter, saved["step"], payload["ema"]["head_active_updates"])
    return {"epoch": saved["epoch"], "step": saved["step"], "criterion": payload["criterion"],
            "role_state_sha256": role, "checkpoint_sha256": saved["sha256"]}
