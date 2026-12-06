"""Observe the unchanged historical train_step with the audited R1/R2 checks."""
from collections import Counter
from unittest.mock import patch

import run_isolated_e171 as original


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


def update_once(run, train_model, precision, adapter, packet, expected, step, selected, torch, phase):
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
    if known_scaler["_growth_tracker"] == known_scaler["growth_interval"]:
        known_scaler["scale"] *= known_scaler["growth_factor"]
        known_scaler["_growth_tracker"] = 0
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
        "Continuation AdamW/AMP/EMA/Decoder/BN state gate failed",
    )
    return evidence
