"""Independent paired FP32/AMP numerical verification, with no update path."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import sys

from .amp_gate import Budget, Permit, case_profile, fp32_profile, memory_evidence, read_bound_json
from .amp_packets import SealedPackets
from .amp_smoke import Samples, isolated_io, resource_preflight
from .common import digest, require, write_json_exclusive
from .engineering3080 import checked_commit
from .storage_journal import fsync_directory
from .storage_policy import load_storage_profile


def vector_metrics(reference, observed):
    """Use CPU FP64 reductions and explicit zero-denominator semantics."""
    import torch
    require(reference.shape == observed.shape, "Numerical vector identity changed")
    ref, got = reference.double(), observed.double()
    ref_norm, got_norm = float(ref.norm()), float(got.norm())
    diff = float((ref - got).norm())
    require(all(math.isfinite(x) for x in (ref_norm, got_norm, diff)), "Nonfinite numerical vector")
    cosine = (float(torch.dot(ref, got)) / (ref_norm * got_norm) if ref_norm and got_norm
              else (1. if not ref_norm and not got_norm else None))
    return {"ref_norm": ref_norm, "observed_norm": got_norm, "absolute_l2": diff,
            "relative_l2": diff / ref_norm if ref_norm else (0. if diff == 0. else None),
            "cosine": min(1., max(-1., cosine)) if cosine is not None else None}


def relative_loss(reference, observed):
    require(math.isfinite(reference) and math.isfinite(observed), "Nonfinite paired loss")
    difference = abs(reference - observed)
    return difference / abs(reference) if reference else (0. if difference == 0. else None)


def flatten(parameters, gradients):
    import torch
    values = [torch.zeros(p.numel(), dtype=p.dtype, device="cpu") if grad is None
              else grad.detach().cpu().reshape(-1) for p, grad in zip(parameters, gradients, strict=True)]
    return torch.cat(values)


def gradient_domain_slices(named_parameters):
    """Locate diagnostic domains in the same order used by flatten()."""
    domains = {name: [] for name in ("backbone", "neck", "neck16", "projection_head")}
    offset = 0
    for name, parameter in named_parameters:
        end = offset + parameter.numel()
        if name.startswith("region_projection."):
            domains["projection_head"].append([offset, end])
        elif name.startswith("model."):
            layer = int(name.split(".")[1])
            if layer <= 10:
                domains["backbone"].append([offset, end])
            elif layer <= 16:
                domains["neck"].append([offset, end])
                if layer == 16:
                    domains["neck16"].append([offset, end])
        offset = end
    return domains


def gradient_domain_metrics(reference, observed, domains):
    import torch
    return {name: vector_metrics(torch.cat([reference[a:b] for a, b in spans]),
                                 torch.cat([observed[a:b] for a, b in spans])) if spans else None
            for name, spans in domains.items()}


def allocator_observation():
    import torch
    return {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(),
            "running_peak_allocated": torch.cuda.max_memory_allocated(), "running_peak_reserved": torch.cuda.max_memory_reserved()}


def component(loss, parameters, budget, *, retain_graph):
    import torch
    budget.take("component_autograd")
    return torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=retain_graph)


@contextmanager
def precision_scope(trainer, precision):
    import torch
    old = (trainer.amp, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    trainer.amp = precision == "amp"
    if not trainer.amp:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        trainer.amp, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def _bn_local_vjp(module, stats, normal, budget):
    import torch
    from torch.nn.functional import batch_norm
    from .bn import StatisticsGradient
    data = (normal, stats.mean, stats.biased_variance, module.weight, module.bias)
    actual, expected = (tuple(x.detach().float().clone().requires_grad_() for x in data) for _ in range(2))
    n, mean, var, weight, bias = actual
    base = batch_norm(n, mean.detach(), var.detach(), weight, bias, False, 0., module.eps)
    bridge = StatisticsGradient.apply(base, mean, var, n.detach(), weight.detach(), module.eps)
    x, m, v, w, b = expected
    channel = lambda a: a[None, :, None, None]
    reference = (x - channel(m)) * channel((v + module.eps).rsqrt() * w) + channel(b)
    probe = torch.linspace(.2, 1.7, normal.numel(), device=normal.device).reshape(normal.shape)
    actual_loss, expected_loss = (bridge * probe).sum(), (reference * probe).sum()
    grads = component(actual_loss + expected_loss, (*actual, *expected), budget, retain_graph=False)
    errors = {name: vector_metrics(right.detach().cpu().reshape(-1), left.detach().cpu().reshape(-1))
              for name, left, right in zip(("N", "mean", "variance", "gamma", "beta"), grads[:5], grads[5:], strict=True)}
    return {"N_sample_shape": list(normal.shape), "A_elements_per_channel": stats.elements_per_channel,
            "forward": vector_metrics(reference.detach().cpu().flatten(), bridge.detach().cpu().flatten()),
            "gradient": errors}


def _prepare_aa(prepared):
    import torch
    slots = list(prepared.plan.selected_a_slots)
    require(slots and torch.equal(prepared.batch["masks"][slots], prepared.normal_masks), "A/A native ROI identity differs")
    original = prepared.batch["img"][slots].float() / 255.
    return replace(prepared, normal_images=original)


def _observe_graph(trainer, prepared, arm, profile, budget, *, aa):
    import torch
    from .bn import bn_modules, buffer_snapshot, buffers_equal
    from .checkpoint import _tree, state_hash
    from .native_adapter import native_joint_forward
    from .optimizer import validate_gradients

    model = trainer.model
    before = buffer_snapshot(model)
    weights_before = state_hash(_tree(dict(model.named_parameters()), native=True))
    starting_state = {"weights_sha256": weights_before, "bn_sha256": state_hash(_tree(before, native=True))}
    allocator = {"before_forward": allocator_observation()}
    hooks, captures = [], {}
    modules = bn_modules(model)
    if aa:
        prepared = _prepare_aa(prepared)
        for name in profile["bn_vjp_modules"]:
            require(name in modules, "Frozen local BN module identity differs: " + name)
            captures[name] = []
            batch, height, width = profile["bn_vjp_input_slice"]
            def record(_module, inputs, *, saved=captures[name]):
                saved.append(inputs[0].detach()[:batch, :, :height, :width].clone())
            hooks.append(modules[name].register_forward_pre_hook(record))
    try:
        result = native_joint_forward(trainer, prepared, arm, profile["diagnostic_lambda"], budget=budget)
    finally:
        for hook in hooks:
            hook.remove()
    allocator["after_forward"] = allocator_observation()
    bn_after = buffer_snapshot(model)
    require(before.keys() == bn_after.keys() and all(int(bn_after[name]["num_batches_tracked"] - values["num_batches_tracked"]) == 1
            for name, values in before.items()), "A BN did not update exactly once")
    loss = {name: float(getattr(result, name).detach()) for name in ("yolo", "supcon", "state", "total")}
    require(all(math.isfinite(value) for value in loss.values()), "Nonfinite model loss")
    active = arm != "j1" and bool(prepared.plan.a_rows)
    require(result.head_active == active and result.matching_sha256 == prepared.plan.sha256,
            "Auxiliary activity or matching identity changed")
    row = {"loss": loss, "head_active": active, "bn_layers": len(bn_after), "starting_state": starting_state,
           "allocator_phases": allocator,
           "shared": {"A_loss": state_hash(_tree((result.yolo, result.supcon), native=True)),
                      "A_pool": state_hash(_tree(result.a_raw, native=True)), "N_pool": state_hash(_tree(result.n_raw, native=True)),
                      "BN": state_hash(_tree(bn_after, native=True)), "matching": result.matching_sha256}}
    gradients = {}
    if aa:
        require(active and result.n_p3 is not None and result.gap is not None, "A/A Connected graph differs")
        probe = component(result.state, (model.state_head.weight, result.n_p3), budget, retain_graph=False)
        require(all(value is not None and bool(torch.isfinite(value).all()) for value in probe), "Nonfinite A/A gradient")
        row.update(aa={"ln2_abs_error": abs(loss["state"] - math.log(2.)),
                       "max_abs_score_gap": float(result.gap.abs().max()),
                       "head_gradient_norm": float(probe[0].detach().float().norm()),
                       "N_output_gradient_norm": float(probe[1].detach().float().norm())}, local_bn={})
        for name, calls in captures.items():
            require(len(calls) == 2 and len(result.bn_statistics[name]) == 1, "Local BN A/N call identity differs")
            row["local_bn"][name] = _bn_local_vjp(modules[name], result.bn_statistics[name][0], calls[1], budget)
        allocator["after_components"] = allocator_observation()
        del probe
    else:
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        parameters = tuple(p for _, p in named)
        gradients["main"] = flatten(parameters, component(result.yolo + 8. * result.supcon, parameters, budget, retain_graph=True))
        if active:
            gradients["state"] = flatten(parameters, component(result.state, parameters, budget, retain_graph=True))
        allocator["after_components"] = allocator_observation()
        n_grad = []
        if active:
            require(result.n_p3 is not None and result.n_p3.requires_grad, "Connected N gradient path missing")
            result.n_p3.register_hook(lambda value: n_grad.append(float(value.detach().float().norm())))
        scaler = torch.amp.GradScaler("cuda", init_scale=1., enabled=trainer.amp)
        row["grad_scaler"] = {"enabled": scaler.is_enabled(), "scale_before_backward": scaler.get_scale()}
        budget.take("joint_backward")
        scaler.scale(result.total).backward()
        scaler.unscale_(trainer.optimizer)
        allocator["after_joint_unscale"] = allocator_observation()
        validate_gradients(model, head_active=active)
        require(not n_grad if not active else len(n_grad) == 1 and math.isfinite(n_grad[0]), "Nonfinite or missing joint N gradient")
        gradients["joint"] = flatten(parameters, (p.grad for p in parameters))
        row["N_output_gradient_norm"] = n_grad[0] if n_grad else None
        row["parameter_domain_sha256"] = digest([(name, list(p.shape), str(p.dtype), p.grad is not None) for name, p in named])
        row["gradient_domain_slices"] = gradient_domain_slices(named)
    del result
    trainer.optimizer.zero_grad(set_to_none=True)
    allocator["after_graph_and_grad_release"] = allocator_observation()
    if not aa:
        row["gradient_norms"] = {name: float(value.double().norm()) for name, value in gradients.items()}
        require(all(math.isfinite(v) for v in row["gradient_norms"].values()), "Nonfinite component gradient")
        total = gradients["main"] + gradients["state"] if active else gradients["main"]
        row["joint_decomposition"] = vector_metrics(gradients["joint"], total)

    require(buffers_equal(model, bn_after), "Backward changed BN buffers")
    require(not trainer.optimizer.state and weights_before == state_hash(_tree(dict(model.named_parameters()), native=True)),
            "Numerical validation changed parameters or optimizer")
    return row, gradients, _tree(bn_after, native=True)


def observed_case(trainer, packet, arm, precision, initial, rng, profile, budget, baseline, *, aa):
    import torch
    from .amp_smoke import _capture_rng, _restore_rng
    from .checkpoint import state_hash

    trainer.model.train()
    trainer.model.load_state_dict(initial, strict=True)
    _restore_rng(rng)
    rng_sha = state_hash(_capture_rng())
    require(rng_sha == state_hash(rng), "Restored numerical RNG identity differs")
    trainer.optimizer.zero_grad(set_to_none=True)
    def reject_update(*_args):
        raise RuntimeError("Optimizer update is outside numerical verification")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with precision_scope(trainer, precision), trainer.optimizer.register_step_pre_hook(reject_update):
        precision_controls = {"amp": trainer.amp, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                              "cudnn_tf32": torch.backends.cudnn.allow_tf32}
        with Samples(baseline["uuid"]) as samples:
            row, gradients, bn = _observe_graph(trainer, packet["prepared"], arm, profile, budget, aa=aa)
            torch.cuda.synchronize()
            allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    memory = memory_evidence(total=baseline["total"], free_before=baseline["free"], sampled_minimum_free=min(samples.values),
                             peak_allocated=allocated, peak_reserved=reserved, margin=profile["memory_margin_bytes"])
    memory["device_peak_used"] = baseline["total"] - min(samples.values)
    memory["passes"] &= (allocated <= profile["allocated_cap_bytes"] and
                         max(reserved, memory["device_peak_used"]) <= profile["reserved_and_device_cap_bytes"])
    return {**row, "arm": arm, "step": packet["step"], "precision": precision, "aa_control": aa,
            "input_record_sha256": packet["source_record_sha256"], "restored_rng_sha256": rng_sha,
            "precision_controls": precision_controls,
            "memory": memory, "memory_samples": len(samples.values)}, gradients, bn


def compare_precisions(fp32, amp, profile):
    import torch
    ref, reference_grads, reference_bn = fp32
    got, observed_grads, observed_bn = amp
    require(ref["shared"]["matching"] == got["shared"]["matching"] and ref["head_active"] == got["head_active"]
            and all(ref[k] == got[k] for k in ("starting_state", "restored_rng_sha256", "input_record_sha256"))
            and ref.get("parameter_domain_sha256") == got.get("parameter_domain_sha256")
            and ref.get("gradient_domain_slices") == got.get("gradient_domain_slices")
            and reference_grads.keys() == observed_grads.keys() and reference_bn.keys() == observed_bn.keys(),
            "Precision parameter, ROI or BN identity differs")
    require(all(torch.equal(v["num_batches_tracked"], observed_bn[k]["num_batches_tracked"]) for k, v in reference_bn.items()),
            "Cross-precision BN update counts differ")
    bn = {}
    for field in ("running_mean", "running_var"):
        a = torch.cat([v[field].reshape(-1) for v in reference_bn.values()])
        b = torch.cat([observed_bn[k][field].reshape(-1) for k in reference_bn])
        bn[field] = {**vector_metrics(a, b), "max_abs": float((a - b).abs().max())}
    losses = {key: relative_loss(value, got["loss"][key]) for key, value in ref["loss"].items()}
    gradients = {name: vector_metrics(reference_grads[name], observed_grads[name]) for name in reference_grads}
    domains = {name: gradient_domain_metrics(reference_grads[name], observed_grads[name], ref["gradient_domain_slices"])
               for name in reference_grads}
    t = profile["tolerance"]
    failures = ["loss:" + k for k, v in losses.items() if v is None or v > t["loss_relative"]]
    failures.extend("gradient:" + k for k, v in gradients.items() if
                    v["relative_l2"] is None or v["relative_l2"] > t["gradient_relative_l2"] or
                    v["cosine"] is None or v["cosine"] < t["gradient_cosine"])
    if ref["aa_control"]:
        if ref["aa"]["ln2_abs_error"] > t["fp32_joint_relative_l2"] or relative_loss(math.log(2.), got["loss"]["state"]) > t["loss_relative"]:
            failures.append("A/A:ln2")
        for row in (ref, got):
            for name, evidence in row["local_bn"].items():
                if any(v["relative_l2"] is None or v["relative_l2"] > t["fp32_joint_relative_l2"]
                       for v in (evidence["forward"], *evidence["gradient"].values())):
                    failures.append(row["precision"] + ":BN-VJP:" + name)
    elif ref["joint_decomposition"]["relative_l2"] is None or ref["joint_decomposition"]["relative_l2"] > t["fp32_joint_relative_l2"]:
        failures.append("fp32:component_sum_vs_joint")
    return {"arm": ref["arm"], "step": ref["step"], "aa_control": ref["aa_control"], "loss_relative": losses,
            "gradients": gradients, "gradient_domains": domains, "BN": bn, "failures": failures}


def run(permit, profile, amp_profile, protocol):
    require(isinstance(permit, Permit) and permit.stage == "fp32_numerical"
            and permit.document["profile_sha256"] == digest(profile), "Independent numerical permit required")
    from .amp_smoke import _bind_config, _capture_rng
    from .guards import configure_retained_tempdir
    from .native_adapter import (INITIAL_NATIVE, INITIAL_PROJECTION, RetainedRunLease,
                                 _legacy_state_hash, native_trainer_factory)
    from .protocol import validate_protocol
    validate_protocol(protocol)
    baseline = resource_preflight(permit.document["gpu_uuid"])
    binding = permit.document["train_packets"]
    packets = SealedPackets(binding["path"], binding["sha256"], amp_profile)
    reference = permit.document["amp_smoke_reference"]
    reference_cases = {(row["step"], row["arm"]): row for row in
                       read_bound_json(reference["path"], reference["sha256"])["cases"]}
    root = permit.output
    root.mkdir()
    for name, location in {"YOLO_CONFIG_DIR": "ultralytics", "XDG_CACHE_HOME": "cache", "TORCH_HOME": "torch",
                           "TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp", "MPLCONFIGDIR": "matplotlib"}.items():
        directory = root / location
        directory.mkdir(exist_ok=True)
        os.environ[name] = str(directory)
    configure_retained_tempdir(root / "tmp")
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    attempts = root / "attempts.jsonl"
    with attempts.open("xb") as stream:
        os.fsync(stream.fileno())
    current = {"phase": "setup"}
    def reserve(name, ordinal):
        with attempts.open("ab") as stream:
            row = {"operation": name, "ordinal": ordinal, "approval_sha256": permit.sha256, "case": current.copy()}
            stream.write((json.dumps(row, sort_keys=True) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
    budget = Budget(profile["limits"], reserve=reserve)
    with RetainedRunLease(root / "run.lock", {"approval_sha256": permit.sha256}, create=True) as lease:
        try:
            import torch
            from .checkpoint import _tree, state_hash
            from .model import native_state_dict
            require(torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8"
                    and not torch.cuda.is_initialized(), "Numerical runtime identity changed")
            config, context = _bind_config(root)
            with isolated_io(root):
                inputs, pairs, observations, initializations, shared = {}, [], [], [], {}
                reproduced = 0
                for step in profile["steps"]:
                    budget.take("prepared_packet_load")
                    inputs[step] = packets.load(step)
                budget.take("cuda_init")
                with Samples(baseline["uuid"]) as samples:
                    torch.cuda.init()
                require(min(samples.values) >= profile["memory_margin_bytes"], "CUDA initialization below memory margin")
                for arm in profile["arms"]:
                    current = {"phase": "initialization", "arm": arm}
                    # The setup still uses the already accepted native trainer path.
                    with Samples(baseline["uuid"]) as init_samples:
                        trainer = native_trainer_factory(context, config, protocol, root / arm, arm,
                                                         lease=lease, engineering=permit, budget=budget)
                        torch.cuda.synchronize()
                    require(min(init_samples.values) >= profile["memory_margin_bytes"], "Model initialization below memory margin")
                    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == baseline["name"], "Torch GPU identity changed")
                    native_sha = _legacy_state_hash(native_state_dict(trainer.model))
                    projection = {n: p for n, p in trainer.model.named_parameters() if n.startswith("region_projection.")}
                    projection_sha = _legacy_state_hash(projection)
                    require(native_sha == INITIAL_NATIVE and projection_sha == INITIAL_PROJECTION, "Initial model or projection identity changed")
                    initial, rng = _tree(trainer.model.state_dict(), native=True), _capture_rng()
                    head_sha = state_hash(initial["state_head.weight"]) if arm != "j1" else None
                    rng_sha = state_hash(rng)
                    if arm == "a1_shuffled":
                        require(head_sha == initializations[-1]["head_sha256"] and rng_sha == initializations[-1]["rng_sha256"],
                                "True/Shuffled initial state-head or RNG identity differs")
                    initializations.append({"arm": arm, "native_sha256": native_sha, "projection_sha256": projection_sha,
                                            "head_sha256": head_sha, "rng_sha256": rng_sha,
                                            "sampled_minimum_free": min(init_samples.values)})
                    design = [(step, False) for step in profile["steps"]]
                    if arm == profile["aa"]["arm"]:
                        design.append((profile["aa"]["step"], True))
                    for step, aa in design:
                        records = []
                        for precision in profile["precisions"]:
                            current = {"phase": "aa" if aa else "case", "step": step, "arm": arm, "precision": precision}
                            record = observed_case(trainer, inputs[step], arm, precision, initial, rng, profile, budget, baseline, aa=aa)
                            row = record[0]
                            suffix = "_aa" if aa else ""
                            write_json_exclusive(root / f"case_{step:04d}_{arm}_{precision}{suffix}.json", row)
                            observations.append(row)
                            require(row["memory"]["passes"], "Numerical case below memory margin or above memory cap")
                            if not aa and arm == "a1_true":
                                shared[(step, precision)] = row["shared"]
                            elif not aa and arm == "a1_shuffled":
                                require(shared[(step, precision)] == row["shared"], "True/Shuffled precision identity differs")
                            if not aa and precision == "amp" and (step, arm) in reference_cases:
                                original = reference_cases[(step, arm)]
                                require(row["shared"] == original["shared"] and row["loss"] == original["loss"],
                                        "Paired AMP replay differs from previous smoke identity")
                                reproduced += 1
                            records.append(record)
                        pairs.append(compare_precisions(*records, profile))
                        write_json_exclusive(root / f"pair_{step:04d}_{arm}{suffix}.json", pairs[-1])
                        del record, records
                    del trainer, initial, rng, projection
                    gc.collect()
                    torch.cuda.empty_cache()
                context.postcheck()
                counts = {name: budget.counts[name] for name in profile["limits"]}
                require(counts == profile["limits"] and reproduced == 8, "Numerical operation or AMP replay matrix incomplete")
                require(sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) < profile["max_output_bytes"],
                        "Numerical output crossed its disk budget")
                failed = [p for p in pairs if p["failures"]]
                report = {"status": "FP32_NUMERICAL_HOLD" if failed else "FP32_NUMERICAL_PASS", "phase": "completed_matrix",
                          "approval_sha256": permit.sha256, "profile_sha256": digest(profile), "counts": counts,
                          "baseline": baseline, "initializations": initializations, "observations": observations,
                          "pairs": pairs, "failed_pairs": len(failed), "prior_amp_reproduced_cases": reproduced,
                          "formal_training_authorized": False, "lambda_state": None}
                write_json_exclusive(root / "numerical.json", report)
                fsync_directory(root)
                return report
        except BaseException as exc:
            # Do not try to run another CUDA computation when reporting a failed call.
            evidence = {"status": "FP32_NUMERICAL_HOLD", "reason": str(exc), "error_type": type(exc).__name__,
                        "approval_sha256": permit.sha256, "case": current,
                        "counts": {name: budget.counts[name] for name in profile["limits"]}}
            if "torch" in locals() and torch.cuda.is_initialized():
                try:
                    evidence.update(peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
                except RuntimeError:
                    pass
            write_json_exclusive(root / "hold.json", evidence)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("describe", "run"))
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    repository = Path(__file__).resolve().parents[2]
    amp_profile = case_profile(repository)
    profile = fp32_profile(amp_profile)
    if args.operation == "describe":
        print(json.dumps({**profile, "profile_sha256": digest(profile)}, sort_keys=True, indent=2))
        return 0
    require(args.approval and args.approval_sha256 and args.output, "Independent numerical approval is required")
    permit = Permit(args.approval, args.approval_sha256, stage="fp32_numerical", profile=profile,
                    code=checked_commit(repository), output=args.output)
    _, protocol = load_storage_profile(repository / "configs/exp18/runtime_storage_v2_h200.json", repository)
    result = run(permit, profile, amp_profile, protocol)
    print(json.dumps({"status": result["status"], "output": str(args.output)}))
    return int(result["status"] != "FP32_NUMERICAL_PASS")


if __name__ == "__main__":
    raise SystemExit(main())
