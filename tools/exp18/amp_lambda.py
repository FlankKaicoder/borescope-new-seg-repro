"""Independently permitted, TRAIN-only AMP lambda calibration and offline audit."""

import argparse
from contextlib import ExitStack
import gc
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from .amp_gate import Budget, Permit, case_profile, memory_evidence
from .common import digest, require, sha256, write_json_exclusive
from .engineering3080 import checked_commit
from .lambda_candidate import case_order, metrics, solve
from .lambda_profile import ARMS, CACHE_MEMBERS, COMPONENTS, J1_ROOT, calibration_profile
from .storage_journal import fsync_directory
from .storage_policy import load_storage_profile
from .storage_v2 import relative_receipt, verify_receipt


def _append(path, row):
    raw = (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("ab") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def component_payloads(model, branches, scaler, scale, budget, checkpoint):
    """Take the three VJPs without populating .grad. Return CPU arrays and diagnostics."""
    import numpy as np
    import torch
    from .fp32_numerical import component

    true, shuffled = (branches[arm] for arm in ARMS)
    require(all(getattr(true, name) is getattr(shuffled, name)
                for name in ("yolo", "supcon", "a_p3", "n_p3", "a_raw", "n_raw", "bn_statistics"))
            and true.head_active and shuffled.head_active and true.matching_sha256 == shuffled.matching_sha256
            and true.pair_classes == shuffled.pair_classes and true.n_p3.requires_grad,
            "The two AMP arms do not share one active A/N graph")
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    require(all(p.dtype == torch.float32 and p.grad is None for _, p in named), "Unexpected master parameter dtype or grad")
    head = [i for i, (name, _) in enumerate(named) if name.startswith("state_head.")]
    require(len(head) == 1, "Expected one shared trainable no-bias state-head weight")
    trainable = tuple(p for _, p in named) + (true.n_p3,)
    losses = (true.yolo + 8. * true.supcon, true.state, shuffled.state)
    data, observed = {}, {}
    for index, (label, loss) in enumerate(zip(COMPONENTS, losses, strict=True)):
        require(loss.ndim == 0 and bool(torch.isfinite(loss)), "Nonfinite or nonscalar component loss")
        scaled = scaler.scale(loss)
        require(scaler.get_scale() == scale and bool(torch.isfinite(scaled)), "AMP component scale differs or is nonfinite")
        gradients = component(scaled, trainable, budget, retain_graph=index < len(COMPONENTS)-1)
        checkpoint(label)
        normal = gradients[-1]
        auxiliary = label != "main"
        require((normal is not None) == auxiliary and (gradients[head[0]] is not None) == auxiliary,
                "State head or Connected BN N feature gradient path differs")
        arrays = {name: (np.zeros(p.shape, dtype=np.float32) if grad is None
                         else (grad.detach().cpu().numpy() / scale))
                  for (name, p), grad in zip(named, gradients[:-1], strict=True)}
        require(all(a.dtype == np.float32 and np.isfinite(a).all() for a in arrays.values()), "Invalid component gradient")
        norm = None if normal is None else float(normal.detach().cpu().double().norm()) / scale
        require(norm is None or math.isfinite(norm), "Nonfinite Connected BN N gradient")
        data[label] = arrays
        observed[label] = {"loss": float(loss.detach()), "N_grad_norm": norm,
                           "unused": [name for (name, _), g in zip(named, gradients[:-1], strict=True) if g is None]}
        del gradients, normal
    require(all(p.grad is None for p in model.parameters()), "Autograd populated .grad")
    return data, observed


def _history(profile, budget):
    import torch
    from .native_adapter import _legacy_state_hash

    result = {}
    for spec in profile["states"][1:]:
        path = Path(J1_ROOT) / spec["file"]
        require(path.resolve(strict=True) == path and sha256(path) == spec["sha256"], "J1 checkpoint file identity differs")
        budget.take("J1_load")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["state"]
        require(checkpoint["effective_updates"] == spec["position"]
                and _legacy_state_hash(state) == checkpoint["model_state_sha256"] == spec["master_sha256"]
                and any(n.startswith("region_projection.") for n in state)
                and not any(n.startswith("state_head.") for n in state)
                and all(t.device.type == "cpu" and (not t.is_floating_point()
                        or t.dtype == torch.float32 and bool(torch.isfinite(t).all())) for t in state.values()),
                "J1 FP32 master, BN or projection identity differs")
        result[spec["state"]] = state
    return result


def _disk_bound(root, cap, extra_bytes=0):
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    require(size + extra_bytes <= cap, "Lambda evidence exceeds approved disk budget")


def _memory_checkpoint(baseline, profile, samples, log, case):
    import torch

    def checkpoint(phase):
        torch.cuda.synchronize()
        samples._sample()
        row = memory_evidence(total=baseline["total"], free_before=baseline["free"],
                              sampled_minimum_free=min(samples.values), peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved(), margin=profile["memory_margin_bytes"])
        _append(log, {**case, "phase": phase, **row})
        require(row["passes"], "AMP lambda crossed 1 GiB memory margin")
        return row

    return checkpoint


def _observe(trainer, packet, snapshot, rng, case, budget, profile, baseline, root):
    import torch
    from .amp_smoke import Samples, _restore_rng, _capture_rng
    from .bn import buffer_snapshot, buffers_equal, rng_model_equal
    from .checkpoint import _tree, state_hash
    from .fp32_j1_diagnostic import write_gradients
    from .native_adapter import native_lambda_forward

    model = trainer.model
    require(all(p.grad is None for p in model.parameters()), "Lambda inherited parameter gradients")
    budget.take("snapshot_restore")
    model.load_state_dict(snapshot, strict=True)
    _restore_rng(rng)
    restored = _tree(model.state_dict(), native=True)
    identity = state_hash(restored)
    require(identity == state_hash(snapshot) and rng_model_equal(rng, _capture_rng()), "Lambda starting state differs")
    before = buffer_snapshot(model)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    grad_scaler = torch.amp.GradScaler("cuda", init_scale=profile["amp"]["scale"])
    with Samples(baseline["uuid"]) as samples:
        pulse = _memory_checkpoint(baseline, profile, samples, root / "memory.jsonl", case)
        branches = native_lambda_forward(trainer, packet["prepared"], budget,
                                         after_traversal=pulse)
        true = branches[ARMS[0]]
        require(true.matching_sha256 == packet["prepared"].plan.sha256, "Lambda matching SHA changed")
        pooling_sha256 = state_hash(_tree((true.a_raw, true.n_raw), native=True))
        after = buffer_snapshot(model)
        require(all(int(after[n]["num_batches_tracked"] - b["num_batches_tracked"]) == 1
                    for n, b in before.items()) and all(bool(torch.isfinite(v).all()) for b in after.values() for v in b.values()),
                "Lambda A BN update or running buffers differ")
        data, observed = component_payloads(model, branches, grad_scaler, profile["amp"]["scale"], budget, pulse)
        require(buffers_equal(model, after) and not trainer.optimizer.state
                and state_hash(_tree(dict(model.named_parameters()), native=True))
                == state_hash({n: restored[n] for n, _ in model.named_parameters()}),
                "Lambda VJPs mutated parameters, optimizer or BN buffers")
        matching = true.matching_sha256
        del true, branches
        pulse("released")
    memory = pulse("end")
    estimated = sum(a.nbytes + 1024 for g in data.values() for a in g.values())
    _disk_bound(root, profile["max_output_bytes"], estimated)
    receipts = {name: write_gradients(root / f"{case['state']}_{case['step']}_{name}.npz",
                                      [(n, None) for n in arrays], arrays.values()) for name, arrays in data.items()}
    return {**case, "starting_state_sha256": identity, "rng_sha256": state_hash(rng),
            "record_sha256": packet["source_record_sha256"], "matching_sha256": matching,
            "a_post_bn_sha256": state_hash(_tree(after, native=True)), "pooling_sha256": pooling_sha256, "memory": memory,
            "components": observed, "gradients": receipts, "metrics": metrics(data)}


def _budget_counts(budget):
    return {name: budget.counts[name] for name in budget.limits}


def _audit_rows(root, rows, profile):
    from .fp32_fixed_tal import read_named_gradient

    domain = None
    for row in rows:
        data = {}
        for label in COMPONENTS:
            receipt = row["gradients"][label]
            expected = f"{row['state']}_{row['step']}_{label}.npz"
            require(receipt["file"] == expected, "Lambda gradient receipt refers to a different case")
            verify_receipt(root, receipt)
            data[label] = read_named_gradient(root, receipt)
        signature = [(k, v.shape, v.dtype.str) for k, v in data["main"].items()]
        require(domain is None or domain == signature, "Lambda parameter domain drifted across cases")
        domain = signature
        require(metrics(data) == row["metrics"], "Lambda gradient replay differs from the case metrics")
    return solve(rows, profile)


def _audit_calls(root, profile, approval_sha):
    from collections import Counter
    attempt_bytes = (root / "attempts.jsonl").read_bytes()
    require(attempt_bytes.endswith(b"\n"), "Torn lambda call ledger")
    lines = [json.loads(line) for line in attempt_bytes.splitlines()]
    counters = Counter()
    for row in lines:
        name = row["operation"]
        counters[name] += 1
        require(name in profile["limits"] and row["ordinal"] == counters[name] and row["approval_sha256"] == approval_sha,
                "Lambda call ledger identity differs")
    require({n: counters[n] for n in profile["limits"]} == profile["limits"], "Incomplete lambda call ledger")
    expected = ["snapshot_restore", "A", "N", "component_autograd", "component_autograd", "component_autograd"]
    cases = [({"state": state, "step": step}, name) for state, step in case_order(profile) for name in expected]
    actual = [(row["case"], row["operation"]) for row in lines if row["case"] is not None]
    require(actual == cases, "Unexpected lambda case call sequence")


def _audit_memory(root, rows, profile):
    samples = [json.loads(line) for line in (root / "memory.jsonl").read_bytes().splitlines()]
    require([r["phase"] for r in samples[:2]] == ["setup", "setup_end"], "Lambda setup telemetry missing")
    phases = ("A", "N", *COMPONENTS, "released", "end")
    expected = [(row["state"], row["step"], phase) for row in rows for phase in phases]
    require([(r["state"], r["step"], r["phase"]) for r in samples[2:]] == expected,
            "Lambda graph phase telemetry missing")
    for sample in samples:
        evidence = memory_evidence(**{key: sample[key] for key in
            ("total", "free_before", "sampled_minimum_free", "peak_allocated", "peak_reserved")},
            margin=profile["memory_margin_bytes"])
        require(evidence["passes"] and all(sample.get(k) == v for k, v in evidence.items()),
                "Lambda memory evidence differs")
    ends = (r for r in samples if r["phase"] == "end")
    require(all(all(sample.get(k) == v for k, v in row["memory"].items())
                for sample, row in zip(ends, rows, strict=True)), "Lambda case memory receipt differs")


def run(permit, profile, smoke_profile, protocol):
    require(isinstance(permit, Permit) and permit.stage == "calibrate_amp"
            and permit.document["profile_sha256"] == digest(profile), "Independent AMP calibration permit required")
    from .protocol import validate_protocol
    from .fp32_j1_diagnostic import configure_j1_workspace, j1_setup_metadata

    validate_protocol(protocol)
    require(protocol["method"]["state_head"]["seed_namespace"] == profile["head_namespace"], "Lambda head seed differs")
    root = permit.output
    configure_j1_workspace(root)
    import torch
    from .amp_packets import lambda_packet_sources
    from .amp_smoke import Samples, _capture_rng, isolated_io, resource_preflight
    from .checkpoint import _tree
    from .native_adapter import INITIAL_NATIVE, INITIAL_PROJECTION, RetainedRunLease, _legacy_state_hash, native_trainer_factory
    from .model import native_state_dict
    case = None

    def reserve(name, ordinal):
        _append(root / "attempts.jsonl", {"operation": name, "ordinal": ordinal, "case": case,
                                        "approval_sha256": permit.sha256})

    budget = Budget(profile["limits"], reserve=reserve)
    rows = []
    with RetainedRunLease(root / "run.lock", {"approval_sha256": permit.sha256}, create=True) as lease:
        try:
            sources = lambda_packet_sources(permit, profile, smoke_profile)
            baseline = resource_preflight(permit.document["gpu_uuid"])
            require(baseline["name"] == "NVIDIA GeForce RTX 3080 Ti" and baseline["total"] == 12 * 1024**3,
                    "Lambda GPU differs from the approved 12 GiB topology")
            config, context = j1_setup_metadata(root)
            require(sha256(config["weight"]) == profile["states"][0]["sha256"], "Fresh COCO file identity differs")
            with isolated_io(root):
                history = _history(profile, budget)
                packets = {}
                for spec in profile["cases"]:
                    step = spec["step"]
                    budget.take("prepared_packet_load")
                    packets[step] = sources[step].load(step)
                    require(packets[step]["source_record_sha256"] == spec["record_sha256"], "Lambda input mismatch")
                require(not torch.cuda.is_initialized(), "CUDA began before CPU input identity checks completed")
                budget.take("cuda_init")
                torch.cuda.init()
                torch.cuda.reset_peak_memory_stats()
                with Samples(baseline["uuid"]) as samples:
                    pulse = _memory_checkpoint(baseline, profile, samples, root / "memory.jsonl", {})
                    trainer = native_trainer_factory(context, config, protocol, root / "trainer", ARMS[0],
                                                     lease=lease, engineering=permit, budget=budget)
                    pulse("setup")
                pulse("setup_end")
                require(trainer.amp and torch.cuda.device_count() == 1
                        and torch.cuda.get_device_name(0) == baseline["name"]
                        and torch.get_autocast_dtype("cuda") == torch.float16
                        and torch.backends.cuda.matmul.allow_tf32 == profile["amp"]["matmul_tf32"]
                        and torch.backends.cudnn.allow_tf32 == profile["amp"]["cudnn_tf32"],
                        "Effective AMP precision controls differ")
                model = trainer.model
                model.train()
                fresh = _tree(model.state_dict(), native=True)
                native = native_state_dict(model)
                projection = {n: t for n, t in fresh.items() if n.startswith("region_projection.")}
                head = {n: t for n, t in fresh.items() if n.startswith("state_head.")}
                require(_legacy_state_hash(native) == INITIAL_NATIVE and _legacy_state_hash(projection) == INITIAL_PROJECTION
                        and _legacy_state_hash({n: t for n, t in fresh.items() if n not in head})
                        == profile["states"][0]["master_sha256"] and len(head) == 1,
                        "Fresh native master, projection or head differs")
                del native
                rng = _capture_rng()
                snapshots = {"fresh": fresh, **{name: {**state, **head} for name, state in history.items()}}
                from ultralytics.utils.tal import TaskAlignedAssigner
                tal_forward = TaskAlignedAssigner._forward

                def require_gpu_tal(assigner, *args):
                    require(args[0].device.type == "cuda", "Native TAL attempted CPU fallback after GPU failure")
                    return tal_forward(assigner, *args)

                with ExitStack() as stack:
                    stack.enter_context(patch.object(TaskAlignedAssigner, "_forward", require_gpu_tal))
                    stack.enter_context(patch.object(torch.autograd, "backward", lambda *_a, **_k: budget.take("joint_backward")))
                    stack.enter_context(patch.object(trainer.optimizer, "step", lambda *_a, **_k: budget.take("optimizer_update")))
                    stack.enter_context(patch.object(trainer.ema, "update", lambda *_a, **_k: budget.take("EMA_update")))
                    for state, step in case_order(profile):
                        case = {"state": state, "step": step}
                        row = _observe(trainer, packets[step], snapshots[state], rng, case, budget, profile, baseline, root)
                        rows.append(row)
                        write_json_exclusive(root / f"case_{state}_{step}.json", row)
                        gc.collect()
                        torch.cuda.empty_cache()
                _audit_calls(root, profile, permit.sha256)
                _audit_memory(root, rows, profile)
                candidate = _audit_rows(root, rows, profile)
                bindings = {name: permit.document[name] for name in ("train_packets", "lambda_packets", "amp_feasibility")}
                artifacts = [root / name for name in ("attempts.jsonl", "memory.jsonl")]
                artifacts.extend(root / f"case_{row['state']}_{row['step']}.json" for row in rows)
                summary = {"status": "AMP_LAMBDA_CANDIDATE_PENDING_REVIEW", "profile_sha256": digest(profile),
                           "approval_sha256": permit.sha256, "code_commit": permit.document["code_commit"],
                           "counts": _budget_counts(budget), "rows": rows, "candidate": candidate,
                           "input_bindings": bindings, "precision": profile["amp"], "weight_sources": profile["states"],
                           "lambda_state": None, "formal_training_authorized": False,
                           "evidence": [relative_receipt(root, path) for path in artifacts]}
                summary_bytes = len((json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False,
                                                allow_nan=False) + "\n").encode())
                _disk_bound(root, profile["max_output_bytes"], summary_bytes)
                write_json_exclusive(root / "lambda_result.json", summary)
                fsync_directory(root)
                return summary
        except BaseException as exc:
            hold = {"status": "AMP_LAMBDA_HOLD", "reason": str(exc), "case": case, "completed_cases": len(rows),
                    "counts": _budget_counts(budget), "approval_sha256": permit.sha256, "profile_sha256": digest(profile),
                    "lambda_state": None, "formal_training_authorized": False}
            write_json_exclusive(root / "hold.json", hold)
            raise


def audit(path, profile):
    path = Path(path).resolve(strict=True)
    root = path.parent
    result = json.loads(path.read_bytes())
    require(result["status"] == "AMP_LAMBDA_CANDIDATE_PENDING_REVIEW" and not (root / "hold.json").exists()
            and result["profile_sha256"] == digest(profile) and result["counts"] == profile["limits"],
            "Lambda run is not a complete matching candidate")
    for receipt in result["evidence"]:
        verify_receipt(root, receipt)
    _audit_calls(root, profile, result["approval_sha256"])
    _audit_memory(root, result["rows"], profile)
    candidate = _audit_rows(root, result["rows"], profile)
    require(candidate == result["candidate"], "Replayed shared lambda candidate differs")
    return {"status": "AMP_LAMBDA_AUDIT_PASS", "candidate": candidate, "lambda_state": None}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("describe", "extract-cache", "prepare-lambda-train", "calibrate-amp", "audit"))
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--historical-dir", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    profile = calibration_profile(repo)
    if args.operation == "describe":
        report = {**profile, "profile_sha256": digest(profile)}
    elif args.operation == "extract-cache":
        from .amp_packets import export_cached_members
        require(args.archive and args.output, "Provide the frozen archive and a new local extraction directory")
        export_cached_members(args.archive, args.output, cached=CACHE_MEMBERS)
        report = {"status": "LAMBDA_R5_A_CACHE_EXTRACTED", "members": len(CACHE_MEMBERS)}
    elif args.operation == "audit":
        require(args.result, "Provide lambda_result.json")
        report = audit(args.result, profile)
    else:
        require(args.approval and args.approval_sha256 and args.output, "Independent stage approval required")
        stage = args.operation.replace("-", "_")
        permit = Permit(args.approval, args.approval_sha256, stage=stage, profile=profile,
                        code=checked_commit(repo), output=args.output)
        smoke = case_profile(repo)
        _, protocol = load_storage_profile(repo / "configs/exp18/runtime_storage_v2_h200.json", repo)
        if stage == "prepare_lambda_train":
            from .amp_packets import prepare_lambda_train
            require(args.historical_dir, "Provide the bound directory with four exact R5 A packet files")
            report = prepare_lambda_train(permit, profile, smoke, protocol, args.historical_dir)
        else:
            report = run(permit, profile, smoke, protocol)
        report = {"status": report["status"], "output": str(args.output)}
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
