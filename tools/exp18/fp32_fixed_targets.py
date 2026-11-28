"""One J1 batch with identical FP32 supervision at the native YOLO loss inputs."""

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from .amp_gate import Budget, Permit, fixed_targets_profile, memory_evidence, read_bound_json
from .amp_packets import SealedPackets
from .amp_smoke import Samples, isolated_io, resource_preflight
from .common import digest, require, sha256, write_json_exclusive
from .engineering3080 import checked_commit
from .fp32_fixed_tal import assignment_summary, compare_named_gradients, fixed_positive_assignment, read_named_gradient
from .fp32_j1_diagnostic import configure_j1_workspace, initialize_j1, j1_setup_metadata, read_profile, write_gradients
from .fp32_numerical import allocator_observation, component, precision_scope
from .storage_journal import fsync_directory
from .storage_policy import load_storage_profile

TAL_FIELDS = ("labels", "boxes_xyxy", "scores", "foreground_mask", "target_gt_index")
LOSS_SOURCE_SHA = "dbda30466bcef7f2513699c7a187c4210eb1961d33e3072e3b83ed7206b1d349"
TAL_SOURCE_SHA = "41038cf3793481d90c04dc5c69f2d0dcf1c1c08c664c32298fe55dadfa7b1fb2"


@contextmanager
def fixed_supervision(criterion, supply):
    """Inject only targets and capture the exact values consumed by the native losses."""
    import torch
    from ultralytics.utils import loss as native_loss
    observed = {}
    targets = ()
    score_cast = {}
    original_bbox2dist = native_loss.bbox2dist

    def record(**values):
        require(not observed.keys() & values.keys(), "Native criterion consumed a target more than once")
        observed.update({name: tensor.detach().cpu().clone() for name, tensor in values.items()})

    def assign(*args):
        nonlocal targets
        require(not targets, "Expected one target load per precision")
        with torch.no_grad():
            targets = supply(*args)
        require(len(targets) == len(TAL_FIELDS) and targets[2].dtype == targets[1].dtype == torch.float32
                and targets[2].shape == args[0].shape and targets[1].shape == args[1].shape
                and all(t.device == args[0].device and not t.requires_grad for t in targets),
                "Fixed TAL target shape, dtype or device differs")
        record(**dict(zip(TAL_FIELDS, targets, strict=True)))
        return targets

    def bce(_module, args):
        prediction, incoming = args
        scores = targets[2]
        require(incoming.shape == scores.shape and incoming.dtype == prediction.dtype,
                "Native BCE target interface differs")
        score_cast.update(native_dtype=str(incoming.dtype), shared_dtype=str(scores.dtype))
        record(bce_scores=scores)
        # Leave the prediction and autocast untouched. Skip the native target downcast.
        return prediction, scores

    def bbox(_module, args):
        _, _, points, boxes, scores, normalizer, foreground, image_size, stride = args
        require(scores is targets[2] and foreground is targets[3]
                and boxes.dtype == torch.float32 and isinstance(normalizer, torch.Tensor),
                "Native regression supervision interface differs")
        record(box_grid=boxes, score_normalizer=normalizer, anchor_grid=points.float(),
               image_size=image_size.float(), stride=stride.float())

    def distances(*args, **kwargs):
        values = original_bbox2dist(*args, **kwargs)
        require(values.dtype == torch.float32, "DFL targets were downcast")
        record(dfl_foreground=values[targets[3]])
        return values

    bce_hook = criterion.bce.register_forward_pre_hook(bce)
    bbox_hook = criterion.bbox_loss.register_forward_pre_hook(bbox)
    try:
        with patch.object(criterion.assigner, "forward", assign), patch.object(native_loss, "bbox2dist", distances):
            yield observed, score_cast
    finally:
        bbox_hook.remove()
        bce_hook.remove()


def _capture_on_frozen_edges(assigner, original, discrete, expected, budget, args):
    import torch
    inner = assigner._forward

    def device_only(*values):
        require(values[0].device.type == "cuda", "TAL attempted CPU fallback after GPU OOM")
        return inner(*values)

    budget.take("TAL")
    with fixed_positive_assignment(assigner, *discrete), patch.object(assigner, "_forward", device_only):
        output = original(*args)
    require(assignment_summary(output) == expected and torch.equal(output[3].cpu(), discrete[0])
            and torch.equal(output[4].cpu(), discrete[1]), "FP32 continuous targets differ from the sealed reference")
    return output


def _observe(trainer, packet, initial, rng, profile, budget, baseline, history, prior, root, precision, discrete,
             reference=None):
    import numpy as np
    import torch
    from .amp_smoke import _capture_rng, _restore_rng
    from .bn import buffer_snapshot, buffers_equal
    from .checkpoint import _tree, state_hash

    model = trainer.model
    model.train()
    model.load_state_dict(initial, strict=True)
    _restore_rng(rng)
    start = {"weights_and_bn_sha256": state_hash(_tree(model.state_dict(), native=True)),
             "rng_sha256": state_hash(_capture_rng()), "input_record_sha256": packet["source_record_sha256"]}
    require(start == history["start"] == prior["start"] and all(p.grad is None for p in model.parameters()),
            "2071 pre-state differs")
    before = buffer_snapshot(model)
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    parameters = tuple(p for _, p in named)
    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    criterion = model.criterion
    assigner = criterion.assigner
    original = assigner.forward

    def supply(*args):
        if reference is None:
            return _capture_on_frozen_edges(assigner, original, discrete, prior["fixed_TAL"], budget, args)
        budget.take("frozen_assigner_replay")
        return tuple(reference[name].to(args[0].device) for name in TAL_FIELDS)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocation = {"before_A": allocator_observation()}
    with precision_scope(trainer, precision), Samples(baseline["uuid"]) as samples:
        controls = {"amp": trainer.amp, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "cudnn_tf32": torch.backends.cudnn.allow_tf32}
        require(controls == history["controls"] == prior["controls"], "2071 effective precision controls differ")
        with torch.autocast("cuda", enabled=trainer.amp), fixed_supervision(criterion, supply) as observed:
            batch = {k: v.to(trainer.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                     for k, v in packet["prepared"].batch.items()}
            batch["img"] = batch["img"].float() / 255.
            budget.take("A")
            predictions = model(batch["img"])
            budget.take("yolo_loss")
            loss_vector, breakdown = model.loss(batch, preds=predictions)
            loss = loss_vector.sum()
        targets, score_cast = observed
        loss_value = float(loss.detach())
        loss_items = {key: float(value.detach()) for key, value in breakdown.items()}
        require(math.isfinite(loss_value) and all(math.isfinite(value) for value in loss_items.values()),
                "Nonfinite fixed-target loss")
        require(set(targets) == {*TAL_FIELDS, "bce_scores", "box_grid", "score_normalizer", "anchor_grid",
                                  "image_size", "stride", "dfl_foreground"}
                and all(bool(torch.isfinite(value).all()) for value in targets.values())
                and torch.equal(targets["bce_scores"], targets["scores"]), "Native supervision capture differs")
        if reference is None:
            require(loss_value == prior["fixed_loss"] and score_cast["native_dtype"] == "torch.float32",
                    "Fixed-target FP32 YOLO loss differs from the sealed reference")
        else:
            require(reference.keys() == targets.keys() and all(
                reference[k].dtype == v.dtype and torch.equal(reference[k], v) for k, v in targets.items()),
                "FP32 and AMP consumed different supervision")
        after = buffer_snapshot(model)
        require(before.keys() == after.keys() and all(
            int(after[n]["num_batches_tracked"] - v["num_batches_tracked"]) == 1 for n, v in before.items())
            and state_hash(_tree(after, native=True)) == history["shared"]["BN"], "2071 post-forward BN identity differs")
        allocation["after_A_and_loss"] = allocator_observation()
        del predictions, breakdown, loss_vector, batch
        values = component(loss, parameters, budget, retain_graph=False)
        arrays = [np.zeros(p.shape, dtype=np.float32) if g is None else g.detach().cpu().numpy().copy()
                  for p, g in zip(parameters, values, strict=True)]
        domain = digest([(n, list(p.shape), str(p.dtype), g is not None)
                         for (n, p), g in zip(named, values, strict=True)])
        require(domain == prior["parameter_domain_sha256"] and all(
            a.dtype == np.float32 and np.isfinite(a).all() for a in arrays), "Gradient domain or finite check differs")
        del loss, values
        require(buffers_equal(model, after) and all(p.grad is None for p in model.parameters())
                and not trainer.optimizer.state and state_hash(_tree(dict(model.named_parameters()), native=True))
                == state_hash({n: initial[n] for n, _ in model.named_parameters()}), "VJP mutated model or optimizer")
        allocation["after_YOLO_VJP"] = allocator_observation()
        torch.cuda.synchronize()
    memory = memory_evidence(total=baseline["total"], free_before=baseline["free"], sampled_minimum_free=min(samples.values),
                             peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                             margin=profile["memory_margin_bytes"])
    gradient = write_gradients(root / f"{precision}_fixed_targets.npz", named, arrays)
    row = {"precision": precision, "start": start, "controls": controls, "loss": loss_value,
           "loss_items_unscaled_by_batch": loss_items, "score_cast": score_cast, "memory": memory,
           "allocator_phases": allocation, "bn_layers": len(after), "post_bn_sha256": history["shared"]["BN"],
           "parameter_domain_sha256": domain, "gradient": gradient,
           "target_sha256": {key: state_hash(value) for key, value in targets.items()}}
    write_json_exclusive(root / f"{precision}_fixed_targets.json", row)
    require(memory["passes"], "Fixed-target diagnostic crossed 1 GiB memory margin")
    if reference is None:
        require(gradient["sha256"] == prior["gradient_files"]["native"]["sha256"], "FP32 YOLO gradient changed")
    return row, targets


def compare_with_prior(root, rows, prior_root, prior):
    fp32, amp = (read_named_gradient(root, row["gradient"]) for row in rows)
    previous_amp = read_named_gradient(prior_root, prior["rows"][1]["gradient_files"]["fixed"])
    comparison = compare_named_gradients(fp32, previous_amp, amp)
    require(all(comparison[name]["native"] == row["fixed"] for name, row in prior["metrics"].items()),
            "Sealed fixed-discrete baseline failed offline reproduction")
    return {name: {"fixed_discrete": row["native"], "fixed_targets": row["fixed"],
                   "amp_target_intervention": row["amp_intervention"],
                   "relative_error_reduction_fraction": row["relative_error_reduction_fraction"]}
            for name, row in comparison.items()}


def run(permit, profile, amp, protocol):
    require(permit.stage == "fp32_fixed_targets" and permit.document["profile_sha256"] == digest(profile),
            "Independent fixed-target permit required")
    import numpy as np
    from .native_adapter import RetainedRunLease
    from .protocol import validate_protocol
    validate_protocol(protocol)
    def binding(name):
        row = permit.document[name]
        return read_bound_json(row["path"], row["sha256"])
    prior = binding("fixed_tal_result")
    history = binding("j1_result")
    prior_root = Path(permit.document["fixed_tal_result"]["path"]).parent
    fp32_discrete = prior["rows"][0]["frozen_discrete_TAL"]
    discrete_path = prior_root / fp32_discrete["file"]
    require(sha256(discrete_path) == fp32_discrete["sha256"], "Sealed discrete TAL bytes changed")
    with np.load(discrete_path, allow_pickle=False) as archive:
        frozen = tuple(archive[k] for k in TAL_FIELDS[3:])
    source = permit.document["train_packets"]
    packets = SealedPackets(source["path"], source["sha256"], amp, steps=(2071,))
    baseline = resource_preflight(permit.document["gpu_uuid"])
    root = permit.output
    configure_j1_workspace(root)
    log = root / "attempts.jsonl"
    with log.open("xb") as stream:
        os.fsync(stream.fileno())
    stage = "setup"
    def reserve(name, ordinal):
        with log.open("ab") as stream:
            stream.write((json.dumps({"operation": name, "ordinal": ordinal, "stage": stage,
                                      "approval_sha256": permit.sha256}, sort_keys=True) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
    budget = Budget(profile["limits"], reserve=reserve)
    with RetainedRunLease(root / "run.lock", {"approval_sha256": permit.sha256}, create=True) as lease:
        try:
            import torch
            config, context = j1_setup_metadata(root)
            with isolated_io(root):
                from ultralytics.utils import loss as native_loss, tal
                require(sha256(Path(native_loss.__file__)) == LOSS_SOURCE_SHA and sha256(Path(tal.__file__)) == TAL_SOURCE_SHA,
                        "Native YOLO loss or TAL source bytes changed")
                budget.take("prepared_packet_load")
                packet = packets.load(2071)
                require(not torch.cuda.is_initialized() and packet["native"]["images"] == 32, "Sealed Batch32 identity differs")
                trainer, initial, rng = initialize_j1(permit, profile, protocol, budget, lease, baseline, config, context)
                rows, reference = [], None
                discrete = tuple(torch.from_numpy(a) for a in frozen)
                for stage, h, p in zip(profile["precisions"], history["rows"], prior["rows"], strict=True):
                    require(stage == h["precision"] == p["precision"], "2071 receipt order differs")
                    row, targets = _observe(trainer, packet, initial, rng, profile, budget, baseline, h, p, root,
                                            stage, discrete, reference)
                    rows.append(row)
                    if reference is None:
                        reference = targets
                        target_bytes = root / "fp32_supervision.npz"
                        with target_bytes.open("xb") as stream:
                            np.savez_compressed(stream, **{key: value.numpy() for key, value in reference.items()})
                            stream.flush()
                            os.fsync(stream.fileno())
                    gc.collect()
                    torch.cuda.empty_cache()
                require(rows[0]["start"] == rows[1]["start"] and rows[0]["target_sha256"] == rows[1]["target_sha256"],
                        "Parity proof differs")
                metrics = compare_with_prior(root, rows, prior_root, prior)
                counts = {k: budget.counts[k] for k in profile["limits"]}
                require(counts == profile["limits"] and sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
                        < profile["max_output_bytes"], "Fixed-target call or disk budget differs")
                report = {"status": "FP32_NUMERICAL_HOLD", "diagnostic_complete": True, "step": 2071, "arm": "j1",
                          "approval_sha256": permit.sha256, "profile_sha256": digest(profile), "rows": rows, "counts": counts,
                          "metrics": metrics, "tolerance": profile["tolerance"], "lambda_state": None,
                          "formal_training_authorized": False,
                          "supervision": {"file": target_bytes.name, "bytes": target_bytes.stat().st_size,
                                          "sha256": sha256(target_bytes)}}
                write_json_exclusive(root / "fixed_targets.json", report)
                fsync_directory(root)
                return report
        except BaseException as exc:
            write_json_exclusive(root / "hold.json", {"status": "FP32_NUMERICAL_HOLD", "diagnostic_complete": False,
                "phase": stage, "reason": str(exc), "kind": type(exc).__name__, "approval_sha256": permit.sha256,
                "counts": {k: budget.counts[k] for k in profile["limits"]}})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("describe", "run"))
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    amp, _ = read_profile(repo)
    profile = fixed_targets_profile(amp)
    if args.operation == "describe":
        print(json.dumps({**profile, "profile_sha256": digest(profile)}, sort_keys=True, indent=2))
        return 0
    require(args.approval and args.approval_sha256 and args.output, "Independent fixed-target approval is required")
    permit = Permit(args.approval, args.approval_sha256, stage="fp32_fixed_targets", profile=profile,
                    code=checked_commit(repo), output=args.output)
    _, protocol = load_storage_profile(repo / "configs/exp18/runtime_storage_v2_h200.json", repo)
    result = run(permit, profile, amp, protocol)
    print(json.dumps({"status": result["status"], "diagnostic_complete": True, "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
