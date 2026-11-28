"""One sealed J1 batch, native TAL versus the FP32 discrete positive assignment."""

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from .amp_gate import Budget, Permit, fixed_tal_profile, memory_evidence, read_bound_json
from .amp_packets import SealedPackets
from .amp_smoke import Samples, isolated_io, resource_preflight
from .common import digest, require, sha256, write_json_exclusive
from .engineering3080 import checked_commit
from .fp32_j1_diagnostic import configure_j1_workspace, initialize_j1, j1_setup_metadata, read_profile, write_gradients
from .fp32_numerical import allocator_observation, component, precision_scope
from .storage_journal import fsync_directory
from .storage_policy import load_storage_profile


@contextmanager
def fixed_positive_assignment(assigner, foreground, gt_index):
    """Feed fixed discrete edges to the native scoring and target normalizer."""
    import torch
    require(foreground.dtype == torch.bool and gt_index.dtype == torch.long and foreground.shape == gt_index.shape,
            "FP32 TAL discrete assignment type or shape differs")
    def get_positions(pd_scores, pd_boxes, gt_labels, gt_boxes, anchors, mask_gt):
        f, idx = foreground.to(pd_scores.device), gt_index.to(pd_scores.device)
        require(f.shape == pd_scores.shape[:2] and int(idx.min()) >= 0 and int(idx.max()) < gt_boxes.shape[1],
                "FP32 TAL edges cannot map to the active anchors and GT")
        edges = torch.zeros((f.shape[0], gt_boxes.shape[1], f.shape[1]), dtype=torch.bool, device=f.device)
        edges.scatter_(1, idx.unsqueeze(1), f.unsqueeze(1))
        candidates = assigner.select_candidates_in_gts(anchors, gt_boxes, mask_gt) * mask_gt
        require(not bool((edges & ~candidates.bool()).any()), "FP32 TAL edge is outside the native scoring domain")
        align, overlaps = assigner.get_box_metrics(pd_scores, pd_boxes, gt_labels, gt_boxes, candidates)
        return edges, align, overlaps

    def select_positions(edges, _overlaps, _n_max_boxes, _alignment):
        return gt_index.to(edges.device), foreground.to(edges.device), edges

    with patch.object(assigner, "get_pos_mask", get_positions), patch.object(assigner, "select_highest_overlaps", select_positions):
        yield


def assignment_summary(record):
    from .checkpoint import state_hash
    foreground, index, scores = (record[i].detach().cpu() for i in (3, 4, 2))
    return {"foreground": int(foreground.sum()), "foreground_sha256": state_hash(foreground),
            "foreground_gt_sha256": state_hash(index[foreground]), "scores_sha256": state_hash(scores.float())}


def save_assignment(root, foreground, index):
    import numpy as np
    path = root / "fp32_discrete_assignment.npz"
    with path.open("xb") as stream:
        np.savez(stream, foreground_mask=foreground.numpy(), target_gt_index=index.numpy())
        stream.flush()
        os.fsync(stream.fileno())
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}


def _observe(trainer, packet, initial, rng, profile, budget, baseline, history, root, precision, frozen=None):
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
    require(start == history["start"] and all(p.grad is None for p in model.parameters()), "2071 pre-state differs")
    before = buffer_snapshot(model)
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    parameters = tuple(p for _, p in named)
    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    assigner = model.criterion.assigner
    original, inner_forward = assigner.forward, assigner._forward

    def counted_forward(*args):
        budget.take("TAL")
        return original(*args)

    def gpu_forward(*args):
        require(args[0].device.type == "cuda", "TAL attempted CPU fallback after GPU OOM")
        return inner_forward(*args)

    def native_criterion(batch, predictions):
        calls = []
        def capture(_module, args, result):
            calls.append((args, result))
        hook = assigner.register_forward_hook(capture)
        try:
            budget.take("yolo_loss")
            loss = model.loss(batch, preds=predictions)[0].sum()
        finally:
            hook.remove()
        require(len(calls) == 1, "YOLO criterion did not call TAL exactly once")
        args, assignment = calls[0]
        return loss, args, assignment

    def capture_gradient(loss, *, retain_graph):
        values = component(loss, parameters, budget, retain_graph=retain_graph)
        arrays = [np.zeros(p.shape, dtype=np.float32) if g is None else g.detach().cpu().numpy().copy()
                  for p, g in zip(parameters, values, strict=True)]
        require(all(a.dtype == np.float32 and np.isfinite(a).all() for a in arrays), "Nonfinite or non-FP32 YOLO gradient")
        return arrays, [g is not None for g in values]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocation = {"before_A": allocator_observation()}
    with (precision_scope(trainer, precision), patch.object(assigner, "forward", counted_forward),
          patch.object(assigner, "_forward", gpu_forward), Samples(baseline["uuid"]) as samples):
        controls = {"amp": trainer.amp, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                    "cudnn_tf32": torch.backends.cudnn.allow_tf32}
        require(controls == history["controls"], "2071 effective precision controls differ")
        with torch.autocast("cuda", enabled=trainer.amp):
            batch = {key: value.to(trainer.device, non_blocking=True) if isinstance(value, torch.Tensor) else value
                     for key, value in packet["prepared"].batch.items()}
            batch["img"] = batch["img"].float() / 255.
            budget.take("A")
            predictions = model(batch["img"])
            native, args, native_assignment = native_criterion(batch, predictions)
            native_summary = assignment_summary(native_assignment)
            require(native_summary == history["assignment"] and float(native.detach()) == history["loss"]["yolo"],
                    "Native 2071 YOLO/TAL differs from the bound diagnostic")
            if precision == "fp32":
                frozen = (native_assignment[3].cpu(), native_assignment[4].cpu())
                with fixed_positive_assignment(assigner, *frozen):
                    replay = assigner(*args)
                require(all(x.dtype == y.dtype and torch.equal(x, y)
                            for x, y in zip(native_assignment, replay, strict=True)), "FP32 TAL replay is not bitwise native")
                del replay
            del args, native_assignment
        after = buffer_snapshot(model)
        require(before.keys() == after.keys() and all(int(after[n]["num_batches_tracked"]-v["num_batches_tracked"]) == 1
                for n, v in before.items()) and state_hash(_tree(after, native=True)) == history["shared"]["BN"],
                "2071 post-forward BN identity differs")
        allocation["after_A_and_native_loss"] = allocator_observation()
        values, presence = capture_gradient(native, retain_graph=precision == "amp")
        native_loss = float(native.detach())
        del native
        allocation["after_native_YOLO_VJP"] = allocator_observation()
        payloads = {"native": values}
        fixed_summary, fixed_loss = native_summary, native_loss
        if precision == "amp":
            with torch.autocast("cuda", enabled=True), fixed_positive_assignment(assigner, *frozen):
                fixed, args, assigned = native_criterion(batch, predictions)
                fixed_summary = assignment_summary(assigned)
                require(torch.equal(assigned[3].cpu(), frozen[0]) and torch.equal(assigned[4].cpu(), frozen[1]),
                        "AMP fixed TAL did not reuse the FP32 foreground and GT indices")
                del args, assigned
            fixed_loss = float(fixed.detach())
            require(math.isfinite(fixed_loss), "Nonfinite fixed TAL loss")
            payloads["fixed"], fixed_presence = capture_gradient(fixed, retain_graph=False)
            require(fixed_presence == presence, "Fixed TAL changed YOLO parameter domain")
            del fixed
            allocation["after_fixed_YOLO_VJP"] = allocator_observation()
        del predictions, batch
        require(buffers_equal(model, after), "Fixed TAL or VJP changed BN buffers")
        require(all(p.grad is None for p in model.parameters()) and not trainer.optimizer.state and
                state_hash(_tree(dict(model.named_parameters()), native=True)) ==
                state_hash({n: initial[n] for n, _ in model.named_parameters()}), "Fixed TAL changed weights or optimizer")
        allocation["after_release"] = allocator_observation()
        torch.cuda.synchronize()
    memory = memory_evidence(total=baseline["total"], free_before=baseline["free"], sampled_minimum_free=min(samples.values),
                             peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                             margin=profile["memory_margin_bytes"])
    row = {"precision":precision,"start":start,"controls":controls,"native_loss":native_loss,"fixed_loss":fixed_loss,
           "native_TAL":native_summary,"fixed_TAL":fixed_summary,"fp32_replay_bitwise":precision=="fp32",
           "memory":memory,"allocator_phases":allocation,"bn_layers":len(after),
           "parameter_domain_sha256":digest([(n,list(p.shape),str(p.dtype),exists) for (n,p),exists in zip(named,presence,strict=True)]),
           "gradient_files":{name:write_gradients(root/f"{precision}_{name}.npz",named,data) for name,data in payloads.items()}}
    if precision == "fp32":
        row["frozen_discrete_TAL"] = save_assignment(root, *frozen)
    write_json_exclusive(root/f"{precision}_fixed_tal.json",row)
    require(memory["passes"], "Fixed TAL diagnostic crossed 1 GiB memory margin")
    return row, frozen


def read_named_gradient(root, receipt):
    import numpy as np
    path = root / receipt["file"]
    require(path.stat().st_size == receipt["bytes"] and sha256(path) == receipt["sha256"], "Gradient file identity differs")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def compare_named_gradients(reference, amp_before, amp_after):
    """Use the frozen R4-C v3 reducer for a paired intervention."""
    import numpy as np
    from diagnostics.exp17_j2_r4c_v3.analyze import compare
    arrays = (reference, amp_before, amp_after)
    names = list(reference)
    require(all(list(a) == names and all(v.dtype == np.float32 and v.shape == reference[n].shape and np.isfinite(v).all()
                for n,v in a.items()) for a in arrays), "Gradient parameter names, shape or dtype differs")
    def layer(name):
        return int(name.split(".")[1]) if name.startswith("model.") else -1
    selection = {"all":names,"backbone":[n for n in names if 0<=layer(n)<=10],"neck":[n for n in names if 11<=layer(n)<=16],
                 "neck16":[n for n in names if layer(n)==16]}
    results = {}
    for domain, keys in selection.items():
        fp32, amp, fixed = (np.concatenate([values[n].ravel() for n in keys]).astype(np.float64)
                            for values in arrays)
        native, controlled = compare(fp32,amp), compare(fp32,fixed)
        results[domain] = {"native":native, "fixed":controlled, "amp_intervention":compare(amp,fixed),
                           "relative_error_reduction_fraction":1.-controlled["delta_L2"]/native["delta_L2"] if native["delta_L2"] else None}
    return results


def compare_payloads(root, rows):
    arrays = {(row["precision"], condition): read_named_gradient(root, receipt)
              for row in rows for condition, receipt in row["gradient_files"].items()}
    require(set(arrays) == {("fp32","native"),("amp","native"),("amp","fixed")}, "Fixed TAL gradient matrix differs")
    return compare_named_gradients(arrays["fp32", "native"], arrays["amp", "native"], arrays["amp", "fixed"])


def run(permit, profile, amp, protocol):
    require(permit.stage=="fp32_fixed_tal" and permit.document["profile_sha256"]==digest(profile), "Independent fixed TAL permit required")
    from .native_adapter import RetainedRunLease
    from .protocol import validate_protocol
    validate_protocol(protocol)
    source = permit.document["train_packets"]
    packets = SealedPackets(source["path"],source["sha256"],amp,steps=(2071,))
    previous = permit.document["j1_result"]
    previous = read_bound_json(previous["path"],previous["sha256"])
    baseline = resource_preflight(permit.document["gpu_uuid"])
    root = permit.output
    configure_j1_workspace(root)
    log = root / "attempts.jsonl"
    with log.open("xb") as stream:
        os.fsync(stream.fileno())
    stage = "setup"
    def reserve(name, ordinal):
        with log.open("ab") as stream:
            stream.write((json.dumps({"operation":name,"ordinal":ordinal,"stage":stage,"approval_sha256":permit.sha256},sort_keys=True)+"\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
    budget = Budget(profile["limits"],reserve=reserve)
    with RetainedRunLease(root/"run.lock",{"approval_sha256":permit.sha256},create=True) as lease:
        try:
            import torch
            config, context = j1_setup_metadata(root)
            with isolated_io(root):
                budget.take("prepared_packet_load")
                packet = packets.load(2071)
                require(not torch.cuda.is_initialized() and packet["native"]["images"]==32,"Sealed Batch32 identity differs")
                trainer, initial, rng = initialize_j1(permit,profile,protocol,budget,lease,baseline,config,context)
                seen, frozen = [], None
                for stage, history in zip(profile["precisions"],previous["rows"],strict=True):
                    require(history["precision"]==stage,"History case order differs")
                    row, frozen = _observe(trainer,packet,initial,rng,profile,budget,baseline,history,root,stage,frozen)
                    seen.append(row)
                    gc.collect()
                    torch.cuda.empty_cache()
                require(seen[0]["start"] == seen[1]["start"] and seen[0]["parameter_domain_sha256"] == seen[1]["parameter_domain_sha256"],
                        "Fixed TAL paired state or domain differs")
                comparison = compare_payloads(root,seen)
                for name, row in comparison.items():
                    expected = previous["metrics"][name]["yolo"]
                    require(all(math.isclose(row["native"][k],expected[k],rel_tol=1e-5,abs_tol=1e-8)
                                for k in ("A_L2","B_L2","relative_delta","cosine")), "Native YOLO baseline differs in "+name)
                counts = {k:budget.counts[k] for k in profile["limits"]}
                require(counts == profile["limits"] and sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) < profile["max_output_bytes"],
                        "Fixed TAL call or evidence budget differs")
                report = {"status":"FP32_NUMERICAL_HOLD","diagnostic_complete":True,"approval_sha256":permit.sha256,
                          "profile_sha256":digest(profile),"counts":counts,"step":2071,"arm":"j1","rows":seen,
                          "metrics":comparison,"tolerance":profile["tolerance"],"lambda_state":None,"formal_training_authorized":False}
                write_json_exclusive(root/"fixed_tal.json",report)
                fsync_directory(root)
                return report
        except BaseException as exc:
            write_json_exclusive(root/"hold.json",{"status":"FP32_NUMERICAL_HOLD","diagnostic_complete":False,"phase":stage,
                "reason":str(exc),"kind":type(exc).__name__,"approval_sha256":permit.sha256,
                "counts":{k:budget.counts[k] for k in profile["limits"]}})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("operation",choices=("describe","run"))
    parser.add_argument("--approval",type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    amp, _ = read_profile(repo)
    profile = fixed_tal_profile(amp)
    if args.operation == "describe":
        print(json.dumps({**profile,"profile_sha256":digest(profile)},sort_keys=True,indent=2))
        return 0
    require(args.approval and args.approval_sha256 and args.output,"Independent fixed TAL approval is required")
    permit = Permit(args.approval,args.approval_sha256,stage="fp32_fixed_tal",profile=profile,code=checked_commit(repo),output=args.output)
    _, protocol = load_storage_profile(repo/"configs/exp18/runtime_storage_v2_h200.json",repo)
    result = run(permit,profile,amp,protocol)
    print(json.dumps({"status":result["status"],"diagnostic_complete":True,"output":str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
