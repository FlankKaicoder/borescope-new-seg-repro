"""R4-C v3-style component capture for the single sealed J1 numerical case."""

import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from .amp_gate import Budget, Permit, fp32_j1_profile, memory_evidence, read_bound_json
from .amp_packets import SealedPackets
from .amp_smoke import Samples, isolated_io, resource_preflight
from .common import digest, require, sha256, write_json_exclusive
from .engineering3080 import checked_commit
from .fp32_numerical import allocator_observation, component, precision_scope
from .storage_journal import fsync_directory
from .storage_policy import load_storage_profile


class _TrainCardinality:
    """The native setup needs a sampler length. All samples come from the sealed packet."""

    def __len__(self):
        return 668

    def __getitem__(self, _index):
        raise RuntimeError("The 2071 diagnostic cannot iterate the TRAIN dataset")

    @staticmethod
    def collate_fn(_samples):
        raise RuntimeError("The 2071 diagnostic cannot collate TRAIN images")


def graph_signature(loss):
    nodes = [loss.grad_fn]
    positions = {nodes[0]: 0}
    representation, histogram = [], Counter()
    for node in nodes:
        name = type(node).__name__
        histogram[name] += 1
        edges = []
        for prior, output in node.next_functions:
            if prior is not None and prior not in positions:
                positions[prior] = len(nodes)
                nodes.append(prior)
            edges.append((positions.get(prior), output))
        representation.append((name, edges))
    return {"nodes": len(nodes), "sha256": digest(representation), "node_types": dict(histogram)}


def write_gradients(path, named, gradients):
    """Retain R4-C v3's named, ordered float32 arrays for independent replay."""
    import numpy as np
    with path.open("xb") as stream:
        np.savez(stream, **dict(zip((name for name, _ in named), gradients, strict=True)))
        stream.flush()
        os.fsync(stream.fileno())
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}


def _verify_forward(row, previous):
    require(row["loss"] == previous["loss"] and row["shared"] == previous["shared"],
            "2071 forward differs from the historical numerical receipt")


def _observe(trainer, packet, initial, rng, profile, budget, baseline, historical, root, precision):
    import numpy as np
    import torch
    from .amp_smoke import _capture_rng, _restore_rng
    from .bn import buffer_snapshot, buffers_equal
    from .checkpoint import _tree, state_hash
    from .native_adapter import native_joint_forward

    model = trainer.model
    model.train()
    model.load_state_dict(initial, strict=True)
    _restore_rng(rng)
    require(all(p.grad is None for p in model.parameters()), "Diagnostic inherited a parameter gradient")
    start = {"weights_and_bn_sha256": state_hash(_tree(model.state_dict(), native=True)), "rng_sha256": state_hash(_capture_rng()),
             "input_record_sha256": packet["source_record_sha256"]}
    require(start["weights_and_bn_sha256"] == state_hash(initial) and start["rng_sha256"] == state_hash(rng),
            "Restored model, BN or RNG identity differs")
    before = buffer_snapshot(model)
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    parameters = tuple(p for _, p in named)
    assignments = []

    def collect_assignment(_module, _inputs, output):
        require(len(output) == 5 and not assignments, "Unexpected native TAL invocation or outputs")
        scores, foreground, index = output[2:]
        assignments.append((foreground.detach().cpu(), index.detach().cpu(), scores.detach().float().cpu()))

    # Instantiate the same criterion BaseModel.loss would lazily create. No model forward here.
    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    require(hasattr(model.criterion, "assigner"), "Frozen YOLO criterion lacks the native assigner")
    hook = model.criterion.assigner.register_forward_hook(collect_assignment)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    gradients, presence, timing = {}, {}, {}
    try:
        with precision_scope(trainer, precision), Samples(baseline["uuid"]) as samples:
            controls = {"amp": trainer.amp, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                        "cudnn_tf32": torch.backends.cudnn.allow_tf32}
            timing["before_A"] = allocator_observation()
            output = native_joint_forward(trainer, packet["prepared"], "j1", 1., budget=budget)
            timing["after_A"] = allocator_observation()
            require(not output.head_active and output.n_p3 is None and len(assignments) == 1, "J1 forward scope differs")
            after = buffer_snapshot(model)
            require(before.keys() == after.keys() and all(int(after[n]["num_batches_tracked"]-v["num_batches_tracked"]) == 1
                    for n, v in before.items()), "J1 BN update count differs")
            losses = {k: float(getattr(output, k).detach()) for k in ("yolo", "supcon", "state", "total")}
            require(all(math.isfinite(v) for v in losses.values()), "Nonfinite 2071 forward loss")
            shared = {"A_loss": state_hash(_tree((output.yolo, output.supcon), native=True)),
                      "A_pool": state_hash(_tree(output.a_raw, native=True)), "N_pool": state_hash(_tree(output.n_raw, native=True)),
                      "BN": state_hash(_tree(after, native=True)), "matching": output.matching_sha256}
            _verify_forward({"loss": losses, "shared": shared}, historical)
            graph = graph_signature(output.total)
            losses_for_vjp = (output.yolo, 8. * output.supcon, output.total)
            for index, (name, loss) in enumerate(zip(profile["components"], losses_for_vjp, strict=True)):
                # Match R4-C v3: direct unscaled VJPs, name-based payload, last call frees the graph.
                values = component(loss, parameters, budget, retain_graph=index + 1 < len(losses_for_vjp))
                presence[name] = [g is not None for g in values]
                gradients[name] = [np.zeros(p.shape, dtype=np.float32) if g is None else g.detach().cpu().numpy().copy()
                                   for p, g in zip(parameters, values, strict=True)]
                require(all(v.dtype == np.float32 and np.isfinite(v).all() for v in gradients[name]), "Nonfinite or non-FP32 gradient payload")
                del values
                timing["after_" + name] = allocator_observation()
            del output, losses_for_vjp, loss
            require(buffers_equal(model, after), "VJP mutated BN buffers")
            require(all(p.grad is None for p in model.parameters()) and not trainer.optimizer.state,
                    "Numerical VJP changed optimizer or parameter grad")
            require(state_hash(_tree(dict(model.named_parameters()), native=True)) ==
                    state_hash({n: initial[n] for n, _ in model.named_parameters()}), "VJP changed model weights")
            domain = digest([(n, list(p.shape), str(p.dtype), exists) for (n, p), exists in zip(named, presence["joint"], strict=True)])
            require(domain == historical["parameter_domain_sha256"], "Joint parameter domain differs from the historical case")
            timing["after_release"] = allocator_observation()
            torch.cuda.synchronize()
    finally:
        hook.remove()
    memory = memory_evidence(total=baseline["total"], free_before=baseline["free"], sampled_minimum_free=min(samples.values),
                             peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                             margin=profile["memory_margin_bytes"])
    fg, index, scores = assignments[0]
    assignment = {"foreground": int(fg.sum()), "foreground_sha256": state_hash(fg),
                  "foreground_gt_sha256": state_hash(index[fg]), "scores_sha256": state_hash(scores)}
    row = {"precision": precision, "step": 2071, "arm": "j1", "start": start, "controls": controls,
           "loss": losses, "shared": shared, "graph": graph, "assignment": assignment, "bn_layers": len(after),
           "parameter_domain_sha256": domain, "component_presence": presence, "memory": memory,
           "allocator_phases": timing, "samples": len(samples.values), "gradscaler_path": "direct_unscaled_vjp",
           "gradient_files": {name: write_gradients(root/f"{precision}_{name}.npz", named, values)
                              for name, values in gradients.items()}}
    write_json_exclusive(root / f"{precision}_2071.json", row)
    require(memory["passes"], "2071 diagnostic below its 1 GiB memory margin")
    return row, (fg, index, scores)


def compare_gradients(root, rows):
    """Read the sealed named NPZs and reuse the R4-C v3 NumPy reduction."""
    import numpy as np
    from diagnostics.exp17_j2_r4c_v3.analyze import compare

    arrays = {}
    for row in rows:
        for component_name, receipt in row["gradient_files"].items():
            path = root / receipt["file"]
            require(path.stat().st_size == receipt["bytes"] and sha256(path) == receipt["sha256"], "Gradient file identity differs")
            with np.load(path, allow_pickle=False) as archive:
                arrays[row["precision"], component_name] = dict(archive)
    reference = arrays["fp32", "joint"]
    keys = list(reference)
    require(all(list(items) == keys and all(x.dtype == np.float32 and x.shape == reference[n].shape and np.isfinite(x).all()
                for n, x in items.items()) for items in arrays.values()), "Gradient NPZ parameter identity differs")
    layer = lambda n: int(n.split(".")[1]) if n.startswith("model.") else -1
    domains = {"all": keys, "backbone": [n for n in keys if 0 <= layer(n) <= 10],
               "neck": [n for n in keys if 11 <= layer(n) <= 16], "neck16": [n for n in keys if layer(n) == 16],
               "projection_head": [n for n in keys if n.startswith("region_projection.")]}
    require(all(domains.values()), "Missing diagnostic gradient domain")
    results, attribution = {}, {}
    for domain, names in domains.items():
        vectors = {key: np.concatenate([payload[n].ravel() for n in names]).astype(np.float64)
                   for key, payload in arrays.items()}
        results[domain] = {name: compare(vectors["fp32", name], vectors["amp", name]) for name in ("yolo", "supcon8", "joint")}
        vector = lambda precision, part: vectors[precision, part]
        gy, gs, gj = (vector("amp", name)-vector("fp32", name) for name in ("yolo", "supcon8", "joint"))
        total = float(gj @ gj)
        attribution[domain] = {"yolo_delta_L2": float(np.linalg.norm(gy)), "supcon8_delta_L2": float(np.linalg.norm(gs)),
                               "recomposition_residual_L2": float(np.linalg.norm(gj - gy - gs)),
                               "yolo_projection_share": float(gy @ gj)/total if total else None,
                               "supcon8_projection_share": float(gs @ gj)/total if total else None,
                               "within_precision_component_sum_vs_direct": {mode: compare(vector(mode,"joint"), vector(mode,"yolo") + vector(mode,"supcon8"))
                                                                           for mode in ("fp32", "amp")}}
    return results, attribution


def read_profile(repository):
    amp = json.loads((repository / "configs/exp18/amp_3080ti_draft.json").read_bytes())
    require(amp.pop("profile_sha256") == digest(amp), "Frozen AMP draft SHA differs")
    return amp, fp32_j1_profile(amp)


def configure_j1_workspace(root):
    from .guards import configure_retained_tempdir
    root.mkdir()
    for key, name in {"YOLO_CONFIG_DIR":"ultralytics", "XDG_CACHE_HOME":"cache", "TORCH_HOME":"torch", "TMPDIR":"tmp",
                      "TMP":"tmp", "TEMP":"tmp", "MPLCONFIGDIR":"matplotlib"}.items():
        path = root / name
        path.mkdir(exist_ok=True)
        os.environ[key] = str(path)
    configure_retained_tempdir(root / "tmp")
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True


def j1_setup_metadata(root):
    import torch
    from .amp_smoke import _bind_native_config
    from .guards import TrainOnlyGuard
    require(torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8"
            and not torch.cuda.is_initialized(), "Frozen CUDA runtime differs")
    config = _bind_native_config()
    require(len(Path(config["train_list"]).read_text(encoding="utf-8").splitlines()) == 668,
            "Frozen TRAIN list cardinality differs")
    with TrainOnlyGuard((root,)):
        import ultralytics
        require(ultralytics.__version__ == "8.4.117", "Frozen Ultralytics runtime differs")
    return config, SimpleNamespace(dataset=_TrainCardinality())


def initialize_j1(permit, profile, protocol, budget, lease, baseline, config, context):
    import torch
    from .amp_smoke import _capture_rng
    from .checkpoint import _tree
    from .model import native_state_dict
    from .native_adapter import INITIAL_NATIVE, INITIAL_PROJECTION, _legacy_state_hash, native_trainer_factory
    budget.take("cuda_init")
    torch.cuda.init()
    with Samples(baseline["uuid"]) as samples:
        trainer = native_trainer_factory(context, config, protocol, permit.output / "j1", "j1",
                                         lease=lease, engineering=permit, budget=budget)
        torch.cuda.synchronize()
    require(trainer.args.cls_pw == 0.0 and not trainer.args.plots, "Native setup unexpectedly needs TRAIN labels")
    require(min(samples.values) >= profile["memory_margin_bytes"] and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name(0) == baseline["name"], "Model setup CUDA identity or margin differs")
    model = trainer.model
    require(_legacy_state_hash(native_state_dict(model)) == INITIAL_NATIVE and
            _legacy_state_hash({n:p for n,p in model.named_parameters() if n.startswith("region_projection.")}) == INITIAL_PROJECTION,
            "J1 initialization differs")
    return trainer, _tree(model.state_dict(), native=True), _capture_rng()


def run(permit, profile, amp_profile, protocol):
    require(permit.stage == "fp32_j1_diagnostic" and permit.document["profile_sha256"] == digest(profile),
            "Independent J1 diagnostic permit required")
    from .native_adapter import RetainedRunLease
    from .protocol import validate_protocol
    validate_protocol(protocol)
    baseline = resource_preflight(permit.document["gpu_uuid"])
    def binding(name):
        item = permit.document[name]
        return read_bound_json(item["path"], item["sha256"])
    historical = {mode: binding("historical_"+mode) for mode in profile["precisions"]}
    train = permit.document["train_packets"]
    packets = SealedPackets(train["path"], train["sha256"], amp_profile, steps=(profile["step"],))
    root = permit.output
    configure_j1_workspace(root)
    journal = root / "attempts.jsonl"
    with journal.open("xb") as stream:
        os.fsync(stream.fileno())
    stage = "setup"
    def reserve(name, ordinal):
        with journal.open("ab") as stream:
            stream.write((json.dumps({"operation":name,"ordinal":ordinal,"stage":stage,"approval_sha256":permit.sha256},sort_keys=True)+"\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
    budget = Budget(profile["limits"], reserve=reserve)
    with RetainedRunLease(root / "run.lock", {"approval_sha256":permit.sha256}, create=True) as lease:
        try:
            import torch
            config, context = j1_setup_metadata(root)
            with isolated_io(root):
                budget.take("prepared_packet_load")
                packet = packets.load(2071)
                require(not torch.cuda.is_initialized() and packet["native"]["images"] == 32, "Sealed Batch32 or CPU packet identity differs")
                trainer, initial, rng = initialize_j1(permit, profile, protocol, budget, lease, baseline, config, context)
                rows, assignments = [], []
                for stage in profile["precisions"]:
                    row, assignment = _observe(trainer, packet, initial, rng, profile, budget, baseline, historical[stage], root, stage)
                    rows.append(row)
                    assignments.append(assignment)
                    gc.collect()
                    torch.cuda.empty_cache()
                require(rows[0]["start"] == rows[1]["start"] and rows[0]["component_presence"] == rows[1]["component_presence"],
                        "Paired pre-state or gradient presence differs")
                (f, i, s), (af, ai, ast) = assignments
                require(f.shape == af.shape and i.shape == ai.shape and s.shape == ast.shape, "TAL tensor identity differs")
                assignment = {"foreground_only_fp32":int((f & ~af).sum()), "foreground_only_amp":int((af & ~f).sum()),
                              "shared_foreground":int((f & af).sum()), "shared_changed_gt":int(((f & af) & (i != ai)).sum()),
                              "scores_max_abs_difference":float((s-ast).abs().max())}
                require(math.isfinite(assignment["scores_max_abs_difference"]), "Nonfinite TAL score")
                metrics, attribution = compare_gradients(root, rows)
                original = binding("historical_pair")["gradients"]["joint"]
                new = metrics["all"]["joint"]
                replay = all(math.isclose(new[k], original[old], rel_tol=1e-5, abs_tol=1e-8)
                             for k,old in (("A_L2","ref_norm"),("B_L2","observed_norm"),("relative_delta","relative_l2"),("cosine","cosine")))
                require(replay, "Direct joint VJP does not reproduce the historical numerical gradient")
                counts = {n:budget.counts[n] for n in profile["limits"]}
                require(counts == profile["limits"] and sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) < profile["max_output_bytes"],
                        "Diagnostic call or artifact budget differs")
                report = {"status":"FP32_NUMERICAL_HOLD", "diagnostic_complete":True, "step":2071, "arm":"j1",
                          "approval_sha256":permit.sha256, "profile_sha256":digest(profile), "counts":counts,
                          "historical_joint_verified":replay,"rows":rows,"metrics":metrics,"attribution":attribution,
                          "TAL":assignment,"tolerance":profile["tolerance"],"lambda_state":None,"formal_training_authorized":False}
                write_json_exclusive(root / "diagnostic.json", report)
                fsync_directory(root)
                return report
        except BaseException as exc:
            write_json_exclusive(root / "hold.json", {"status":"FP32_NUMERICAL_HOLD","diagnostic_complete":False,
                "phase":stage,"reason":str(exc),"kind":type(exc).__name__,"counts":{n:budget.counts[n] for n in profile["limits"]},
                "approval_sha256":permit.sha256})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("describe","run"))
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    amp, profile = read_profile(repo)
    if args.operation == "describe":
        print(json.dumps({**profile,"profile_sha256":digest(profile)},sort_keys=True,indent=2))
        return 0
    require(args.approval and args.approval_sha256 and args.output,"Independent 2071 diagnostic approval is required")
    permit = Permit(args.approval, args.approval_sha256, stage="fp32_j1_diagnostic", profile=profile, code=checked_commit(repo), output=args.output)
    _, protocol = load_storage_profile(repo/"configs/exp18/runtime_storage_v2_h200.json", repo)
    result = run(permit, profile, amp, protocol)
    print(json.dumps({"status":result["status"],"diagnostic_complete":result["diagnostic_complete"], "output":str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
