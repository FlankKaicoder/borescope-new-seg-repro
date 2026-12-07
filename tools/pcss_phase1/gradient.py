"""Replay frozen TRAIN batches for gradient diagnostics without native parameter updates."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
import csv
import importlib.util
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

from tools.exp18.common import require, sha256, write_json_exclusive

MODELS = {"j1": "j1", "pilot_a": "a_only", "pilot_an": "pcss"}
TASK_WEIGHTS = {"yolo": 1., "supcon": 8., "pcss": 24.}
EPOCHS = (50, 100, 200)
STEPS = (355, 932, 2060, 2064)
CLASS_STEP = 2060
CLIP_NORM = 10.
BN_KEYS = ("running_mean", "running_var", "num_batches_tracked")
RAW = Path("/root/autodl-tmp/损伤训练数据集")
REPAIR = Path(__file__).resolve().parents[2] / (
    "results/pcss_v04/an_proto_cv2_fp32_e200_20261206/src/precision_patch.py"
)
REPAIR_SHA = "9fef55f13b1f7c7e1a9c6e09b844b065124cdce298b39bdb627c852ec4510f4c"
HOLDOUT = {"test", "test_split", "testing_split", "val", "validation", "val_split", "val_restored",
           "test.txt", "val.txt", "train_e0_val.txt", "train_e0_test.txt"}
PYTHON_LIBS = {".venv", "site-packages", "dist-packages"}


@contextmanager
def train_file_scope():
    """Reject held-out split paths and writes under the permanently read-only raw tree."""
    enabled = True
    blocked = []

    def audit(event, args):
        if not enabled or event not in {"open", "os.listdir", "os.scandir", "os.mkdir", "os.remove", "os.rmdir", "os.rename"}:
            return
        if not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0]))
        resolved = path.resolve()
        for candidate in (path, resolved):
            parts = {part.casefold() for part in candidate.parts}
            if parts & HOLDOUT and not parts & PYTHON_LIBS:
                blocked.append(str(path))
                raise PermissionError("Task 3 rejects a held-out split path: " + str(path))
        writing = event not in {"open", "os.listdir", "os.scandir"}
        if event == "open":
            writing = bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        destinations = [resolved]
        if event == "os.rename":
            destinations.append(Path(os.fsdecode(args[1])).resolve())
        if writing and any(dest.is_relative_to(RAW) for dest in destinations):
            blocked.append(str(path))
            raise PermissionError("Task 3 rejects writes to the raw tree: " + str(path))

    sys.addaudithook(audit)
    try:
        yield blocked
    finally:
        enabled = False


def checkpoint_entries(path):
    entries = json.loads(path.read_text(encoding="utf-8"))["checkpoints"]
    seen = set()
    for row in entries:
        model, epoch = row["model"], row["epoch"]
        require(model in MODELS and (epoch in EPOCHS or (model, epoch) == ("j1", 10)),
                "Unexpected diagnostic model or epoch")
        require((model, epoch) not in seen, "Duplicate diagnostic snapshot")
        seen.add((model, epoch))
        status = row.get("status", "missing" if "missing_reason" in row else "available")
        require(status in {"available", "missing"}, "Unexpected checkpoint availability")
        row["status"] = status
        if status == "missing":
            require(bool(row.get("missing_reason")), "A missing snapshot needs provenance")
        else:
            row["master_state_sha256"] = row.get("master_state_sha256", row.get("master_sha256"))
            require(isinstance(row["path"], str) and all(
                re.fullmatch(r"[0-9a-f]{64}", str(row[k])) for k in ("sha256", "master_state_sha256")),
                "A checkpoint needs exact file and MASTER state SHA256")
    require(seen.issuperset((model, epoch) for model in MODELS for epoch in EPOCHS),
            "The planned snapshot matrix or its missing entries are incomplete")
    return entries


def open_model(entry):
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.utils.torch_utils import init_seeds
    from tools.exp15.regions import add_projection
    from tools.exp18.checkpoint import backend_state, restore_backend, state_hash
    from tools.exp18.data import CLASSES
    from tools.pcss_v04.train_model import attach_pcss

    path = Path(entry["path"])
    require(path.is_file() and sha256(path) == entry["sha256"], "Full checkpoint file identity differs")
    record = torch.load(path, map_location="cpu", weights_only=True)
    model_id, epoch = entry["model"], entry["epoch"]
    repaired = model_id == "pilot_an" and epoch == 200
    step = epoch * 21
    require(record["bindings"]["arm_id"] == model_id, "Checkpoint arm differs")
    if model_id == "j1":
        require(record["schema"] == "EXP18_FULL_RECOVERY_V1" and record["artifact_kind"] == "native_full"
                and record["position"]["global_update"] == step and record["ema"]["updates"] == step,
                "Expected the native H200 J1 full snapshot at the requested update")
    else:
        require(record["schema"] == "PCSS_V04_PILOT_CHECKPOINT_V1" and record["epoch"] == epoch
                and record["step"] == step and record["role_state_sha256"]["MASTER"] == entry["master_state_sha256"]
                and (record["bindings"].get("repair_precision") == "Proto.cv2 local FP32 A/N") == repaired,
                "Expected the accepted Pilot snapshot and precision lineage")
    state = record["state"]
    require(state_hash(state) == entry["master_state_sha256"], "MASTER state bytes differ")
    require(record["class_names"] == dict(enumerate(CLASSES)), "Frozen seven-class order differs")
    scale = float(record["scaler"]["scale"])
    require(math.isfinite(scale) and scale > 0, "The historical AMP scale is invalid")
    init_seeds(42, deterministic=True)
    with torch.random.fork_rng(devices=[]):
        model = SegmentationModel(deepcopy(record["model_config"]), ch=3, nc=len(CLASSES), verbose=False)
        add_projection(model)
        if model_id != "j1":
            attach_pcss(model, decoder_seed=42)
    model.names = dict(enumerate(CLASSES))
    model.args = get_cfg(overrides={"task": "segment", "imgsz": 640, "batch": 32, "nbs": 32, "epochs": 200,
        "amp": True, "overlap_mask": True, "mask_ratio": 4, "channels_last": False,
        "box": 7.5, "cls": .5, "dfl": 1.5, "cls_pw": 0.})
    model.load_state_dict(state, strict=True)
    require(state_hash(model.state_dict()) == entry["master_state_sha256"], "Native MASTER reload changed tensor bytes")
    trainable = set(record.get("trainable_parameter_names", (
        name for name, _ in model.named_parameters() if ".dfl" not in name
    )))
    for name, param in model.named_parameters():
        param.requires_grad_(name in trainable)
    require(trainable == {name for name, param in model.named_parameters() if param.requires_grad},
            "Native trainability layout differs")
    model.cuda().train()
    restore_backend(record["backend"])
    require(backend_state() == record["backend"], "Could not restore checkpoint backend policy")
    return model, scale, repaired, record["backend"]


def parameter_domains(model):
    from tools.exp15.regions import P3_LAYER
    from ultralytics.nn.modules import Segment

    modules, head = model.model, model.model[-1]
    require(isinstance(head, Segment) and all(i == module.i for i, module in enumerate(modules)),
            "Expected indexed native segmentation graph")
    p3 = modules[head.f[0]]
    require(p3.i == P3_LAYER and p3.f == -1 and isinstance(modules[p3.i - 1].f, list),
            "Expected J1 fused P3 and its lateral fusion")
    back_size = len(model.yaml["backbone"])
    laterals = [i for i in modules[p3.i - 1].f if 0 <= i < back_size]
    require(len(laterals) == 1 and back_size <= p3.i < head.i, "The fused P3 lateral is ambiguous")
    lateral = laterals[0]

    def prefix(modules):
        return tuple(f"model.{i}." for i in modules)

    return {
        "all_trainable": ("",),
        "backbone_shallow": prefix(range(lateral + 1)),
        "backbone_deep": prefix(range(lateral + 1, back_size)),
        "neck": prefix(range(back_size, head.i)),
        "neck_to_p3": prefix(range(back_size, p3.i + 1)),
        "p3": prefix((p3.i,)),
        "proto_cv2": (f"model.{head.i}.proto.cv2.",),
        "projection": ("region_projection.",),
        "decoder": ("pcss_decoder.",),
    }


@contextmanager
def private_bn_buffers(model):
    """Give native TRAIN BN temporary buffers so its forward cannot alter the MASTER buffers."""
    from torch.nn.modules.batchnorm import _BatchNorm

    with ExitStack() as stack:
        for module in model.modules():
            if isinstance(module, _BatchNorm):
                require(module.training and module.track_running_stats, "Expected native TRAIN BN")
                for key in BN_KEYS:
                    original = module._buffers[key]
                    module._buffers[key] = original.detach().clone()
                    stack.callback(module._buffers.__setitem__, key, original)
        yield


def repair_wrapper(model):
    require(sha256(REPAIR) == REPAIR_SHA, "Historical precision patch identity differs")
    loader = importlib.util.spec_from_file_location("phase1_historical_precision_patch", REPAIR)
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module.ProtoCV2Precision(model)


def class_losses(branch_result, auxiliary, weights):
    import torch
    from tools.pcss_v04.core import IGNORE_INDEX

    target = auxiliary["target"]
    keep = target.ne(IGNORE_INDEX).flatten(1).any(dim=1)
    if "pair_valid" in auxiliary:
        keep &= auxiliary["pair_valid"]
    ids = auxiliary["foreground_class"][keep]
    loss = (branch_result["per_instance_ce"] + branch_result["per_instance_dice"]) * weights[ids]
    require(loss.shape == ids.shape and len(ids) == branch_result["valid_instances"]
            and torch.bincount(ids, minlength=7).tolist() == [0, 2, 2, 2, 2, 2, 2],
            "Balanced TRAIN step no longer exposes two ROIs per class")
    require(torch.allclose(loss.mean(), branch_result["loss"], rtol=1e-6, atol=1e-7),
            "Class contributions do not sum to the unchanged mixed PCSS objective")
    return {i: TASK_WEIGHTS["pcss"] * loss[ids.eq(i)].sum() / len(ids) for i in range(1, 7)}


def vjp(loss, params, scale, *, retain_graph, precision):
    import torch

    require(loss.ndim == 0 and bool(torch.isfinite(loss)), "Nonfinite or nonscalar component loss")
    if precision is not None:
        precision.evidence["a_backward"].clear()
    gradients = torch.autograd.grad(loss * scale, params, retain_graph=retain_graph, allow_unused=True)
    values = tuple(grad.detach().float() / scale if grad is not None else None
                   for grad in gradients)
    require(all(value is None or bool(torch.isfinite(value).all()) for value in values),
            "Nonfinite unscaled component gradient")
    return values


def clipped_joint(model, params, gradients):
    import torch

    try:
        for param, grad in zip(params, gradients, strict=True):
            param.grad = None if grad is None else grad.clone()
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM, error_if_nonfinite=True))
        after = tuple(p.grad.detach().cpu().numpy() if p.grad is not None else None for p in params)
    finally:
        for param in params:
            param.grad = None
    return norm, after


def as_cpu(vectors):
    return tuple(g.detach().cpu().numpy() if g is not None else None for g in vectors)


def norm2(vectors):
    return sum(float(np.einsum("i,i->", v.ravel(), v.ravel(), dtype=np.float64))
               for v in vectors if v is not None)


def direction(a, b):
    shared = [(left.ravel(), right.ravel())
              for left, right in zip(a, b, strict=True) if left is not None and right is not None]
    elements = negative = joint_nonzero_count = 0
    dot = 0.
    for left, right in shared:
        joint = (left != 0.) & (right != 0.)
        elements += left.size
        joint_nonzero_count += int(joint.sum())
        negative += int(np.count_nonzero(joint & (np.signbit(left) != np.signbit(right))))
        dot += float(np.einsum("i,i->", left, right, dtype=np.float64))
    denom = math.sqrt(norm2(a) * norm2(b))
    return {"dot": dot if shared else None,
            "cosine": float(np.clip(dot / denom, -1., 1.)) if shared and denom else None,
            "negative_sign_fraction": negative / joint_nonzero_count if joint_nonzero_count else None,
            "negative_coordinates": negative, "joint_nonzero_coordinates": joint_nonzero_count,
            "shared_path_coordinates": elements}


def reduce_gradients(base, names, domains, vectors):
    norms, directions = [], []
    pairs = [("yolo", "supcon_weighted"), ("j1_main_vjp_sum", "pcss_weighted"),
             ("joint_preclip", "joint_postclip")]
    pairs += list(combinations(("yolo", "supcon_weighted", "pcss_weighted"), 2))[1:]
    class_components = tuple(name for name in vectors if name.startswith("pcss_class_"))
    pairs.extend(("j1_main_vjp_sum", name) for name in class_components)
    for domain, prefixes in domains.items():
        indexes = [i for i, name in enumerate(names) if name.startswith(prefixes)]
        selected = {component: [v[i] for i in indexes] for component, v in vectors.items()}
        l2 = {k: math.sqrt(norm2(v)) if any(x is not None for x in v) else None for k, v in selected.items()}
        for component, values in selected.items():
            norms.append({**base, "domain": domain, "component": component,
                          "path_tensors": sum(g is not None for g in values), "l2": l2[component]})
        for a, b in pairs:
            if b not in selected:
                continue
            directions.append({**base, "domain": domain, "left": a, "right": b,
                               "right_over_left_l2": l2[b] / l2[a] if l2[a] and l2[b] is not None else None,
                               **direction(selected[a], selected[b])})
    return norms, directions


def add_vjps(a, b):
    return tuple(right if left is None else left if right is None else left + right
                 for left, right in zip(a, b, strict=True))


def run_case(model, entry, packet, scale, repaired, weights):
    import torch
    from torch._functorch import config as fconfig
    from tools.exp18.checkpoint import state_hash
    from tools.pcss_v04.core import bn_snapshot, bn_buffers_bitwise_equal
    from tools.pcss_v04.integration_cuda import finite_loss, for_cuda, memory, tensor_tree_cpu
    from tools.pcss_v04.train_model import forward_train

    begin = time.monotonic()
    model_id, step = entry["model"], packet["evidence"]["step"]
    arm = MODELS[model_id]
    base = {"model": model_id, "epoch": entry["epoch"], "packet_step": step}
    domains = parameter_domains(model)
    names, params = zip(*((name, p) for name, p in model.named_parameters() if p.requires_grad))
    require(all(p.grad is None for p in model.parameters()), "Task 3 expected clear model gradients")
    model_before = state_hash(tensor_tree_cpu(model.state_dict()))
    bn_before = bn_snapshot(model)
    require(model_before == entry["master_state_sha256"], "Unexpected MASTER state before diagnostic")
    torch.cuda.reset_peak_memory_stats()
    batch, regions, auxiliary = for_cuda(packet)
    precision = repair_wrapper(model) if repaired else None
    with private_bn_buffers(model), fconfig.patch(donated_buffer=False), (precision or nullcontext()):
        if precision is not None:
            precision.begin_step(step)
        with torch.autocast("cuda", dtype=torch.float16):
            out = forward_train(model, batch, regions, arm=arm, auxiliary=auxiliary if arm != "j1" else None,
                                class_weights=weights, output_size=(16, 16))
            losses = {"yolo": out["yolo"], "supcon": out["supcon"],
                      "supcon_weighted": TASK_WEIGHTS["supcon"] * out["supcon"]}
            joint = out["main"]
            if arm != "j1":
                branch = out["auxiliary"][arm]
                losses["pcss"] = branch["loss"]
                losses["pcss_weighted"] = TASK_WEIGHTS["pcss"] * branch["loss"]
                joint = joint + losses["pcss_weighted"]
                if step == CLASS_STEP:
                    losses.update({f"pcss_class_{i}": v for i, v in class_losses(branch, auxiliary, weights).items()})
            losses["joint_preclip"] = joint
        finite_loss(out)
        require(out["n_forward"] == (arm == "pcss")
                and (arm != "pcss" or (out["n_bn_unchanged"] and not out["feature_n"].requires_grad)),
                "Historical N stop-gradient and replay path differs")
        if precision is not None:
            precision.forward_receipt(expect_normal=True)
        vectors = {}
        for component, loss in losses.items():
            is_joint = component == "joint_preclip"
            gradients = vjp(loss, params, scale, retain_graph=not is_joint, precision=precision)
            vectors[component] = as_cpu(gradients)
            if is_joint:
                preclip, vectors["joint_postclip"] = clipped_joint(model, params, gradients)
        del gradients
        if precision is not None:
            precision.backward_receipt(scale=scale)
        loss_values = {key: float(value.detach()) for key, value in losses.items()}
    model_after = state_hash(tensor_tree_cpu(model.state_dict()))
    require(model_before == model_after and bn_buffers_bitwise_equal(bn_before, bn_snapshot(model))
            and all(p.grad is None for p in model.parameters()),
            "Task 3 changed the model, native BN buffers, or retained parameter gradients")
    peaks = memory()
    vectors["j1_main_vjp_sum"] = add_vjps(vectors["yolo"], vectors["supcon_weighted"])
    sum_vjp = vectors["j1_main_vjp_sum"]
    if "pcss_weighted" in vectors:
        sum_vjp = add_vjps(sum_vjp, vectors["pcss_weighted"])
    diff = add_vjps(vectors["joint_preclip"], tuple(-v if v is not None else None for v in sum_vjp))
    denom = math.sqrt(norm2(vectors["joint_preclip"]))
    norm_rows, direction_rows = reduce_gradients(base, names, domains, vectors)
    return {"status": "PASS", **base, "packet_evidence": packet["evidence"], "checkpoint": entry,
            "amp_scale": scale, "repaired_proto_cv2": repaired, "losses": loss_values,
            "native_parts": {k: float(value.detach()) for k, value in out["native_parts"].items()},
            "scope": {name: list(prefixes) for name, prefixes in domains.items()},
            "state_sha256_before": model_before, "state_sha256_after": model_after, "bn_bitwise_equal": True,
            "n_forward": out["n_forward"], "n_bn_unchanged": out["n_bn_unchanged"],
            "joint_preclip_l2_native": preclip, "clip_max_norm": CLIP_NORM,
            "joint_vs_summed_component_vjps_relative_l2": math.sqrt(norm2(diff)) / denom if denom else None,
            "norms": norm_rows, "directions": direction_rows, "memory": peaks, "seconds": time.monotonic() - begin}


def export_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "N/A" if value is None else value for key, value in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--checkpoints", dest="config", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from tools.exp18.data import load_runtime_config

    out = args.output.resolve()
    release = Path(load_runtime_config()["release"]).resolve()
    require(not any(out.is_relative_to(root) for root in (RAW.resolve(), release)),
            "Output intersects the frozen release or the permanently read-only raw tree")
    out.mkdir(parents=True, exist_ok=False)
    with train_file_scope() as blocked:
        import torch
        import ultralytics
        import torchvision
        from tools.pcss_v04.integration_cuda import weights_from_file
        from tools.pcss_v04.lambda_burn_packet import load_burn_packet
        from tools.pcss_v04.train_packets import load_packet, sealed_path
        from ultralytics.utils.tal import TaskAlignedAssigner

        require(torch.__version__ == "2.8.0+cu128" and torchvision.__version__ == "0.23.0+cu128"
                and ultralytics.__version__ == "8.4.117" and torch.cuda.device_count() == 1,
                "Pinned single-CUDA native runtime differs")
        runtime = {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "torchvision": torchvision.__version__, "ultralytics": ultralytics.__version__,
                   "cache_paths": {key: os.environ.get(key) for key in (
                       "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH")}}
        torch.set_num_threads(2)
        config = json.loads(args.config.read_text(encoding="utf-8"))
        weight_path = args.weights or Path(config["gradient_weights"])
        weights = weights_from_file(weight_path)
        entries = checkpoint_entries(args.config)
        packets, failures, cases = {}, [], []
        for step in STEPS:
            try:
                packet = load_burn_packet() if step == CLASS_STEP else load_packet(sealed_path(step))
                require(packet["evidence"]["step"] == step, "Incorrect TRAIN source step")
                packets[step] = packet
            except Exception:
                failures.append({"packet_step": step, "phase": "packet_identity", "traceback": traceback.format_exc()})
                print(f"TRAIN packet {step} unavailable", flush=True)
        tal_forward = TaskAlignedAssigner._forward

        def cuda_tal(assigner, scores, *rest):
            require(scores.is_cuda, "CUDA OOM: native TAL attempted CPU fallback")
            return tal_forward(assigner, scores, *rest)

        with patch.object(TaskAlignedAssigner, "_forward", cuda_tal):
            for entry in entries:
                label = f"{entry['model']}_E{entry['epoch']:03d}"
                if entry["status"] == "missing":
                    print(f"{label} missing: {entry['missing_reason']}", flush=True)
                    continue
                try:
                    model, scale, repaired, backend = open_model(entry)
                except Exception:
                    failures.append({"checkpoint": entry, "phase": "checkpoint_identity", "traceback": traceback.format_exc()})
                    print(f"{label} checkpoint rejected", flush=True)
                    continue
                for step, packet in packets.items():
                    try:
                        case = run_case(model, entry, packet, scale, repaired, weights)
                        case["backend"] = backend
                        write_json_exclusive(out / f"{label}_step_{step}.json", case)
                        cases.append(case)
                        print(f"{label} step {step} PASS in {case['seconds']:.2f}s", flush=True)
                    except Exception:
                        failures.append({"checkpoint": entry, "packet_step": step, "phase": "diagnostic",
                                         "traceback": traceback.format_exc()})
                        write_json_exclusive(out / f"{label}_step_{step}_failure.json", failures[-1])
                        print(f"{label} step {step} failed: {failures[-1]['traceback'].splitlines()[-1]}", flush=True)
                    finally:
                        torch.cuda.empty_cache()
                del model
        export_csv(out / "gradient_norms.csv", [row for case in cases for row in case["norms"]])
        export_csv(out / "gradient_directions.csv", [row for case in cases for row in case["directions"]])
        summary = {"schema": "PCSS_PHASE1_GRADIENTS_V1", "split": "TRAIN", "runtime": runtime,
                   "status": "PARTIAL" if failures or any(e["status"] == "missing" for e in entries) else "COMPLETE",
                   "checkpoints": entries, "packets": {k: v["evidence"] for k, v in packets.items()},
                   "planned_steps": list(STEPS), "cases": len(cases), "failures": failures, "blocked_paths": blocked,
                   "optimizer_updates": 0, "VAL_reads": 0, "TEST_reads": 0,
                   "config_sha256": sha256(args.config), "class_weights_sha256": sha256(weight_path),
                   "task_weights": TASK_WEIGHTS, "clip_max_norm": CLIP_NORM,
                   "class_attribution": "Weighted contribution to mixed PCSS VJP on TRAIN step 2060"}
        write_json_exclusive(out / "gradient_summary.json", summary)
        require(bool(cases), "No eligible gradient case completed")
    from tools.pcss_phase1.gradient_plot import build_figures
    build_figures(out)


if __name__ == "__main__":
    main()

