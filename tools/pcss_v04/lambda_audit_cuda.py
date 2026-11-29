"""Read-only PCSS gradient audit on four frozen TRAIN Batch32 exposures."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch._functorch import config as functorch_config
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
from ultralytics.utils.torch_utils import init_seeds

from tools.exp15.regions import add_projection
from tools.exp18.checkpoint import state_hash
from tools.exp18.data import AUGMENTATION, CLASSES, require, sha256

from .core import IGNORE_INDEX
from .integration_cuda import (
    COCO_SHA256, SEED, TENSOR_DOMAINS, calibration_states, finite_loss, for_cuda,
    memory, tensor_tree_cpu, weights_from_file, write_json,
)
from .lambda_burn_packet import load_burn_packet
from .train_model import attach_pcss, forward_train
from .train_packets import FIXED_STEPS, load_packet, sealed_path


FEATURE = "activation.proto_cv2_a"
DOMAINS = {"backbone": TENSOR_DOMAINS["backbone"], "neck": TENSOR_DOMAINS["neck"],
           "neck16": TENSOR_DOMAINS["neck16"], "proto_cv2_weights": TENSOR_DOMAINS["proto_cv2"],
           "proto_cv2_activation": (FEATURE,)}
FIELDS = ("j_sq", "aonly_sq", "an_sq", "j_aonly_dot", "j_an_dot", "aonly_an_dot")


def build_j1(coco):
    require(sha256(coco) == COCO_SHA256, "Expected the pinned local COCO file")
    init_seeds(SEED, deterministic=True)
    source, _ = load_checkpoint(str(coco))
    require(len(source.names) == 80, "Expected frozen COCO initialization")
    model = SegmentationModel(deepcopy(source.yaml), nc=7, ch=3, verbose=False)
    model.names = dict(enumerate(CLASSES))
    model.load(source)
    # Original native J1 configuration for loss construction. No trainer is constructed.
    model.args = get_cfg(overrides={"task": "segment", "model": str(coco),
        "data": "EXP18_FROZEN_TRAIN_ONLY", "device": "0", "seed": SEED, "epochs": 200, "batch": 32,
        "nbs": 32, "imgsz": 640, "workers": 2, "optimizer": "AdamW", "lr0": .01, "lrf": .01,
        "momentum": .937, "weight_decay": .0005, "cos_lr": False, "warmup_epochs": 3.,
        "warmup_bias_lr": .1, "warmup_momentum": .8, "amp": True, "deterministic": True,
        "compile": False, "patience": 0, "val": False, "plots": False, "save": False,
        "resume": False, "cache": False, "fraction": 1., "single_cls": False,
        "overlap_mask": True, "mask_ratio": 4, **AUGMENTATION})
    add_projection(model)
    for name, parameter in model.named_parameters():
        if parameter.is_floating_point():
            parameter.requires_grad_(".dfl" not in name)
    model.cuda().train()
    attach_pcss(model, decoder_seed=SEED)
    return model


def burn_only_losses(result, auxiliary, weights):
    target = auxiliary["target"]
    eligible = target.ne(IGNORE_INDEX).flatten(1).any(dim=1)
    if "pair_valid" in auxiliary:
        eligible &= auxiliary["pair_valid"]
    burn = auxiliary["foreground_class"][eligible].eq(1)
    selected = torch.nonzero(eligible & auxiliary["foreground_class"].eq(1)).flatten().tolist()
    if not selected:
        return {}, selected, int(eligible.sum())
    values = {}
    for arm in ("a_only", "pcss"):
        branch = result["auxiliary"][arm]
        ce, dice = branch["per_instance_ce"], branch["per_instance_dice"]
        require(ce.shape == dice.shape == burn.shape and int(branch["valid_instances"]) == len(burn),
                "Burn mask differs from the mixed-loss active ROI ordering")
        values[arm] = ((ce[burn] + dice[burn]) * weights[1]).mean()
    return values, selected, int(eligible.sum())


def component_gradients(loss, inputs, *, retain_graph):
    require(loss.ndim == 0 and bool(torch.isfinite(loss)), "Nonfinite audit loss")
    # The fixed J1 audit scale is exactly 1, so the saved native dtype is already unscaled.
    gradients = torch.autograd.grad(loss, inputs, retain_graph=retain_graph, allow_unused=False)
    return tuple(g.detach().cpu().contiguous().numpy() for g in gradients)


def gram_arrays(vectors):
    flat = [v.reshape(-1) for v in vectors]
    require(len({v.shape for v in flat}) == 1, "Gradient coordinates differ")
    gram = np.zeros((3, 3), dtype=np.float64)
    chunk = 1 << 19
    for left in range(0, len(flat[0]), chunk):
        block = np.stack([v[left:left + chunk].astype(np.float64) for v in flat])
        gram += np.einsum("ik,jk->ij", block, block)
    require(np.isfinite(gram).all(), "Nonfinite gradient Gram matrix")
    return gram


def gram_fields(gram):
    return dict(zip(FIELDS, (float(gram[0, 0]), float(gram[1, 1]), float(gram[2, 2]),
                             float(gram[0, 1]), float(gram[0, 2]), float(gram[1, 2])), strict=True))


def summarize_gram(gram):
    norms = np.sqrt(np.diag(gram))
    result = dict(zip(("j_norm", "aonly_norm", "an_norm"), map(float, norms), strict=True))
    for name, a, b in (("j_aonly_cosine", 0, 1), ("j_an_cosine", 0, 2), ("aonly_an_cosine", 1, 2)):
        denom = float(norms[a] * norms[b])
        result[name] = float(np.clip(gram[a, b] / denom, -1., 1.)) if denom else None
    return result


def measurements(names, components, scope, writer, case_id):
    sums = {name: np.zeros((3, 3), dtype=np.float64) for name in DOMAINS}
    for name, vectors in zip(names, zip(*components, strict=True), strict=True):
        gram = gram_arrays(vectors)
        writer.writerow({"case_id": case_id, "scope": scope, "tensor": name,
                         "elements": vectors[0].size, "dtype": str(vectors[0].dtype), **gram_fields(gram)})
        for domain, prefixes in DOMAINS.items():
            if name.startswith(prefixes):
                sums[domain] += gram
    return {domain: summarize_gram(gram) for domain, gram in sums.items()}


def archive_gradients(output, case_id, names, components):
    archive = output / "gradients" / (case_id + ".npz")
    arrays = {f"{component}/{name}": value for component, values in components.items()
              for name, value in zip(names, values, strict=True)}
    # Retain exact dense tensors for independent reprojection; Git carries the SHA and Gram terms.
    with archive.open("xb") as stream:
        np.savez(stream, **arrays)
    return {"file": archive.relative_to(output).as_posix(), "sha256": sha256(archive),
            "bytes": archive.stat().st_size, "tensors": len(arrays), "lossless": True}


def run_case(model, packet, weights, state, expected_decoder, output, writer):
    batch, regions, auxiliary = for_cuda(packet)
    step = packet["evidence"]["step"]
    case_id = f"{state['state']}_{step}"
    decoder_sha = state_hash(tensor_tree_cpu(model.pcss_decoder.state_dict()))
    require(decoder_sha == expected_decoder, "Decoder initialization changed across cases")
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad and any(
        name.startswith(prefix) for domain, prefix in DOMAINS.items() if domain != "proto_cv2_activation")]
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.float16):
        forward = forward_train(model, batch, regions, arm="paired", auxiliary=auxiliary,
                                class_weights=weights, output_size=(16, 16))
    finite_loss(forward)
    feature = forward["feature_a"]
    require(tuple(feature.shape) == (32, 64, 160, 160), "A Proto.cv2 shape differs from integration")
    names, inputs = zip(*named, (FEATURE, feature), strict=True)
    burn_losses, burn_indices, valid_rois = burn_only_losses(forward, auxiliary, weights)
    is_burn_batch = packet["evidence"].get("burn_audit_batch", False)
    require(not is_burn_batch or burn_indices, "The selected Burn batch has no eligible Burn")
    losses = {"j": forward["main"], "aonly": forward["auxiliary"]["a_only"]["loss"],
              "an": forward["auxiliary"]["pcss"]["loss"]}
    if burn_indices:
        losses.update(burn_aonly=burn_losses["a_only"], burn_an=burn_losses["pcss"])
    components = {
        label: component_gradients(loss, inputs, retain_graph=(i < len(losses) - 1))
        for i, (label, loss) in enumerate(losses.items())
    }
    require(all(p.grad is None for p in model.parameters()), "Audit VJP changed master .grad")
    values = {label: float(loss.detach()) for label, loss in losses.items()}
    peaks = memory()
    del forward, inputs, auxiliary, batch, losses, burn_losses, feature
    artifacts = archive_gradients(output, case_id, names, components)
    gradient_metrics = measurements(names, (components["j"], components["aonly"], components["an"]),
                                    "mixed", writer, case_id)
    burn = None
    if burn_indices:
        burn = {"count": len(burn_indices), "valid_mixed_rois": valid_rois,
                "selected_indices_zero_based": burn_indices, "normalization": "global Burn weight / eligible Burn count",
                "metrics": measurements(names, (components["j"], components["burn_aonly"], components["burn_an"]),
                                        "burn_only", writer, case_id)}
    return {**state, "case_id": case_id, "batch_step": step, "native_batch_sha256": packet["evidence"]["native_batch_sha256"],
            "decoder_initial_sha256": decoder_sha, "packet_evidence": packet["evidence"], "losses": values,
            "metrics": gradient_metrics, "burn": burn, "raw_archive": artifacts, "gpu_memory": peaks,
            "seconds_including_cpu_archive_and_reduction": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "gradients").mkdir()
    try:
        require(torch.__version__ == "2.8.0+cu128" and ultralytics.__version__ == "8.4.117"
                and torch.cuda.device_count() == 1, "Pinned single-CUDA native runtime differs")
        require(not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,
                "Native J1 TF32 settings differ")
        torch.set_num_threads(2)
        weights = weights_from_file(args.weights)
        model = build_j1(args.coco)
        decoder = tensor_tree_cpu(model.pcss_decoder.state_dict())
        checkpoint_missing = {"pcss_decoder." + name for name in decoder}
        decoder_sha = state_hash(decoder)
        cases = []
        with (args.output / "tensor_gram.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, ("case_id", "scope", "tensor", "elements", "dtype", *FIELDS),
                                    lineterminator="\n")
            writer.writeheader()
            for master, state in calibration_states(model, args.coco):
                for step in (*FIXED_STEPS, "burn"):
                    packet = load_burn_packet() if step == "burn" else load_packet(sealed_path(step))
                    if step == "burn":
                        packet["evidence"]["burn_audit_batch"] = True
                    missing, extra = model.load_state_dict(master, strict=False)
                    require(set(missing) == checkpoint_missing and not extra, "Native J1 state differs")
                    # Retaining the common A graph for several VJPs uses the integration's
                    # scoped deterministic ROIAlign setting on this Torch runtime.
                    with functorch_config.patch(donated_buffer=False):
                        row = run_case(model, packet, weights, state, decoder_sha, args.output, writer)
                    cases.append(row)
                    write_json(args.output / (row["case_id"] + ".json"), row)
                    stream.flush()
                    print(row["case_id"], row["raw_archive"]["sha256"],
                          round(row["seconds_including_cpu_archive_and_reduction"], 2), flush=True)
        write_json(args.output / "lambda_audit_raw.json", {"schema": "PCSS_V04_LAMBDA_AUDIT_V1", "split": "TRAIN",
            "execution_counts": {"A": len(cases), "N": len(cases), "VJP": 3 * len(cases) +
                                 2 * sum(c["burn"] is not None for c in cases),
                                 "optimizer_steps": 0, "training_epochs": 0, "VAL": 0, "TEST": 0},
            "runtime": {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                        "ultralytics": ultralytics.__version__, "amp_dtype": "float16", "gradient_scale": 1.},
            "decoder_initial_sha256": decoder_sha, "tensor_gram_sha256": sha256(args.output / "tensor_gram.csv"),
            "formal_lambda": None, "cases": cases})
    except Exception:
        write_json(args.output / "hold.json", {"status": "HOLD", "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
