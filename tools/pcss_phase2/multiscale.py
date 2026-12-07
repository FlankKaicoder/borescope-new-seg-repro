"""Two-scale AN supervision with the original Proto and a separate P3 decoder."""

from contextlib import contextmanager
import random
from time import perf_counter

import torch

from tools.exp15.regions import P3_LAYER
from tools.exp18.common import require
from tools.pcss_v04.core import FEATURE_CHANNELS, IGNORE_INDEX, PCSSDecoder, weighted_instance_loss
from tools.pcss_v04.train_model import DECODER_PREFIX, _active_rows, attach_pcss, forward_train, require_decoder_grad_state


P3_DECODER_PREFIX = "pcss_p3_decoder."
MULTISCALE_DECODER_PREFIXES = (DECODER_PREFIX, P3_DECODER_PREFIX)
LOSS_WEIGHT = 12.0
ROI_SIZE = (16, 16)


def attach_multiscale(model, *, decoder_seed):
    """Attach before optimizer and EMA setup, preserving the original Proto init."""
    require(type(decoder_seed) is int and decoder_seed >= 0, "Expected an explicit nonnegative PCSS decoder seed")
    require(not hasattr(model, "pcss_p3_decoder"), "A P3 decoder is already attached")
    proto = getattr(model, "pcss_decoder", None)
    if proto is None:
        proto = attach_pcss(model, decoder_seed=decoder_seed)
    require(type(proto) is PCSSDecoder, "The original PCSS Proto decoder is required")
    reference = next(proto.parameters())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(decoder_seed)
        p3 = PCSSDecoder().to(device=reference.device, dtype=reference.dtype).train(model.training)
    model.add_module("pcss_p3_decoder", p3)
    return p3


def require_multiscale_grad_state(model, *, active):
    require_decoder_grad_state(model, active=active)
    parameters = list(model.pcss_p3_decoder.parameters())
    require(bool(parameters) and all((p.grad is not None) == active for p in parameters),
            "P3 decoder gradient activity differs from shared PCSS target eligibility")


@contextmanager
def _capture_p3(model):
    head = model.model[-1]
    index = head.f[0]
    require(index == P3_LAYER and index < head.i, "Segment P3 differs from the native J1 P3 route")
    captured = {}

    def observe(_module, _inputs, output):
        side = "a" if torch.is_grad_enabled() else "n"
        require(side not in captured, f"Unexpected repeated P3 {side.upper()} call")
        captured[side] = output

    with model.model[index].register_forward_hook(observe):
        yield captured


def _p3_loss(model, captured, batch, auxiliary, class_weights):
    from torchvision.ops import roi_align

    a, n = captured["a"], captured["n"]
    height, width = batch["img"].shape[-2:]
    feature_h, feature_w = a.shape[-2:]
    stride = height // feature_h
    require(a.ndim == n.ndim == 4 and a.shape[1] == FEATURE_CHANNELS and n.shape[1:] == a.shape[1:]
            and a.shape[0] == len(batch["img"]) and n.shape[0] == len(auxiliary["normal_images"])
            and a.requires_grad and a.grad_fn is not None and not n.requires_grad and n.grad_fn is None,
            "Expected live P3 A and detached P3 N from the original matched pass")
    require(stride == 8 and height == stride * feature_h and width == stride * feature_w,
            "Observed P3 spatial scale differs from stride 8")
    target, keep = _active_rows(auxiliary, a.device)
    labels = auxiliary["foreground_class"].to(device=a.device)[keep]
    weights = torch.as_tensor(class_weights, dtype=torch.float32, device=a.device)[labels]
    boxes_a = auxiliary["boxes_a"].to(device=a.device, dtype=torch.float32)[keep]
    boxes_n = auxiliary["boxes_n"].to(device=a.device, dtype=torch.float32)[keep]
    require(boxes_a.shape == boxes_n.shape and torch.equal(boxes_a[:, 1:], boxes_n[:, 1:]),
            "Aligned P3 A and N ROI coordinates differ")
    with torch.autocast(a.device.type, enabled=False):
        args = {"spatial_scale": 1 / stride, "sampling_ratio": 2, "aligned": True}
        pooled_a = roi_align(a.float(), boxes_a, ROI_SIZE, **args)
        pooled_n = roi_align(n.detach().float(), boxes_n, ROI_SIZE, **args)
        delta = pooled_a - pooled_n
    logits = model.pcss_p3_decoder(delta)
    return weighted_instance_loss(logits, target[keep], labels, weights)


def forward_multiscale(model, batch, regions, *, auxiliary, class_weights, output_size=ROI_SIZE):
    """Pair once, read out both strides and apply the same frozen semantic targets."""
    require(tuple(output_size) == ROI_SIZE and hasattr(model, "pcss_p3_decoder"),
            "C3 requires fixed 16×16 targets and its independent P3 decoder")
    with _capture_p3(model) as p3:
        output = forward_train(model, batch, regions, arm="pcss", auxiliary=auxiliary,
                               class_weights=class_weights, output_size=ROI_SIZE)
    proto = output["auxiliary"]["pcss"]
    active = output["decoder_active"]
    require(set(p3) == ({"a", "n"} if active else {"a"}) and output["n_forward"] == active,
            "C3 did not reuse exactly the original P3 A/N passes")
    spatial = _p3_loss(model, p3, batch, auxiliary, class_weights) if active else dict(proto)
    require(spatial["valid_instances"] == proto["valid_instances"], "C3 eligibility differs across scale")
    output["auxiliary"]["pcss_p3"] = spatial
    output["weighted_auxiliary"] = LOSS_WEIGHT * proto["loss"] + LOSS_WEIGHT * spatial["loss"]
    output["feature_a_p3"] = p3["a"] if active else None
    output["feature_n_p3"] = p3.get("n")
    return output


def audit_roi_support(prepared, packet, *, index=None):
    """Measure real replayed interpolation footprints without filtering any bin or ROI.

    A feature cell is fully supported if every common-Valid input pixel in its
    nominal stride block is valid. The pooled 0/1 indicator then measures valid
    interpolation mass under the actual ROIAlign operator. Convolutional
    receptive fields can extend beyond these nominal footprints.
    """
    import numpy as np
    from torchvision.ops import roi_align
    from tools.exp18.data import cpu_rng_equal, tensor_summary
    from tools.exp18.replay import DecodedAssets
    from tools.pcss_v04.train_packets import _slot_context, _train_index

    start = perf_counter()
    aux = packet["auxiliary"]
    evidence = packet["evidence"]
    target, keep = _active_rows(aux, torch.device("cpu"))
    require(all(aux[key].device.type == "cpu" for key in ("target", "boxes_a", "boxes_n"))
            and tuple(target.shape[-2:]) == ROI_SIZE, "C3 support audit requires the pre-device frozen packet")

    def rng_snapshot():
        state = np.random.get_state()
        return {"python": random.getstate(), "numpy": (state[0], state[1].copy(), *state[2:]),
                "torch_cpu": torch.get_rng_state().clone()}

    def finish():
        require(cpu_rng_equal(rng, rng_snapshot()) and all(
            tensor_summary(aux[field])["bytes_sha256"] == expected_hash
            for field, expected_hash in expected.items()), "C3 support audit changed RNG or the frozen ROI packet")
        return {**report, "targets_and_boxes_verified": True, "cpu_rng_unchanged": True,
                "elapsed_seconds": perf_counter() - start}

    rng = rng_snapshot()
    expected = {"target": evidence["target_bytes_sha256"], "boxes_a": evidence["boxes_a_bytes_sha256"],
                "boxes_n": evidence["boxes_n_bytes_sha256"]}
    boxes = aux["boxes_a"][keep].clone()
    foreground = target[keep] > 0
    supervised = target[keep] != IGNORE_INDEX
    report = {"input_roi_target_sha256": expected["target"], "input_boxes_a_sha256": expected["boxes_a"],
              "input_boxes_n_sha256": expected["boxes_n"],
              "selected_rois": len(target), "active_rois": len(boxes),
              "supervised_bins": int(supervised.sum()), "foreground_bins": int(foreground.sum()),
              "targets_shared_and_unchanged": True, "strides": {}, "cross_stride_support": None}
    if not len(boxes):
        return finish()

    index = index if index is not None else _train_index()
    assets = DecodedAssets()
    im_files = prepared.batch["im_file"]
    sources = tuple(index.source_for_image(name) for name in im_files)
    slots = {a: n for n, a in enumerate(prepared.plan.selected_a_slots)}
    trusted_by_slot = {}
    for a_row in prepared.plan.a_rows:
        row = prepared.native_rows[a_row]
        trusted_by_slot[row["slot"]] = index.by_polygon[row["polygon_id"]]
    ordered_slots = sorted({int(x) for x in boxes[:, 0].tolist()})
    height, width = prepared.batch["img"].shape[-2:]
    masks = []
    for local, slot in enumerate(ordered_slots):
        context = _slot_context(prepared, slot, slots[slot], sources, index, assets,
                                trusted_by_slot[slot], (height, width))
        masks.append(torch.from_numpy(context["valid"]))
        boxes[aux["boxes_a"][keep, 0] == slot, 0] = local
    assets.postcheck()
    canvas = torch.stack(masks)
    support_by_stride = {}
    for stride in (4, 8):
        feature_h, feature_w = height // stride, width // stride
        cells = canvas.reshape(len(masks), feature_h, stride, feature_w, stride).all(dim=4).all(dim=2)
        support = roi_align(cells[:, None].float(), boxes, ROI_SIZE, spatial_scale=1 / stride,
                            sampling_ratio=2, aligned=True)[:, 0]
        full = support >= (1 - 1e-6)
        support_by_stride[stride] = full
        side = (boxes[:, 3:] - boxes[:, 1:3]) / stride
        weak = supervised & ~full
        report["strides"][str(stride)] = {
            "nominal_roi_shorter_than_one_cell": int((side.amin(dim=1) < 1).sum()),
            "supervised_bins_incompletely_supported": int(weak.sum()),
            "foreground_bins_incompletely_supported": int((foreground & ~full).sum()),
            "rois_with_incomplete_supervised_support": int(weak.flatten(1).any(dim=1).sum()),
            "mean_valid_interpolation_mass_on_supervised_bins": float(support[supervised].mean()),
        }
    proto, p3 = support_by_stride[4], support_by_stride[8]
    report["cross_stride_support"] = {
        "supervised_bins_fully_supported_only_in_proto": int((supervised & proto & ~p3).sum()),
        "supervised_bins_fully_supported_only_in_p3": int((supervised & ~proto & p3).sum()),
        "supervised_bins_fully_supported_in_both": int((supervised & proto & p3).sum()),
        "supervised_bins_incomplete_in_both": int((supervised & ~proto & ~p3).sum()),
    }
    return finish()
