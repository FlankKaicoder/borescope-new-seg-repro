"""Single-scale spatial pretraining with the same A route and weighted objective in both arms."""

from contextlib import ExitStack, nullcontext
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from tools.exp18.checkpoint import state_hash
from tools.exp18.common import require, sha256
from tools.pcss_phase5 import model as native
from tools.pcss_v04.core import PCSSDecoder, IGNORE_INDEX, weighted_instance_loss
from tools.pcss_v04.train_model import _apply_decoder
from tools.pcss_v04.integration_cuda import weights_from_file
from scripts.pcss_phase6b.distill import run as kd
from scripts.pcss_phase7.a01 import probe as a01
from . import plan, transfer


def make():
    """Load the exact T02 E000 state. Discard inactive heads from the optimizer, not the model."""
    spec = a01.read_manifest()
    model, _, prefix_pin = a01.model_and_projection()
    key = "T02/E000.pt"
    start = a01.load_master(model, spec["checkpoints"][key], key, prefix_pin)
    require(start == plan.INITIAL and a01.frozen_hash(model) == start, "Unexpected E000 state")
    model.train().cuda()
    before, frozen = transfer.split(model)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(transfer.ALLOWED))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        decoder = PCSSDecoder()
    decoder_pin = state_hash(decoder.state_dict())
    require(decoder_pin == "c3960257500ac87103702fd9b2a9bc042e691779008832f4d6d81643eb6d24fb",
            "Expected P5 decoder identity")
    model.add_module("pcss_decoder", decoder.train().cuda())
    named = {k: p for k, p in model.named_parameters() if p.requires_grad}
    require(all(k.startswith(transfer.ALLOWED+("pcss_decoder.",)) for k in named)
            and sum(k.startswith("pcss_decoder.") for k in named) == 4, "Unexpected optimizer subset")
    opt = torch.optim.AdamW(named.values(), lr=kd.schedule(1), betas=(.9, .999), eps=1e-8,
                            weight_decay=.01, foreach=False, fused=False)
    path = Path("/root/autodl-tmp/pcss_v04_integration_20261130/weights.json")
    require(path.resolve(strict=True) == path and sha256(path) == plan.WEIGHTS, "Fixed weights")
    weights = weights_from_file(path)
    counters = {k: int(v) for k, v in before.items() if k.endswith("num_batches_tracked")}
    require(counters and len(counters) == len(native._n_batch_norms(model)), "BN inventory")
    identity = dict(initial=start, decoder=decoder_pin, before=state_hash(before), frozen=state_hash(frozen),
                    names=list(named), bn0=counters)
    return model, opt, weights, identity


def train_a(model, images):
    """Same saved-tensor offload policy for A-only and AN. No numeric cast or microbatching."""
    previous, saved = images, []
    for i in range(23):
        layer = model.model[i]
        if layer.f != -1:
            previous = (saved[layer.f] if isinstance(layer.f, int)
                        else [previous if j == -1 else saved[j] for j in layer.f])
        with (torch.autograd.graph.save_on_cpu(pin_memory=True) if i < 2 else nullcontext()):
            previous = layer(previous)
        saved.append(previous if i in model.save or i in native.PARENTS else None)
    proto = model.model[-1].proto
    parents = [saved[i] for i in native.PARENTS]
    require(tuple(tuple(v.shape[1:]) for v in parents) == native.PYRAMID_SHAPES, "Neck geometry changed")
    feature = parents[0]
    for i, refine in enumerate(proto.feat_refine):
        feature = feature + F.interpolate(refine(parents[i+1]), scale_factor=2**(i+1), mode="nearest")
    return proto.cv2(proto.upsample(proto.cv1(proto.feat_fuse(feature))))


def losses(model, packet, auxiliary, weights, paired):
    modules = native._n_batch_norms(model)
    statistics = {}
    images = packet["native_batch"]["img"]
    count = 28 if packet["source_step"] % 21 == 0 else 32
    require(images.dtype == torch.uint8 and images.shape == (count, 3, 640, 640), "Expected original TRAIN batch")
    with ExitStack() as stack:
        for key, module in modules.items():
            stack.callback(module.register_forward_pre_hook(native._capture_a_statistics(key, statistics)).remove)
        feature_a = train_a(model, images.cuda().float().div_(255.))
    require(feature_a.shape == (count, *native.PROTO_SHAPE) and feature_a.requires_grad
            and feature_a.dtype == torch.float32 and set(statistics) == set(modules), "Invalid A route")
    feature_n = None
    if paired:
        normal = auxiliary["normal_images"].cuda()
        if normal.dtype == torch.uint8:
            normal = normal.float().div_(255.)
        feature_n = native._forward_normal(model, normal, modules, statistics)
        require(not feature_n.requires_grad and feature_n.grad_fn is None, "N gradient path")
    target = auxiliary["target"].cuda()
    labels = auxiliary["foreground_class"].cuda()
    keep = target.ne(IGNORE_INDEX)
    require(len(target) > 0 and target.shape == (len(labels), 16, 16) and keep.flatten(1).any(1).all()
            and ((labels > 0) & (labels < 7)).all()
            and ((~keep) | (target == 0) | (target == labels[:, None, None])).all(), "Quality-filtered denominator")
    logits = _apply_decoder(model.pcss_decoder, feature_a, auxiliary["boxes_a"].cuda(), (16, 16),
                            feature_n=feature_n, boxes_n=auxiliary["boxes_n"].cuda() if paired else None)
    terms = weighted_instance_loss(logits, target, labels, weights[labels])
    require(int(terms["valid_instances"]) == len(labels) and torch.isfinite(terms["loss"])
            and float(terms["loss"].detach()) > 0, "Auxiliary loss")
    details = dict(valid=int(keep.sum()), foreground=int((target > 0).sum()),
                   empty_foreground=int(((target > 0).flatten(1).sum(1) == 0).sum()),
                   normal_used=len(feature_n) if paired else 0, bn_layers=len(statistics),
                   **{k: float(terms[k].detach()) for k in ("loss", "ce", "dice")})
    return terms["loss"], details


def step_once(model, opt, weights, packet, auxiliary, meta, task, index, *, measure=False):
    tick = time.monotonic()
    paired = task == "D02NP"
    require(task in plan.TASKS and 1 <= index <= plan.N, "Task clock")
    opt.zero_grad(set_to_none=True)
    lr = kd.schedule(index)
    opt.param_groups[0]["lr"] = lr
    modules = native._n_batch_norms(model)
    bn0 = torch.stack([m.num_batches_tracked for m in modules.values()])
    total, row = losses(model, packet, auxiliary, weights, paired)
    require(torch.equal(bn0+1, torch.stack([m.num_batches_tracked for m in modules.values()])), "A-only BN clock")
    total.backward()
    trained = [p for p in model.parameters() if p.requires_grad]
    require(all((p.grad is not None) == p.requires_grad for p in model.parameters()), "Unexpected trainable graph")
    def norm(module):
        return float(torch.stack([p.grad.norm() for p in module.parameters() if p.grad is not None]).norm())
    decoder_norm = norm(model.pcss_decoder)
    backbone_norm, p3_norm, proto_norm = norm(model.model[0]), norm(model.model[16]), norm(model.model[23].proto.cv2)
    require(min(decoder_norm, backbone_norm, p3_norm, proto_norm) > 0., "Disconnected gradient")
    grad = float(torch.nn.utils.clip_grad_norm_(trained, 10., error_if_nonfinite=True, foreach=False))
    if not measure:
        opt.step()
        require(all(int(opt.state[p]["step"]) == index for p in trained), "Missing AdamW update")
        require(torch.stack([p.detach().isfinite().all() for p in trained]).all(), "Nonfinite state")
    opt.zero_grad(set_to_none=True)
    row.update(update=index, source=packet["source_step"], receipt=meta["sha256"], labels=meta["classes"],
               rois=len(meta["keys"]), normal_slots=meta["n_count"], native=meta["native"], trace=meta["trace"],
               adamw_calls=int(not measure), lr=lr, grad=grad, decoder_grad=decoder_norm, p3_grad=p3_norm,
               first_grad=backbone_norm, proto_grad=proto_norm)
    require(row["normal_used"] == (meta["n_count"] if paired else 0), "N route count")
    torch.cuda.synchronize()
    return row, time.monotonic()-tick


def check_state(model, opt, identity, step):
    active, other = transfer.split(model)
    restricted = {k: t for k, t in other.items() if not k.startswith("pcss_decoder.")}
    require(state_hash(restricted) == identity["frozen"], "Inactive heads changed")
    require(all(int(active[k]) == initial+step for k, initial in identity["bn0"].items()), "BN update count")
    require(all(t.isfinite().all() and (not k.endswith(".running_var") or t.min() >= 0) for k, t in active.items()),
            "Nonfinite active parameters or buffers")
    if step:
        require(len(opt.state) == len(identity["names"]) and all(
            int(v["step"]) == step and v["exp_avg"].isfinite().all() and v["exp_avg_sq"].isfinite().all()
            for v in opt.state.values()), "AdamW recovery state")
    else:
        require(not opt.state, "Dirty E0")
