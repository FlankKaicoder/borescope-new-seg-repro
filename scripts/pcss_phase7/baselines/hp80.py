"""Phase 7 B01. Widen the two YOLO26n classification towers before optimizer/EMA creation."""

from copy import deepcopy
from math import log, prod
from pathlib import Path

from tools.exp18.common import require, sha256

TOWERS = ("cv3", "one2one_cv3")
SUBBLOCKS = ("0.1", "1.0", "1.1")
STRIDES = (8, 16, 32)
INPUTS = (64, 128, 256)
PREFIX = "model.23."
SCORES = tuple(f"{PREFIX}{tower}.{i}." for tower in TOWERS for i in range(3))


def transfer_manifest(arch="nano"):
    """Expected incompatible tensors including normalization buffers, qualified by native key."""
    require(arch in ("nano", "small", "hp80"), "Unexpected transfer variant")
    width = {"nano": 64, "small": 128, "hp80": 80}[arch]
    source = max(80, width)
    rows = {}

    def row(name, src, dst, param=True):
        rows[name] = dict(source=list(src), target=list(dst), parameters=prod(dst) if param else 0)

    for base, c in zip(SCORES, INPUTS * 2):
        if arch == "nano":
            for suffix, n1, n2 in zip(SUBBLOCKS, (c, 1, source), (c, 1, width)):
                k = 3 if suffix == "1.0" else 1
                row(base + suffix + ".conv.weight", (source, n1, k, k), (width, n2, k, k))
                for key in ("weight", "bias", "running_mean", "running_var"):
                    row(base + suffix + ".bn." + key, (source,), (width,), not key.startswith("running_"))
        row(base + "2.weight", (80, source, 1, 1), (7, width, 1, 1))
        row(base + "2.bias", (80,), (7,))
    sem = 128 if arch == "small" else 64
    row(PREFIX + "proto.semseg.2.weight", (80, sem, 1, 1), (7, sem, 1, 1))
    row(PREFIX + "proto.semseg.2.bias", (80,), (7,))
    return rows


def _validate_transfer(source, target, expected):
    require(len(source) == len(target) == 844 and set(source) == set(target), "Unexpected COCO/Nano state keys")
    missing = {k for k in source if source[k].shape != target[k].shape}
    require(missing == set(expected), "Unexpected COCO transfer misses")
    for name, spec in expected.items():
        require(list(source[name].shape) == spec["source"] and list(target[name].shape) == spec["target"],
                "COCO shape drift: " + name)


def _native(model):
    return {k: v for k, v in model.state_dict().items() if k.startswith("model.")}


def _contract(model, width):
    import torch

    head = model.model[-1]
    n = 3055785 if width == 64 else 3086057
    require(len(model.model) == 24 and head.nc == 7 and head.nl == 3 and head.end2end
            and tuple(head.stride.tolist()) == STRIDES and head.proto.semseg[-1].in_channels == 64
            and head.proto.semseg[-1].out_channels == 7 and head.nm == 32
            and sum(p.numel() for p in model.model.parameters()) == n, "Expected unfused seven-class Nano")
    for tower in TOWERS:
        blocks = getattr(head, tower)
        require(len(blocks) == 3, "Pyramid depth differs")
        for block, dim in zip(blocks, INPUTS):
            require(block[0][0].conv.in_channels == dim and block[0][1].conv.out_channels == width
                    and block[1][0].conv.groups == width and block[1][1].conv.out_channels == width
                    and block[2].in_channels == width and block[2].out_channels == 7
                    and block[2].weight.dtype == torch.float32, "Unexpected classification tower")
    return head


def _new_towers(head, seed):
    """Build on CPU in an isolated RNG stream. Keep both branches' initial logits layers identical."""
    import torch
    from torch import nn

    require(type(seed) is int and 0 <= seed < 2**32, "Invalid HP80 seed")
    result = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        # Preserve original module types, activations and BN hyperparameters, including native eps/momentum.
        for tower in TOWERS:
            blocks = deepcopy(getattr(head, tower)).cpu()
            for i, (block, c, stride) in enumerate(zip(blocks, INPUTS, STRIDES)):
                for mod, inputs, k, groups in ((block[0][1], c, 1, 1), (block[1][0], 80, 3, 80),
                                              (block[1][1], 80, 1, 1)):
                    mod.conv = nn.Conv2d(inputs, 80, k, padding=k // 2, groups=groups, bias=False)
                    mod.bn = nn.BatchNorm2d(80, eps=mod.bn.eps, momentum=mod.bn.momentum)
                block[2] = nn.Conv2d(80, 7, 1)
                nn.init.constant_(block[2].bias, log(5 / 7 / (640 / stride) ** 2))
                if tower == "one2one_cv3":
                    # Native Detect duplicates cv3 before loading the two distinct COCO branches.
                    src = result["cv3"][i]
                    block[0][1].load_state_dict(src[0][1].state_dict())
                    block[1].load_state_dict(src[1].state_dict())
                    block[2].load_state_dict(src[2].state_dict())
            result[tower] = blocks
    return result


def _install(model, seed, source=None, reset=False):
    import torch

    head = _contract(model, 64)
    towers = _new_towers(head, seed)
    for tower, blocks in towers.items():
        old = getattr(head, tower)
        if source is not None:
            # Assign only the widened intermediate blocks. Leave bias_init, boxes, masks and B05 untouched.
            for i, block in enumerate(blocks):
                for pos in SUBBLOCKS:
                    mod = block.get_submodule(pos)
                    base = f"{PREFIX}{tower}.{i}.{pos}."
                    weights = {k: source[base + k] for k in mod.state_dict()}
                    require(all(torch.isfinite(v).all().item() for v in weights.values()), "Nonfinite COCO state")
                    if not reset:
                        mod.load_state_dict(weights, strict=True)
        blocks.requires_grad_(next(old.parameters()).requires_grad).train(old.training)
        blocks.to(device=next(old.parameters()).device)
    for tower in TOWERS:
        setattr(head, tower, towers[tower])
    _contract(model, 80)


def restore_structure(model):
    """Construct HP80 topology for immediate strict full-state loading on a fresh native seven-class graph."""
    _install(model, 0)
    return model


def apply(model, coco_path, seed=42, reset=False):
    """In-place on the seven-class E000 model. Does not load or overwrite the B05 prefix."""
    import torch
    from ultralytics.nn.tasks import load_checkpoint
    from scripts.pcss_phase6b.distill.prefix import tree_hash
    from tools.pcss_phase5.model import COCO_SHA256

    path = Path(coco_path)
    require(type(reset) is bool and path.is_file() and sha256(path) == COCO_SHA256, "HP80 COCO binding")
    rng = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        original, _ = load_checkpoint(str(path), device="cpu")
    reference = original.state_dict()
    before = _native(model)
    expected = transfer_manifest("nano")
    _validate_transfer(reference, before, expected)
    new = transfer_manifest("hp80")
    mid = {base + sub + "." for base in SCORES for sub in SUBBLOCKS}
    changed = tuple(sorted(mid | {base + "2." for base in SCORES}))

    def protected():
        return tree_hash({k: v for k, v in model.state_dict().items() if not k.startswith(changed)})

    old_hash = protected()
    _install(model, seed, reference, reset)
    final = _native(model)
    _validate_transfer(reference, final, new)
    require(old_hash == protected() and torch.equal(rng, torch.get_rng_state()), "HP80 native state or RNG drift")
    middle = {k: v for k, v in final.items() if k.startswith(tuple(mid))}
    require(len(middle) == 108 and sum(k.endswith("num_batches_tracked") for k in middle) == 18,
            "Unexpected intermediate BN state")
    if reset:
        require(all(torch.count_nonzero(v).item() == 0 for k, v in middle.items()
                    if k.endswith(("num_batches_tracked", "running_mean", "bn.bias")))
                and all(torch.all(v == 1).item() for k, v in middle.items()
                        if k.endswith(("running_var", "bn.weight"))), "HP80 reset leaked BN state")
    else:
        require(all(torch.equal(v.cpu(), reference[k]) for k, v in middle.items()), "HP80 COCO tower mismatch")
    for i, stride in enumerate(STRIDES):
        one = model.model[-1].cv3[i][2]
        two = model.model[-1].one2one_cv3[i][2]
        require(torch.equal(one.weight, two.weight) and torch.equal(one.bias, two.bias)
                and one.weight.data_ptr() != two.weight.data_ptr()
                and torch.equal(one.bias, torch.full_like(one.bias, log(5 / 7 / (640 / stride) ** 2))),
                "HP80 classification output initialization differs")
    return dict(variant="hp80-reset" if reset else "hp80", seed=seed, coco_sha256=COCO_SHA256,
                compatible=844-len(new), initialized=len(new) + (108 if reset else 0),
                shape_incompatible=new, original_incompatible=expected,
                train_native_params=sum(p.numel() for p in model.model.parameters()),
                protected_sha256=old_hash, middle_sha256=tree_hash(middle),
                output_sha256=tree_hash({k: final[k] for k in new}))
