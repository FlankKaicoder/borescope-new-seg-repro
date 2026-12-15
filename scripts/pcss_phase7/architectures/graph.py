"""Reuse B06 graph definitions for J0 and reconstruct unfused weights without a Trainer."""
from copy import deepcopy
from hashlib import sha256 as raw_sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from ultralytics.cfg import get_cfg
from ultralytics.nn.modules import Conv, Segment26
from ultralytics.nn.tasks import SegmentationModel

from tools.exp18.common import digest, require, sha256
from tools.exp18.checkpoint import state_hash
from tools.pcss_phase5 import model as prior
from scripts.pcss_phase6b.b06 import variants
from scripts.pcss_phase7.baselines.hp80 import transfer_manifest
from . import SPEC, SMALL


T02 = "2e972d1055f7ab703d9cd428e2c25faf81f98f04be1023bed7723e000777d71f"
TOWERS = ("cv2", "cv3", "cv4", "one2one_cv2", "one2one_cv3", "one2one_cv4")


def topology(graph, task):
    spec = SPEC[task]
    head = graph.model[-1]
    ch, levels = spec["channels"], spec["levels"]
    p2 = task == "B05"
    require(len(graph.model) == 24 and head.i == 23 and graph.end2end and head.end2end and
            type(head) is (variants.P2Segment if p2 else Segment26) and head.nl == len(levels) and
            list(head.f) == ([2, 16, 19, 22] if p2 else [16, 19, 22]) and set(head.f) <= set(graph.save)
            and head.stride.tolist() == graph.stride.tolist() == levels and (head.nc, head.nm, head.npr) == (7, 32, ch)
            and head.reg_max == 1 and type(head.dfl) is nn.Identity and
            all(len(getattr(head, name)) == len(levels) for name in TOWERS), "Unexpected segmentation topology")
    proto = head.proto
    require([b[0].conv.in_channels for b in head.cv2] == ([64] if p2 else []) + [ch, ch*2, ch*4]
            and [c.conv.in_channels for c in proto.feat_refine] == [ch*2, ch*4] and
            proto.cv3.conv.out_channels == 32 and proto.semseg[-1].out_channels == 7 and
            proto.upsample.stride == (2, 2) and len(proto.semseg) == 3, "Unexpected prototype channels")
    for block in (proto.cv2, proto.semseg[0]):
        require(type(block) is Conv and type(block.conv) is nn.Conv2d and type(block.bn) is nn.BatchNorm2d
                and type(block.act) is nn.SiLU and block.conv.in_channels == block.conv.out_channels == ch
                and block.conv.kernel_size == (3, 3) and all(p.dtype == torch.float32 for p in block.parameters()),
                "Unexpected precision block")
    require(sum(p.numel() for p in graph.parameters()) == spec["parameters"] and
            sum(1 for _ in graph.parameters()) == spec["optimizer_tensors"], "Unexpected native parameter count")


def t02_state(graph):
    """Invert the B06 mapping to verify every inherited tensor against T02 E000."""
    state = {}
    for key, value in graph.state_dict().items():
        if key.startswith(("model.23.p2_proj.", "model.23.p2_fuse.")):
            continue
        if key.startswith("model.23.") and not key.startswith("model.23.proto."):
            name, idx, suffix = key.removeprefix("model.23.").split(".", 2)
            require(name in TOWERS and int(idx) in range(4), "Unexpected P2 key")
            if idx == "0":
                continue
            key = f"model.23.{name}.{int(idx)-1}.{suffix}"
        require(key not in state, "Inherited tensor alias")
        state[key] = value.cpu()
    require(len(state) == 844, "T02 inherited tensor count")
    return state


def build(cfg, evidence):
    """Use the exact B06 source transfer before optional installation of the T02 prefix."""
    from scripts.pcss_phase6b.distill.prefix import install_prefix
    task, path = cfg["p7_task"], Path(cfg["coco_path"])
    spec = SPEC[task]
    require(variants.SMALL == SMALL and sha256(path) == cfg["coco_sha256"], "COCO identity")
    graph, mapping = variants.build(spec["variant"], cfg, path)
    expected = transfer_manifest("small" if task == "B04" else "nano")
    require(mapping["missing"] == sorted(expected) and mapping["initialized"] == spec["transfer_misses"]
            and mapping["compatible"] + mapping["initialized"] == 844, "B06 transfer manifest")
    topology(graph, task)
    rng = torch.get_rng_state()
    evidence.update(spec=spec, prefix=None, compatible=mapping["compatible"], missing=mapping["initialized"],
                    missing_keys_sha256=digest(mapping["missing"]))
    if task == "B05":
        prefix = cfg["prefix"]
        evidence["prefix"] = install_prefix(graph, prefix["path"], prefix["sha256"], "nano")
        inherited = state_hash(t02_state(graph))
        require(inherited == T02, "P2 must preserve the T02 backbone, P3-P5 heads and Proto")
        evidence.update(inherited_sha256=inherited, extra_states=len(graph.state_dict())-844)
    graph.args = get_cfg(overrides={
        "task": "segment", "model": str(path), "data": "EXP18_FROZEN_TRAIN_ONLY", "device": "0",
        "seed": 42, "epochs": 200, "batch": 32, "nbs": 32, "imgsz": 640, "workers": 2,
        "optimizer": "AdamW", "lr0": .01, "lrf": .01, "momentum": .937, "weight_decay": .0005,
        "cos_lr": False, "warmup_epochs": 3., "warmup_bias_lr": .1, "warmup_momentum": .8,
        "amp": True, "deterministic": True, "compile": False, "patience": 0, "val": False,
        "plots": False, "save": False, "resume": False, "cache": False, "fraction": 1.,
        "single_cls": False, "overlap_mask": True, "mask_ratio": 4, **prior.AUGMENTATION,
    })
    graph.cuda().train()
    graph._phase5_arm, graph._phase5_supcon = "j0", cfg["supcon"]
    graph.criterion = graph.init_criterion()
    require(torch.equal(torch.get_rng_state(), rng), "Setup consumed CPU RNG")
    return graph, raw_sha256(rng.numpy().tobytes()).hexdigest()


def semantic(graph):
    """Same B06 local Conv+BN+SiLU protection, without the Nano-only class check."""
    block = graph.model[-1].proto.semseg[0]
    require(type(block) is Conv and "forward" not in vars(block), "Semantic guard already installed")
    block.forward = MethodType(variants.local_fp32, block)


def precision_wrapper(graph):
    from tools.pcss_phase2.runtime import PRECISION_FILE, PRECISION_SHA
    require(sha256(PRECISION_FILE) == PRECISION_SHA, "Historical Proto precision code changed")
    spec = spec_from_file_location("p7_historical_precision", PRECISION_FILE)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if type(graph.model[-1]) is variants.P2Segment:
        return module.ProtoCV2Precision(graph)
    topology(graph, "B04")

    class SmallPrecision(module.ProtoCV2Precision):
        # Only the historical constructor hard-codes 64. Keep its forward,
        # backward and dtype checks intact for the audited 128-channel block.
        def __init__(self, model):
            proto = model.model[-1].proto
            self.cv2, self.cv3 = proto.cv2, proto.cv3
            self.evidence = self._stack = None

    return SmallPrecision(graph)


def select_p2_view(model, view):
    """Preserve the P5 dense or E2E view contract for the exact P2 subclass."""
    from tools.pcss_phase5.eval import DENSE, END_TO_END
    head = model.model[-1]
    require(view in (DENSE, END_TO_END) and not model.training and type(head) is variants.P2Segment and
            head.stride.tolist() == [4, 8, 16, 32] and all(len(getattr(head, key)) == 4 for key in TOWERS),
            "Unfused B06 P2 view required")
    desired = view == END_TO_END
    model.end2end = desired
    model.set_head_attr(max_det=300, agnostic_nms=False)
    require(model.end2end is desired and head.end2end is desired and head.max_det == 300
            and head.agnostic_nms is False, "P2 prediction view changed")
    return model


def restore_into(graph, task, state, expected_sha256):
    """For CPU evaluation/export. Training recovery uses unmodified P5 owner-bound restore()."""
    require(task in SPEC and next(graph.parameters()).device.type == "cpu" and
            state_hash(state) == expected_sha256, "CPU recovery identity")
    with torch.random.fork_rng(devices=[]):
        if task == "B05":
            variants.extend(graph)
    topology(graph, task)
    graph.load_state_dict(state, strict=True)
    require(state_hash(graph.state_dict()) == expected_sha256, "CPU strict reload changed state")
    return graph


def restore_role(payload, task, role):
    """Rebuild a verified CPU MASTER/EMA payload before choosing a prediction view."""
    require(role in ("MASTER", "EMA") and payload["bindings"]["execution_id"] == task
            and payload["policy"]["arm"] == "j0" and payload["class_names"] == dict(enumerate(prior.CLASSES)),
            "Expected a verified B04 or B05 J0 checkpoint")
    with torch.random.fork_rng(devices=[]):
        graph = SegmentationModel(deepcopy(payload["model_config"]), nc=7, ch=3, verbose=False)
    graph.names, graph.task = payload["class_names"].copy(), "segment"
    state = payload["state"] if role == "MASTER" else payload["ema"]["state"]
    return restore_into(graph, task, state, payload["role_state_sha256"][role]).eval()
