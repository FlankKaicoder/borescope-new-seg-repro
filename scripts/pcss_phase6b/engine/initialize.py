"""Initialize a seven-class YOLO26n model for a sealed Phase 6 TRAIN arm."""
from copy import deepcopy
import hashlib
from pathlib import Path
from unittest.mock import patch

from scripts.pcss_phase6b.replay_s.ledger import RECIPES, SEEDS
from tools.exp18.common import require, sha256
from tools.pcss_phase5 import model as p5

# Exact START.json fields from the three SHA-bound Phase 5 run-03 archives.
NATIVE_42 = "37baeaa58fd3c533ecdf4475e9f70c2d9d12ff04629df0dfde181ce44fa7eda7"
PROJECTION_42 = "9912b89daa02a07858bc43c13fc3cc0105858b9ce4d238dd76d9e1af3774faae"
DECODER_42 = "c3960257500ac87103702fd9b2a9bc042e691779008832f4d6d81643eb6d24fb"
POST_NATIVE_42 = "c1320537e4873439daa1a7eb17f91b49628efac41599ce63bcbc561636c7eeba"
ADAMW_NATIVE = "478d52008c205bc369ea9a2bf40ad8102b150bcdcf9b8ebb3745956d53476236"


def _check(arm, cfg):
    require(arm in p5.ARMS and type(cfg["seed"]) is int and type(cfg["decoder_seed"]) is int
            and cfg["seed"] == cfg["decoder_seed"] and cfg["seed"] in SEEDS and cfg["recipe"] in RECIPES
            and cfg["schedule_epochs"] == 200 and cfg["coco_sha256"] == p5.COCO_SHA256,
            "Expected an approved H200 Nano recipe and matching seeds")
    require(cfg["proto_fp32"] is True and cfg["semantic_precision"] == p5.SEMANTIC_FP32_POLICY
            and cfg["amp_initial_scale"] == 1.0, "Retain both local precision safeguards and AMP initialization")
    prefix = cfg.get("prefix")
    if prefix is not None:
        require(isinstance(prefix,dict) and set(prefix) == {"path","sha256"}
                and Path(prefix["path"]).is_absolute() and isinstance(prefix["sha256"],str)
                and len(prefix["sha256"]) == 64 and all(c in "0123456789abcdef" for c in prefix["sha256"]),
                "A B05 prefix requires its own absolute path and pinned SHA256")


def _build(arm, cfg, transfer):
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
    from ultralytics.utils.torch_utils import init_seeds
    from tools.exp15.regions import add_projection
    from tools.pcss_v04.train_model import attach_pcss

    seed = cfg["seed"]
    coco = Path(cfg["coco_path"])
    require(coco.is_file() and sha256(coco) == cfg["coco_sha256"] == p5.COCO_SHA256, "COCO binding")
    init_seeds(seed, deterministic=True)
    source, _ = load_checkpoint(str(coco))
    require(len(source.names) == 80 and next(source.parameters()).device.type == "cpu", "COCO CPU source")
    model = SegmentationModel(deepcopy(source.yaml), nc=len(p5.CLASSES), ch=3, verbose=False)
    p5._validate_topology(model)
    model.names = dict(enumerate(p5.CLASSES))
    model.load(source, verbose=False)
    aug = {**p5.AUGMENTATION, "scale": RECIPES[cfg["recipe"]]}
    model.args = get_cfg(overrides={
        "task": "segment", "model": str(coco), "data": "EXP18_FROZEN_TRAIN_ONLY",
        "device": "0", "seed": seed, "epochs": cfg["schedule_epochs"], "batch": 32, "nbs": 32,
        "imgsz": 640, "workers": 2, "optimizer": "AdamW", "lr0": .01, "lrf": .01,
        "momentum": .937, "weight_decay": .0005, "cos_lr": False, "warmup_epochs": 3.,
        "warmup_bias_lr": .1, "warmup_momentum": .8, "amp": True, "deterministic": True,
        "compile": False, "patience": 0, "val": False, "plots": False, "save": False,
        "resume": False, "cache": False, "fraction": 1., "single_cls": False,
        "overlap_mask": True, "mask_ratio": 4, **aug,
    })
    require(model.args.seed == seed and all(getattr(model.args,k) == v for k,v in aug.items()), "Augmentation drift")
    rng = torch.get_rng_state()
    prefix = cfg.get("prefix")
    if prefix is not None:
        from scripts.pcss_phase6b.distill.prefix import install_prefix
        transfer.update(install_prefix(model, prefix["path"], prefix["sha256"], "nano"))
        require(torch.equal(torch.get_rng_state(),rng), "B05 consumed the projection RNG")
    if arm != "j0":
        # fork_rng inherits the post-native RNG of this seed, then restores it.
        add_projection(model)
    model.cuda().train()
    if arm == "pcss":
        attach_pcss(model, decoder_seed=cfg["decoder_seed"])
    require(torch.equal(torch.get_rng_state(), rng), "Auxiliary initialization advanced the native CPU RNG")
    model._phase5_arm = arm
    model._phase5_supcon = cfg["supcon"]
    model.criterion = model.init_criterion()
    return model, hashlib.sha256(rng.numpy().tobytes()).hexdigest()


def initialize(arm, config):
    """Phase 5 adapter and identity, plus recipe, decoder_seed and optional transfer receipt."""
    _check(arm, config)
    transfer = {}

    def builder(branch, cfg):
        require(branch == arm and cfg is config, "Unexpected concurrent initialization")
        return _build(branch, cfg, transfer)

    # Use the unchanged optimizer groups, scheduler, EMA, native state hashing, precision and scaler.
    # Each arm runs in a separate process. Restore the historical constructor even on failure.
    with patch.object(p5, "_build_model", builder):
        adapter, identity = p5.initialize(arm, config)
    require(identity["native_adamw_signature_sha256"] == ADAMW_NATIVE
            and bool(transfer) == (config.get("prefix") is not None), "Initialization topology")
    if config["seed"] == 42:
        require((transfer or identity["initial_native_state_sha256"] == NATIVE_42)
                and identity["post_native_cpu_rng_sha256"] == POST_NATIVE_42
                and identity["initial_projection_sha256"] == (None if arm=="j0" else PROJECTION_42)
                and identity["initial_decoder_sha256"] == (DECODER_42 if arm=="pcss" else None),
                "Seed42 differs from the pinned Phase 5 initialization")
    return adapter, {**identity, "recipe":config["recipe"], "decoder_seed":config["decoder_seed"],
                     "prefix":transfer or None}
