"""Seed42 native YOLO11n-seg J0 with the frozen Phase 2 numerical path."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from tools.exp18.common import digest, require, sha256
from tools.exp18.data import AUGMENTATION, CLASSES

# Native entries of the accepted PCSS integration optimizer contract. The
# signature keeps parameter order and settings, including the frozen DFL weight
# carried by the upstream optimizer but never updated.
NATIVE_ADAMW_SIGNATURE = "37d2edfaec208a124c38c080b2f1f0055805c6e6c81aca834f94c1343adaff04"
NATIVE_ADAMW_GROUP_COUNTS = (101, 90, 100)
TRAINING_ONLY_PREFIXES = ("region_projection.", "pcss_decoder.", "pcss_p3_decoder.", "state_head.")


def _build_native(coco, seed):
    """Use the native portion of the Phase 2 build_j1 constructor."""
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
    from ultralytics.utils.torch_utils import init_seeds

    init_seeds(seed, deterministic=True)
    source, _ = load_checkpoint(str(coco))
    require(len(source.names) == 80, "Expected the frozen 80-class COCO initialization")
    model = SegmentationModel(deepcopy(source.yaml), nc=len(CLASSES), ch=3, verbose=False)
    model.names = dict(enumerate(CLASSES))
    model.load(source)
    model.args = get_cfg(overrides={
        "task": "segment", "model": str(coco), "data": "EXP18_FROZEN_TRAIN_ONLY",
        "device": "0", "seed": seed, "epochs": 200, "batch": 32, "nbs": 32,
        "imgsz": 640, "workers": 2, "optimizer": "AdamW", "lr0": .01, "lrf": .01,
        "momentum": .937, "weight_decay": .0005, "cos_lr": False, "warmup_epochs": 3.,
        "warmup_bias_lr": .1, "warmup_momentum": .8, "amp": True, "deterministic": True,
        "compile": False, "patience": 0, "val": False, "plots": False, "save": False,
        "resume": False, "cache": False, "fraction": 1., "single_cls": False,
        "overlap_mask": True, "mask_ratio": 4, **AUGMENTATION,
    })
    for name, parameter in model.named_parameters():
        if parameter.is_floating_point():
            parameter.requires_grad_(".dfl" not in name)
    return model.cuda().train()


def initialize_j0(config):
    """Build the exact native MASTER, AdamW, schedule, scaler and native EMA."""
    import torch
    import torchvision
    import ultralytics
    from ultralytics.utils.torch_utils import ModelEMA

    from tools.exp18.native_adapter import COCO_SHA256, INITIAL_NATIVE, _legacy_state_hash
    from tools.exp18.optimizer import HeadAwareEMA
    from tools.pcss_phase2.runtime import DECODER_PREFIXES, precision_wrapper
    from tools.pcss_v04.integration_cuda import optimizer_for, optimizer_signature

    require(config["seed"] == 42 and config["amp_initial_scale"] == 1.0,
            "J0 requires the approved Seed42 AMP initialization")
    require((torch.__version__, torchvision.__version__, ultralytics.__version__, torch.version.cuda)
            == ("2.8.0+cu128", "0.23.0+cu128", "8.4.117", "12.8") and torch.cuda.device_count() == 1,
            "The pinned single-CUDA native Phase 2 environment differs")
    require(torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3080 Ti"
            and not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,
            "The pinned training GPU or TF32 policy differs")
    torch.set_num_threads(2)
    coco = Path(config["coco_path"])
    require(sha256(coco) == config["coco_sha256"] == COCO_SHA256, "Frozen COCO identity differs")

    model = _build_native(coco, config["seed"])
    native_state = model.state_dict()
    require(not any(name.startswith(TRAINING_ONLY_PREFIXES) for name in native_state),
            "A training-only parameter or buffer entered native J0")
    native_sha = _legacy_state_hash(native_state)
    require(native_sha == INITIAL_NATIVE, "Fresh J0 native weights differ from Phase 2")
    optimizer = optimizer_for(model)
    signature = optimizer_signature(model, optimizer)
    group_counts = tuple(len(group["params"]) for group in signature)
    signature_sha = digest(signature)
    require(group_counts == NATIVE_ADAMW_GROUP_COUNTS and signature_sha == NATIVE_ADAMW_SIGNATURE,
            "J0 AdamW names, group order or numerical settings differ from the native Phase 2 contract")

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: (1 - e / 200.) * .99 + .01)
    scheduler.last_epoch = -1
    ema = HeadAwareEMA(ModelEMA(model), head_prefix=DECODER_PREFIXES)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["amp_initial_scale"])
    adapter = SimpleNamespace(model=model, optimizer=optimizer, scheduler=scheduler, ema=ema,
                              scaler=scaler, weights=None, precision=precision_wrapper(model))
    identity = {"initial_native_sha256": native_sha, "coco_sha256": COCO_SHA256,
                "initial_projection_sha256": None, "initial_decoder_sha256": None,
                "initial_decoder_p3_sha256": None, "native_adamw_signature_sha256": signature_sha,
                "native_adamw_group_parameter_tensors": {
                    group["param_group"]: n for group, n in zip(signature, group_counts, strict=True)}}
    return adapter, identity


def forward_j0(model, batch, regions=None, *, arm=None, auxiliary=None, class_weights=None, output_size=None):
    """Run one native A training forward with the shared Phase 2 result shape."""
    import torch

    # The shared training loop uses its inactive J1 branch for J0's native inputs and telemetry.
    require(arm in (None, "j0", "j1") and auxiliary is None and class_weights is None,
            "J0 accepts only the native A image and polygon batch")
    require(model.training and torch.is_grad_enabled(), "J0 requires the native TRAIN autograd graph")
    require(not any(hasattr(model, prefix[:-1]) for prefix in TRAINING_ONLY_PREFIXES),
            "Training-only heads are forbidden in J0")
    images = batch["img"]
    require(images.ndim == 4 and images.is_floating_point(), "J0 expects normalized native A images")
    loss, parts = model(batch)
    yolo = loss.sum()
    return {"main": yolo, "yolo": yolo, "supcon": yolo.new_zeros((), dtype=torch.float32),
            "native_parts": parts, "auxiliary": {}, "feature_a": None, "feature_n": None,
            "a_statistics": None, "decoder_active": False, "n_forward": False, "n_bn_unchanged": None}
