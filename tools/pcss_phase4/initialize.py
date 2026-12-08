"""Seed142 Fresh COCO construction and CPU preseal for the four Phase 4 arms."""

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.data import AUGMENTATION, CLASSES
from tools.exp18.native_adapter import COCO_SHA256, INITIAL_NATIVE, INITIAL_PROJECTION, _legacy_state_hash
from tools.pcss_phase3.native import NATIVE_ADAMW_SIGNATURE, TRAINING_ONLY_PREFIXES


SEED = 142
ARMS = ("j0", "c0", "c1", "c2")
SCHEMA = "PCSS_PHASE4_FRESH_COCO_PRESEAL_V1"
ENVIRONMENT = ("2.8.0+cu128", "0.23.0+cu128", "8.4.117", "12.8")
CLASS_WEIGHTS_SHA = "81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe"
SEED42_DECODER_SHA = "c3960257500ac87103702fd9b2a9bc042e691779008832f4d6d81643eb6d24fb"
GROUPS = ("weight", "bn", "bias")
J1_ADAMW = (
    "74d893e2e2d63909da2f35085422f3a4b33dd4a35468594568f67c35f2a403c7", (103, 90, 102),
)
PCSS_ADAMW = (
    "77e5a1d7fe1e5ce0b436c9aba5112f9023d15977ec1d41d903879e3dbd9572c2", (105, 90, 104),
)
OPTIMIZER_CONTRACT = {"j0": (NATIVE_ADAMW_SIGNATURE, (101, 90, 100)), "c0": J1_ADAMW,
                      "c1": PCSS_ADAMW, "c2": PCSS_ADAMW}


def _config_identity(config):
    require(type(config["seed"]) is int and config["seed"] == config["decoder_seed"] == SEED,
            "Phase 4 requires model and Decoder seed 142")
    require(config["amp_initial_scale"] == 1.0 and config["epochs_per_arm"] == 200,
            "The frozen Phase 4 scaler initialization or horizon differs")
    require(config["coco_sha256"] == COCO_SHA256 and config["class_weights_sha256"] == CLASS_WEIGHTS_SHA,
            "The Phase 4 COCO or class-weight identity differs")
    return {key: config[key] for key in ("seed", "decoder_seed", "amp_initial_scale", "epochs_per_arm",
                                         "coco_sha256", "class_weights_sha256")}


def _environment(device):
    import torch
    import torchvision
    import ultralytics

    actual = (torch.__version__, torchvision.__version__, ultralytics.__version__, torch.version.cuda)
    require(actual == ENVIRONMENT, "The pinned native Torch/TorchVision/Ultralytics versions differ")
    torch.set_num_threads(2)
    if device == "cpu":
        require(not torch.cuda.is_initialized(), "The CPU initialization preseal cannot use CUDA")
    else:
        require(device == "cuda" and torch.cuda.device_count() == 1
                and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3080 Ti"
                and not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,
                "The pinned Phase 4 GPU or TF32 policy differs")


def _build(arm, config, seed, device):
    """Keep the Phase 2 native constructor order and both original CPU head RNG policies."""
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
    from ultralytics.utils.torch_utils import init_seeds

    from tools.exp15.regions import add_projection
    from tools.pcss_v04.train_model import attach_pcss

    require(arm in ARMS and seed in (42, SEED), "Unsupported initialization arm or seed")
    coco = Path(config["coco_path"])
    require(sha256(coco) == COCO_SHA256, "Pinned COCO checkpoint bytes differ")
    init_seeds(seed, deterministic=True)
    require(torch.initial_seed() == seed, "Native CPU generation started from a different seed")
    source, _ = load_checkpoint(str(coco))
    require(len(source.names) == 80 and next(source.parameters()).device.type == "cpu",
            "Expected the frozen 80-class COCO initialization on CPU")
    model = SegmentationModel(deepcopy(source.yaml), nc=len(CLASSES), ch=3, verbose=False)
    require(next(model.parameters()).device.type == "cpu", "Fresh native constructor must draw on CPU")
    model.names = dict(enumerate(CLASSES))
    model.load(source, verbose=False)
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
    native_rng = torch.get_rng_state()
    if arm != "j0":
        # The historical projection forks the current post-native CPU RNG.
        add_projection(model)
    for name, parameter in model.named_parameters():
        if parameter.is_floating_point():
            parameter.requires_grad_(".dfl" not in name)
    model.to(device).train()
    if arm in ("c1", "c2"):
        attach_pcss(model, decoder_seed=seed)
    require(torch.equal(torch.get_rng_state(), native_rng),
            "A training-only head advanced the global native CPU RNG")
    return model, hashlib.sha256(native_rng.numpy().tobytes()).hexdigest()


def _build_and_fingerprint(arm, config, seed, device):
    from tools.exp18.checkpoint import _tree, state_hash
    from tools.pcss_v04.integration_cuda import optimizer_for, optimizer_signature

    model, rng = _build(arm, config, seed, device)
    state = _tree(model.state_dict(), native=True)
    native = {name: value for name, value in state.items() if name.startswith("model.")}
    projection = {name: value for name, value in state.items() if name.startswith("region_projection.")}
    decoder = {name.removeprefix("pcss_decoder."): value for name, value in state.items()
               if name.startswith("pcss_decoder.")}
    require(len(state) == len(native) + len(projection) + len(decoder) and len(native) == 561
            and len(projection) == (0 if arm == "j0" else 4)
            and len(decoder) == (4 if arm in ("c1", "c2") else 0),
            f"Unexpected auxiliary state or native architecture for {arm}")
    require(tuple(name for name, p in model.named_parameters() if not p.requires_grad)
            == ("model.23.dfl.conv.weight",), "The frozen native DFL parameter identity differs")
    require(arm != "j0" or all(not hasattr(model, prefix[:-1]) for prefix in TRAINING_ONLY_PREFIXES),
            "An auxiliary module entered native J0")

    optimizer = optimizer_for(model)
    signature = optimizer_signature(model, optimizer)
    counts = tuple(len(group["params"]) for group in signature)
    signature_sha = digest(signature)
    native_signature = [{**group, "params": [name for name in group["params"] if name.startswith("model.")]}
                        for group in signature]
    require((signature_sha, counts) == OPTIMIZER_CONTRACT[arm] and digest(native_signature) == NATIVE_ADAMW_SIGNATURE
            and not optimizer.state, "Fresh AdamW groups, settings, parameters or state differ")
    identity = {
        "seed": seed, "coco_sha256": COCO_SHA256,
        "initial_native_sha256": _legacy_state_hash(native),
        "initial_projection_sha256": _legacy_state_hash(projection) if projection else None,
        "initial_decoder_sha256": state_hash(decoder) if decoder else None,
        "initial_decoder_p3_sha256": None,
        "initial_native_state_sha256": state_hash(native),
        "initial_model_state_sha256": state_hash(state),
        "post_native_cpu_rng_sha256": rng,
        "auxiliary_state_tensors": {"projection": len(projection), "decoder": len(decoder)},
        "native_adamw_signature_sha256": NATIVE_ADAMW_SIGNATURE,
        "adamw_signature_sha256": signature_sha,
        "adamw_group_parameter_tensors": dict(zip(GROUPS, counts, strict=True)),
    }
    return model, optimizer, identity


def inspect_initialization(arm, config, *, device="cpu"):
    """Fingerprint Seed142 initialization on CPU without a model update or data read."""
    _config_identity(config)
    require(device == "cpu", "Use the shared worker for CUDA initialization")
    _environment(device)
    return _build_and_fingerprint(arm, config, SEED, device)[2]


def _verify_matrix(arms, seed):
    require(set(arms) == set(ARMS), "Initialization preseal must include all four arms")
    for arm in ARMS:
        rec = arms[arm]
        signature, counts = OPTIMIZER_CONTRACT[arm]
        require(rec["seed"] == seed and rec["coco_sha256"] == COCO_SHA256
                and rec["native_adamw_signature_sha256"] == NATIVE_ADAMW_SIGNATURE
                and rec["adamw_signature_sha256"] == signature
                and rec["adamw_group_parameter_tensors"] == dict(zip(GROUPS, counts, strict=True)),
                f"{arm} initialization identity or AdamW preseal differs")
        auxiliary = {"projection": 0 if arm == "j0" else 4, "decoder": 4 if arm in ("c1", "c2") else 0}
        require(rec["auxiliary_state_tensors"] == auxiliary
                and (rec["initial_projection_sha256"] is None) == (auxiliary["projection"] == 0)
                and (rec["initial_decoder_sha256"] is None) == (auxiliary["decoder"] == 0)
                and rec["initial_decoder_p3_sha256"] is None, f"{arm} auxiliary preseal differs")
    for key in ("initial_native_sha256", "initial_native_state_sha256", "post_native_cpu_rng_sha256"):
        require(len({rec[key] for rec in arms.values()}) == 1, f"Same-seed arms differ on {key}")
    require(arms["j0"]["initial_model_state_sha256"] == arms["j0"]["initial_native_state_sha256"]
            and len({arms[arm]["initial_projection_sha256"] for arm in ("c0", "c1", "c2")}) == 1
            and arms["c1"]["initial_decoder_sha256"] == arms["c2"]["initial_decoder_sha256"]
            and arms["c1"]["initial_model_state_sha256"] == arms["c2"]["initial_model_state_sha256"],
            "Same-seed projection or PCSS Decoder initialization differs")


def _verify_seed42_control(control):
    require(control["seed"] == 42 and control["coco_sha256"] == COCO_SHA256
            and control["initial_native_sha256"] == INITIAL_NATIVE
            and control["initial_projection_sha256"] == INITIAL_PROJECTION
            and control["initial_decoder_sha256"] == SEED42_DECODER_SHA,
            "The CPU constructor failed to reproduce the accepted Seed42 controls")


def verify_preseal(document, config):
    """Verify the frozen CPU evidence before any arm is constructed on CUDA."""
    payload = {key: value for key, value in document.items() if key != "preseal_sha256"}
    require(document["preseal_sha256"] == digest(payload) and document["schema"] == SCHEMA
            and document["status"] == "PASS" and document["config"] == _config_identity(config)
            and document["initialize_source_sha256"] == sha256(Path(__file__))
            and tuple(document["environment"]) == ENVIRONMENT,
            "Initialization preseal source, configuration or signature differs")
    _verify_seed42_control(document["seed42_control"])
    _verify_matrix(document["arms"], SEED)
    seed142 = document["arms"]["c2"]
    require(all(seed142[key] != document["seed42_control"][key] for key in (
        "initial_native_sha256", "initial_native_state_sha256", "initial_projection_sha256",
        "initial_decoder_sha256", "post_native_cpu_rng_sha256",
    )), "Phase 4 initialization retains an old-seed state")
    return document["arms"]


def prepare_preseal(config):
    """Reproduce the historical Seed42 control, then independently build Seed142 arms."""
    identity = _config_identity(config)
    _environment("cpu")
    require(sha256(Path(config["class_weights_path"])) == CLASS_WEIGHTS_SHA,
            "Frozen PCSS class-weight bytes differ")
    control = _build_and_fingerprint("c2", config, 42, "cpu")[2]
    _verify_seed42_control(control)
    arms = {name: _build_and_fingerprint(name, config, SEED, "cpu")[2] for name in ARMS}
    require(_build_and_fingerprint("c2", config, SEED, "cpu")[2] == arms["c2"],
            "Repeated Seed142 CPU initialization differs")
    payload = {"schema": SCHEMA, "status": "PASS", "config": identity, "arms": arms, "seed42_control": control,
               "environment": list(ENVIRONMENT), "initialize_source_sha256": sha256(Path(__file__)),
               "repeated_seed142_c2_matches": True, "train_updates": 0, "val_accesses": 0, "test_accesses": 0}
    document = {**payload, "preseal_sha256": digest(payload)}
    verify_preseal(document, config)
    return document


def initialize(arm, config, *, preseal):
    """Build the scoped CUDA adapter, bound to the CPU preseal for this arm."""
    import torch
    from ultralytics.utils.torch_utils import ModelEMA

    from tools.exp18.optimizer import HeadAwareEMA
    from tools.pcss_phase2.runtime import DECODER_PREFIXES, precision_wrapper
    from tools.pcss_v04.integration_cuda import weights_from_file

    require(arm in ARMS, "Unsupported Phase 4 arm")
    expected = verify_preseal(preseal, config)[arm]
    _environment("cuda")
    model, optimizer, actual = _build_and_fingerprint(arm, config, SEED, "cuda")
    require(actual == expected, f"{arm} CUDA Fresh COCO initialization differs from the CPU preseal")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: (1 - e / 200.) * .99 + .01)
    scheduler.last_epoch = -1
    ema = HeadAwareEMA(ModelEMA(model), head_prefix=DECODER_PREFIXES)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["amp_initial_scale"])
    weights = weights_from_file(Path(config["class_weights_path"])) if arm in ("c1", "c2") else None
    adapter = SimpleNamespace(model=model, optimizer=optimizer, scheduler=scheduler, ema=ema, scaler=scaler,
                              weights=weights, precision=precision_wrapper(model))
    return adapter, {**actual, "initialization_preseal_sha256": preseal["preseal_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.profile.read_bytes())
    with redirect_stdout(sys.stderr):
        document = prepare_preseal(config)
    if args.output is not None:
        write_json_exclusive(args.output, document)
    else:
        print(json.dumps(document, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
