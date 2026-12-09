"""YOLO26n-seg native, Polygon SupCon, and single-scale Proto26 PCSS routes."""

from contextlib import ExitStack
from copy import deepcopy
import hashlib
import math
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256
from tools.exp18.data import AUGMENTATION, CLASSES


ARMS = ("j0", "j1", "pcss")
COCO_SHA256 = "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"
CLASS_WEIGHTS_SHA256 = "81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe"
PARENTS = (16, 19, 22)
PYRAMID_SHAPES = ((64, 80, 80), (128, 40, 40), (256, 20, 20))
PROTO_SHAPE = (64, 160, 160)
PROTO_ROUTE_CHILDREN = ("feat_refine", "feat_fuse", "cv1", "upsample", "cv2")
NATIVE_LOSS_NAMES = ("box_loss", "seg_loss", "cls_loss", "l1_loss", "sem_loss")
FP32_POLICY = "local_fp32_conv_bn_silu_then_original_dtype"
SEMANTIC_FP32_POLICY = "first_native_semantic_conv_bn_silu_fp32_then_amp_dtype"


def _validate_topology(model):
    from torch import nn
    from ultralytics.nn.modules.block import Proto26
    from ultralytics.nn.modules.head import Segment26

    head = model.model[-1]
    require(type(head) is Segment26 and type(head.proto) is Proto26 and len(model.model) == 24
            and head.i == 23 and tuple(head.f) == PARENTS and head.end2end
            and head.nc == len(CLASSES) and head.nm == 32 and head.npr == 64 and head.reg_max == 1
            and isinstance(head.dfl, nn.Identity) and tuple(head.stride.tolist()) == (8, 16, 32),
            "Expected the pinned seven-class YOLO26n Segment26 head")
    proto = head.proto
    require(tuple((layer.conv.in_channels, layer.conv.out_channels) for layer in proto.feat_refine)
            == ((128, 64), (256, 64)) and len(proto.semseg) == 3
            and proto.semseg[-1].out_channels == len(CLASSES)
            and all((layer.conv.in_channels, layer.conv.out_channels, layer.conv.kernel_size,
                     layer.conv.stride) == (64, 64, (3, 3), (1, 1))
                    for layer in (proto.feat_fuse, proto.cv1, proto.cv2))
            and isinstance(proto.upsample, nn.ConvTranspose2d) and proto.upsample.stride == (2, 2)
            and proto.cv3.conv.out_channels == 32,
            "Proto26 mask and semantic topology differs")

    pending, ancestors = list(head.f), set()
    while pending:
        index = pending.pop()
        if index == -1 or index in ancestors:
            continue
        layer = model.model[index]
        require(layer.i == index, "YOLO26 layer graph indices differ")
        ancestors.add(index)
        refs = (layer.f,) if isinstance(layer.f, int) else layer.f
        pending.extend(index + ref if ref < 0 else ref for ref in refs)
    require(ancestors == set(range(head.i)), "Proto26 N dependency closure differs")


def _build_model(arm, config):
    import torch
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import SegmentationModel, load_checkpoint
    from ultralytics.utils.torch_utils import init_seeds

    from tools.exp15.regions import add_projection
    from tools.pcss_v04.train_model import attach_pcss

    seed = config["seed"]
    coco = Path(config["coco_path"])
    require(arm in ARMS and seed == config["decoder_seed"] == 42 and config["schedule_epochs"] == 200,
            "Expected the frozen Phase 5 arms, seed and H200 schedule")
    require(coco.is_file() and sha256(coco) == config["coco_sha256"] == COCO_SHA256,
            "Pinned official YOLO26n-seg COCO bytes differ")
    init_seeds(seed, deterministic=True)
    source, _ = load_checkpoint(str(coco))
    require(len(source.names) == 80 and next(source.parameters()).device.type == "cpu",
            "Expected the official 80-class CPU initialization")
    model = SegmentationModel(deepcopy(source.yaml), nc=len(CLASSES), ch=3, verbose=False)
    _validate_topology(model)
    model.names = dict(enumerate(CLASSES))
    model.load(source, verbose=False)
    model.args = get_cfg(overrides={
        "task": "segment", "model": str(coco), "data": "EXP18_FROZEN_TRAIN_ONLY",
        "device": "0", "seed": seed, "epochs": config["schedule_epochs"], "batch": 32, "nbs": 32,
        "imgsz": 640, "workers": 2, "optimizer": "AdamW", "lr0": .01, "lrf": .01,
        "momentum": .937, "weight_decay": .0005, "cos_lr": False, "warmup_epochs": 3.,
        "warmup_bias_lr": .1, "warmup_momentum": .8, "amp": True, "deterministic": True,
        "compile": False, "patience": 0, "val": False, "plots": False, "save": False,
        "resume": False, "cache": False, "fraction": 1., "single_cls": False,
        "overlap_mask": True, "mask_ratio": 4, **AUGMENTATION,
    })
    rng = torch.get_rng_state()
    if arm != "j0":
        add_projection(model)
    model.cuda().train()
    if arm == "pcss":
        attach_pcss(model, decoder_seed=config["decoder_seed"])
    require(torch.equal(torch.get_rng_state(), rng), "A training-only module advanced the native CPU RNG")
    model._phase5_arm = arm
    model._phase5_supcon = config["supcon"]
    # Keep the original criterion object so its native epoch-update schedule lives on the model.
    model.criterion = model.init_criterion()
    return model, hashlib.sha256(rng.numpy().tobytes()).hexdigest()


def install_native_semantic_fp32(model):
    """Keep the original first Proto26 semantic block in FP32 during AMP training."""
    import torch
    from torch import nn
    from ultralytics.nn.modules.conv import Conv

    _validate_topology(model)
    block = model.model[-1].proto.semseg[0]
    require(type(block) is Conv and type(block.conv) is nn.Conv2d and type(block.bn) is nn.BatchNorm2d
            and type(block.act) is nn.SiLU and "forward" not in vars(block)
            and all(p.dtype == torch.float32 for p in block.parameters()),
            "Expected the unmodified FP32 first native semantic Conv, BN and SiLU")
    original = type(block).forward

    def forward(module, value):
        device = value.device.type
        if not module.training or not torch.is_autocast_enabled(device):
            return original(module, value)
        output_dtype = torch.get_autocast_dtype(device)
        with torch.autocast(device, enabled=False):
            return original(module, value.float()).to(output_dtype)

    block.forward = MethodType(forward, block)


def initialize(arm, config):
    """Start one independent YOLO26 arm from the same official COCO state."""
    import torch
    import torchvision
    import ultralytics
    from ultralytics.utils.torch_utils import ModelEMA

    from tools.exp18.checkpoint import _tree, state_hash
    from tools.exp18.native_adapter import _legacy_state_hash
    from tools.exp18.optimizer import HeadAwareEMA
    from tools.pcss_phase2.runtime import DECODER_PREFIXES, precision_wrapper
    from tools.pcss_v04.integration_cuda import optimizer_for, optimizer_signature, weights_from_file

    require((torch.__version__, torchvision.__version__, ultralytics.__version__, torch.version.cuda)
            == ("2.8.0+cu128", "0.23.0+cu128", "8.4.117", "12.8") and torch.cuda.device_count() == 1,
            "Expected the pinned single-CUDA YOLO26 runtime")
    require(torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3080 Ti"
            and not torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32,
            "Phase 5 CUDA device or TF32 policy differs")
    require(config["supcon"] in (4, 8) and config["amp_initial_scale"] == 1.0,
            "Phase 5 SupCon or AMP scaler initialization differs")
    policy = config.get("master_proto_cv2")
    local_fp32 = config.get("proto_fp32", policy is True or policy == FP32_POLICY)
    semantic_precision = config.get("semantic_precision")
    proto_weight = config["arms"][arm]["proto_weight"]
    require(type(local_fp32) is bool and proto_weight in ((12, 24) if arm == "pcss" else (0,)),
            "Expected a fixed Phase 5 Proto26.cv2 precision and PCSS weight")
    require(semantic_precision in (None, SEMANTIC_FP32_POLICY), "Unknown native semantic precision profile")
    torch.set_num_threads(2)
    model, rng = _build_model(arm, config)
    model._phase5_proto_weight = proto_weight
    model._phase5_proto_fp32 = local_fp32
    optimizer = optimizer_for(model)
    signature = optimizer_signature(model, optimizer)
    native_signature = [{**group, "params": [name for name in group["params"] if name.startswith("model.")]}
                        for group in signature]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: (1 - epoch / config["schedule_epochs"]) * .99 + .01)
    scheduler.last_epoch = -1
    ema = HeadAwareEMA(ModelEMA(model), head_prefix=DECODER_PREFIXES)
    model._phase5_semantic_precision = semantic_precision
    if semantic_precision:
        install_native_semantic_fp32(model)
    scaler = torch.amp.GradScaler("cuda", init_scale=config["amp_initial_scale"])
    weights = None
    if arm == "pcss":
        path = Path(config["class_weights_path"])
        require(sha256(path) == config["class_weights_sha256"] == CLASS_WEIGHTS_SHA256,
                "Frozen PCSS class-weight bytes differ")
        weights = weights_from_file(path)
    precision = precision_wrapper(model) if local_fp32 else NativeProtoObserver(model)
    state = _tree(model.state_dict(), native=True)
    native = {name: value for name, value in state.items() if name.startswith("model.")}
    projection = {name: value for name, value in state.items() if name.startswith("region_projection.")}
    decoder = {name.removeprefix("pcss_decoder."): value for name, value in state.items() if name.startswith("pcss_decoder.")}
    require(len(state) == len(native) + len(projection) + len(decoder)
            and len(projection) == (0 if arm == "j0" else 4)
            and len(decoder) == (4 if arm == "pcss" else 0)
            and not optimizer.state and all(p.requires_grad for p in model.parameters()),
            "Fresh native or auxiliary training state differs")
    identity = {"seed": config["seed"], "coco_sha256": config["coco_sha256"],
                "initial_native_sha256": _legacy_state_hash(native), "initial_native_state_sha256": state_hash(native),
                "initial_projection_sha256": _legacy_state_hash(projection) if projection else None,
                "initial_decoder_sha256": state_hash(decoder) if decoder else None, "initial_decoder_p3_sha256": None,
                "initial_model_state_sha256": state_hash(state), "post_native_cpu_rng_sha256": rng,
                "auxiliary_state_tensors": {"projection": len(projection), "decoder": len(decoder)},
                "native_adamw_signature_sha256": digest(native_signature), "adamw_signature_sha256": digest(signature),
                "adamw_group_parameter_tensors": {g["param_group"]: len(g["params"]) for g in signature},
                "proto_fp32": local_fp32, "supcon_weight": 0 if arm == "j0" else model._phase5_supcon,
                "semantic_precision": semantic_precision, "pcss_weight": proto_weight}
    return SimpleNamespace(model=model, optimizer=optimizer, scheduler=scheduler, ema=ema, scaler=scaler,
                           weights=weights, precision=precision), identity


class NativeProtoObserver:
    """Capture the native AMP forward/backward without replacing the Proto26 math."""

    def __init__(self, model):
        self.proto = model.model[-1].proto
        self.evidence = None
        self._stack = None

    def __enter__(self):
        require(self._stack is None, "Proto26 observer is already active")
        with ExitStack() as stack:
            stack.callback(self.proto.cv2.register_forward_hook(self._observe_cv2).remove)
            stack.callback(self.proto.cv3.register_forward_hook(self._observe_cv3).remove)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        stack, self._stack = self._stack, None
        return stack.__exit__(*exc)

    def begin_step(self, step):
        require(self._stack is not None, "Start a step in the Proto26 observer")
        self.evidence = {"step": step, "precision": "native_amp", "cv2_calls": [], "cv3": [], "a_backward": {}}

    @staticmethod
    def _observation(value):
        import torch

        lower, upper = (float(bound) for bound in torch.aminmax(value.detach()))
        require(math.isfinite(lower) and math.isfinite(upper), "A native Proto26 activation or gradient is nonfinite")
        return {"dtype": str(value.dtype), "shape": list(value.shape), "finite": True, "min": lower,
                "max": upper, "requires_grad": value.requires_grad}

    def _observe_cv2(self, _module, inputs, output):
        import torch

        live = torch.is_grad_enabled()
        require(self.evidence is not None and output.requires_grad is live
                and (output.grad_fn is not None) is live and tuple(output.shape[1:]) == PROTO_SHAPE,
                "Native Proto26.cv2 route, gradient state or shape differs")
        self.evidence["cv2_calls"].append({"branch": "A" if live else "N", "grad_enabled": live,
                                           "input": self._observation(inputs[0]), "output": self._observation(output)})
        if live:
            def observe_backward(gradient):
                require("native" not in self.evidence["a_backward"], "Repeated native Proto26.cv2 backward observation")
                self.evidence["a_backward"]["native"] = self._observation(gradient)

            output.register_hook(observe_backward)

    def _observe_cv3(self, _module, _inputs, output):
        require(self.evidence is not None and output.requires_grad, "Native Proto26.cv3 must only execute on A")
        self.evidence["cv3"].append({"output": self._observation(output)})

    def forward_receipt(self, *, expect_normal):
        order = ["A", "N"] if expect_normal else ["A"]
        require([call["branch"] for call in self.evidence["cv2_calls"]] == order and len(self.evidence["cv3"]) == 1,
                "Proto26 N unexpectedly entered the native mask output or calls differ")
        return self.evidence

    def backward_receipt(self, *, scale):
        require(set(self.evidence["a_backward"]) == {"native"}, "Native A did not backpropagate through Proto26.cv2")
        self.evidence["gradient_scale_at_backward"] = scale
        return self.evidence


def _n_batch_norms(model):
    from torch import nn

    head = model.model[-1]
    prefixes = tuple(f"model.{i}." for i in range(head.i))
    prefixes += tuple(f"model.{head.i}.proto.{child}." for child in PROTO_ROUTE_CHILDREN)
    return {name: item for name, item in model.named_modules()
            if isinstance(item, nn.BatchNorm2d) and name.startswith(prefixes)}


def _capture_a_statistics(name, statistics):
    import torch

    def observe(_module, args):
        require(name not in statistics, f"Native A repeated batch norm {name}")
        incoming = args[0]
        with torch.no_grad(), torch.autocast(incoming.device.type, enabled=False):
            variance, mean = torch.var_mean(incoming.detach().float(), dim=(0, 2, 3), correction=0)
        statistics[name] = (mean, variance)

    return observe


def _forward_normal(model, images, modules, statistics):
    import torch
    from torch.nn import functional as F

    from tools.pcss_v04.core import bn_buffers_bitwise_equal, bn_snapshot

    require(images.ndim == 4 and tuple(images.shape[1:]) == (3, 640, 640) and len(images)
            and images.dtype == torch.float32 and images.device.type == "cuda",
            "Expected sparse normalized N image slots")
    require(set(statistics) == set(modules), "A batch norm identities differ from the N route")
    before = bn_snapshot(model)
    visited = []

    def replay(name):
        def forward(module, x):
            visited.append(name)
            mean, variance = statistics[name]
            require(mean.device == variance.device == x.device and mean.dtype == variance.dtype == torch.float32
                    and mean.shape == variance.shape == (x.shape[1],) and not mean.requires_grad and not variance.requires_grad,
                    f"N batch norm slot differs at {name}")
            with torch.autocast(x.device.type, enabled=False):
                out = F.batch_norm(x.float(), mean, variance, module.weight, module.bias,
                                   training=False, momentum=0., eps=module.eps)
            return out.to(x.dtype)

        return forward

    head = model.model[-1]
    retained = set(model.save).union(PARENTS)
    try:
        with torch.no_grad(), ExitStack() as stack:
            for name, module in modules.items():
                stack.enter_context(patch.object(module, "forward", MethodType(replay(name), module)))
            previous, cache = images, []
            for i in range(head.i):
                module = model.model[i]
                if module.f != -1:
                    previous = (cache[module.f] if isinstance(module.f, int)
                                else [previous if index == -1 else cache[index] for index in module.f])
                previous = module(previous)
                cache.append(previous if i in retained else None)
            parents = [cache[index] for index in PARENTS]
            require([tuple(feature.shape[1:]) for feature in parents] == list(PYRAMID_SHAPES),
                    "Sparse N pyramid dimensions differ")
            proto = head.proto
            feature = parents[0]
            for i, refine in enumerate(proto.feat_refine):
                feature = feature + F.interpolate(refine(parents[i + 1]), scale_factor=2 ** (i + 1), mode="nearest")
            out = proto.cv2(proto.upsample(proto.cv1(proto.feat_fuse(feature))))
    finally:
        require(bn_buffers_bitwise_equal(before, bn_snapshot(model)), "N changed native BN buffers")
    require(visited == list(statistics) and tuple(out.shape[1:]) == PROTO_SHAPE
            and not out.requires_grad and out.grad_fn is None,
            "N execution order, Proto26.cv2 shape or gradient state differs")
    return out


def _native_forward(model, batch):
    """Observe the two upstream criteria inside one normal native invocation."""
    import torch

    from ultralytics.utils.loss import E2ELoss

    criterion = model.criterion
    require(type(criterion) is E2ELoss and abs(criterion.o2m + criterion.o2o - 1.) < 1e-12,
            "Native YOLO26 E2E loss object or weights differ")
    captured = {}

    def observe(name, loss):
        def call(*args, **kwargs):
            require(name not in captured, f"Native A repeated the {name} criterion")
            result = loss(*args, **kwargs)
            captured[name] = result
            return result

        return call

    with ExitStack() as stack:
        for name, component in (("o2m", criterion.one2many), ("o2o", criterion.one2one)):
            stack.enter_context(patch.object(component, "loss", observe(name, component.loss)))
        native, reported = model(batch)
    require(set(captured) == {"o2m", "o2o"} and reported is captured["o2o"][1]
            and all(tuple(parts) == NATIVE_LOSS_NAMES for _, parts in captured.values()),
            "Native A did not report both YOLO26 loss branches")
    components = dict(reported)
    for name, (loss, parts) in captured.items():
        components.update({f"{name}_{key}": value for key, value in parts.items()})
        components[f"{name}_loss"] = loss.detach().sum()
        components[f"{name}_weight"] = native.new_tensor(getattr(criterion, name), dtype=torch.float32)
    return native.sum(), components


def forward_train(model, batch, regions, *, arm, auxiliary=None, class_weights=None, output_size=None):
    """Return native loss and the fixed SupCon/PCSS components for one original A batch."""
    import torch

    from tools.exp15.regions import project_regions, supervised_contrast
    from tools.pcss_v04.core import weighted_instance_loss
    from tools.pcss_v04.train_model import _active_rows, _apply_decoder

    actual = model._phase5_arm
    require((actual, arm) in {("j0", "j0"), ("j0", "j1"), ("j1", "j1"), ("pcss", "pcss"), ("pcss", "pilot_an")}
            and model.training and torch.is_grad_enabled(), "Expected the configured YOLO26 TRAIN arm")
    images, sem_masks = batch["img"], batch["sem_masks"]
    require(images.is_floating_point() and tuple(images.shape[1:]) == (3, 640, 640)
            and sem_masks.shape == (len(images), 160, 160) and sem_masks.device == images.device,
            "YOLO26 native A images or sealed semantic masks differ")
    require((regions is None) == (actual == "j0") and (auxiliary is None) == (actual != "pcss"),
            "Unexpected source of auxiliary inputs")
    target, keep = _active_rows(auxiliary, images.device)
    active = keep is not None and bool(keep.any())
    captured_p3, captured_proto, statistics = [], [], {}
    modules = _n_batch_norms(model) if active else {}
    proto = model.model[-1].proto
    with ExitStack() as stack:
        if regions is not None:
            stack.callback(model.model[PARENTS[0]].register_forward_hook(lambda _m, _x, out: captured_p3.append(out)).remove)
        if active:
            require(modules and all(module.training and module.track_running_stats for module in modules.values()),
                    "Current A requires training batch norm with tracked buffers")
            for name, module in modules.items():
                stack.callback(module.register_forward_pre_hook(_capture_a_statistics(name, statistics)).remove)
            stack.callback(proto.cv2.register_forward_hook(lambda _m, _x, out: captured_proto.append(out)).remove)
        yolo, native_parts = _native_forward(model, batch)

    zero = yolo.new_zeros((), dtype=torch.float32)
    supcon = zero
    if regions is not None:
        require(len(captured_p3) == 1 and captured_p3[0].grad_fn is not None, "A lost its fused P3 graph")
        embedding = project_regions(captured_p3[0], batch["masks"], regions, model.region_projection)
        supcon = supervised_contrast(embedding, regions.classes, regions)
    main = yolo if actual == "j0" else yolo + model._phase5_supcon * supcon
    feature_a = feature_n = None
    losses = {}
    if actual == "pcss":
        losses["pcss"] = dict(loss=zero, ce=zero, dice=zero, valid_instances=0)
    if active:
        require(len(captured_proto) == 1 and captured_proto[0].grad_fn is not None
                and tuple(captured_proto[0].shape[1:]) == PROTO_SHAPE and tuple(output_size) == (16, 16),
                "A lost its differentiable Proto26.cv2 activation or frozen ROI size")
        feature_a = captured_proto[0]
        feature_n = _forward_normal(model, auxiliary["normal_images"], modules, statistics)
        weights = torch.as_tensor(class_weights, dtype=torch.float32, device=images.device)
        labels = auxiliary["foreground_class"][keep]
        require(weights.shape == (7,) and float(weights[0]) == 0 and labels.dtype == torch.long
                and bool(((labels > 0) & (labels < 7)).all()), "Frozen PCSS class weights or foreground labels differ")
        logits = _apply_decoder(model.pcss_decoder, feature_a, auxiliary["boxes_a"][keep], output_size,
                                feature_n=feature_n, boxes_n=auxiliary["boxes_n"][keep])
        losses["pcss"] = weighted_instance_loss(logits, target[keep], labels, weights[labels])
    return {"main": main, "yolo": yolo, "supcon": supcon, "native_parts": native_parts, "auxiliary": losses,
            "feature_a": feature_a, "feature_n": feature_n, "a_statistics": statistics if active else None,
            "decoder_active": active, "n_forward": active, "n_bn_unchanged": True if active else None}
