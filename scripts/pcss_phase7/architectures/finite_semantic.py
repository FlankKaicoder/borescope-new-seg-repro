"""One TRAIN step of B04 J0. Retry only a nonfinite pre-BN semantic convolution."""
from contextlib import ExitStack, contextmanager
import math
from unittest.mock import patch

import torch
from torch import nn

from tools.exp18.common import require


FIRST = 3072
PATH = "model.23.proto.semseg.1"


def _record(step):
    return dict(step=step, applied=False, bad=0, fp32_min=None, fp32_max=None)


@contextmanager
def _guard(block, step, device, shape):
    """Shared implementation for the CUDA worker and synthetic CPU autocast tests."""
    conv, bn, act = block.conv, block.bn, block.act
    require(type(conv) is nn.Conv2d and conv.bias is None and type(bn) is nn.BatchNorm2d
            and bn.affine and bn.track_running_stats and type(act) is nn.SiLU
            and "forward" not in vars(block) and "forward" not in vars(conv)
            and all(m.training for m in (block, conv, bn, act))
            and all(p.dtype == torch.float32 and p.device == device and p.requires_grad
                    for p in (conv.weight, bn.weight, bn.bias)), "Unexpected semantic block or mode")
    info = _record(step)
    clock = int(bn.num_batches_tracked)
    expected, observed, casts = set(), set(), {}
    calls = 0

    with ExitStack() as stack:
        def watch(name, tensor, *, save=None, compare=None):
            require(tensor.requires_grad and name not in expected, "Broken semantic gradient path")
            expected.add(name)
            dtype, size = tensor.dtype, tensor.shape

            @torch.no_grad()
            def check(grad):
                require(name not in observed and grad.dtype == dtype and grad.device == device
                        and grad.shape == size and bool(torch.isfinite(grad).all()),
                        f"Invalid semantic gradient at {name}")
                observed.add(name)
                if save is not None:
                    casts[name] = grad.to(save)
                if compare is not None:
                    require(compare in casts and torch.equal(casts.pop(compare), grad),
                            f"Semantic cast gradient changed at {name}")

            stack.callback(tensor.register_hook(check).remove)

        def forward(x):
            nonlocal calls
            calls += 1
            require(calls == 1 and block.training and conv.training and bn.training
                    and torch.is_grad_enabled() and torch.is_autocast_enabled(device.type)
                    and torch.get_autocast_dtype(device.type) == torch.float16
                    and x.device == device and x.dtype == torch.float16 and x.shape == shape
                    and x.requires_grad and bool(torch.isfinite(x.detach()).all()), "Invalid semantic input")
            raw = conv(x)
            require(raw.shape == shape and raw.dtype == torch.float16 and raw.requires_grad,
                    "Expected native FP16 convolution")
            bad = int((~torch.isfinite(raw.detach())).sum())
            if bad:
                # Discard the failed convolution graph. Its output never reaches BN.
                del raw
                with torch.autocast(device.type, enabled=False):
                    lifted = x.float()
                    raw = conv(lifted)
                    lo, hi = map(float, torch.aminmax(raw.detach()))
                    require(raw.dtype == torch.float32 and raw.shape == shape
                            and math.isfinite(lo) and math.isfinite(hi), "Nonfinite FP32 semantic retry")
                    info.update(applied=True, bad=bad, fp32_min=lo, fp32_max=hi,
                                outside_fp16_range=int((raw.detach().abs() > 65504).sum()))
                    activated = act(bn(raw))
                    require(activated.dtype == torch.float32, "Expected FP32 normalization and activation")
                    y = activated.to(x.dtype)
                watch("lifted", lifted, save=x.dtype)
                watch("activated", activated, compare="output")
            else:
                # Identical to Conv.forward, including AMP and the original saved tensors.
                y = act(bn(raw))
            require(y.dtype == x.dtype and y.shape == shape and bool(torch.isfinite(y.detach()).all())
                    and int(bn.num_batches_tracked) == clock + 1, "Invalid semantic output or BN clock")
            watch("input", x, compare="lifted" if bad else None)
            watch("conv", raw)
            watch("output", y, save=torch.float32 if bad else None)
            for key, param in (("weight", conv.weight), ("gamma", bn.weight), ("beta", bn.bias)):
                watch(key, param)
            return y

        stack.enter_context(patch.object(block, "forward", forward))
        yield info
        require(calls == 1 and int(bn.num_batches_tracked) == clock + 1
                and expected == observed and not casts, "Incomplete semantic update")
        if info["applied"]:
            info.update(bn_updates=1, gradients=sorted(observed), cast_gradients_equal=True)


@contextmanager
def protect(model, step):
    """Wrap one complete rt.update. Leave all earlier replay steps untouched."""
    require(type(step) is int and 1 <= step <= 4200, "Invalid B04 update")
    if step < FIRST:
        yield _record(step)
        return
    from .graph import topology, prior, variants
    topology(model, "B04")
    proto = model.model[23].proto
    require(model.training and model._phase5_arm == "j0" and model._phase5_proto_weight == 0
            and model._phase5_proto_fp32 is True and model._phase5_semantic_precision == prior.SEMANTIC_FP32_POLICY
            and getattr(proto.semseg[0].forward, "__func__", None) is variants.local_fp32
            and type(proto.semseg[1]) is type(proto.semseg[0]), "Expected guarded Small J0 TRAIN")
    block = proto.semseg[1]
    device = block.conv.weight.device
    require(device.type == "cuda" and model.get_submodule(PATH) is block
            and block.conv.weight.shape == (128, 128, 3, 3), "Wrong Small semantic convolution")
    with _guard(block, step, device, (28 if step % 21 == 0 else 32, 128, 80, 80)) as info:
        yield info
