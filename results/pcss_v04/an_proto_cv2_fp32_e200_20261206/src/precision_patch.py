"""Opt-in Proto.cv2 precision wrapper for the isolated E171 repair run.

The native Conv, BN and SiLU instances remain in place. In particular, the
existing A statistics hook and the N replay's temporary BN.forward replacement
are still invoked by the usual module calls.
"""

import math
from contextlib import ExitStack
from unittest.mock import patch

import torch
from torch import nn


_FP16_MAX = torch.finfo(torch.float16).max


class ProtoCV2Precision:
    def __init__(self, model):
        head = model.model[23]
        if head.i != 23 or model.model[-1] is not head:
            raise RuntimeError("Expected the historical Segment head at model.23")
        self.cv2 = head.proto.cv2
        self.cv3 = head.proto.cv3
        if not (
            isinstance(self.cv2.conv, nn.Conv2d)
            and isinstance(self.cv2.bn, nn.BatchNorm2d)
            and isinstance(self.cv2.act, nn.SiLU)
            and self.cv2.conv.in_channels == self.cv2.conv.out_channels == 64
            and self.cv2.conv.kernel_size == (3, 3)
            and all(parameter.dtype == torch.float32 for parameter in self.cv2.parameters())
        ):
            raise RuntimeError("Expected the historical FP32 MASTER Conv, BN and SiLU modules")
        self.evidence = None
        self._stack = None

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("Proto.cv2 precision wrapper is already active")
        stack = ExitStack()
        with stack:
            stack.enter_context(patch.object(self.cv2, "forward", self._forward_cv2))
            stack.callback(self.cv3.register_forward_hook(self._observe_cv3).remove)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        stack, self._stack = self._stack, None
        return stack.__exit__(*exc)

    def begin_step(self, step):
        if self._stack is None:
            raise RuntimeError("Start a step inside the precision wrapper")
        self.evidence = {"step": step, "cv2_calls": [], "cv3": [], "a_backward": {}}

    @staticmethod
    @torch.no_grad()
    def _observe(tensor, row, key, *, dtype=None, count_fp16_range=False):
        value = tensor.detach()
        low, high = (float(x) for x in torch.aminmax(value))
        finite = math.isfinite(low) and math.isfinite(high)
        evidence = {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "finite": finite,
            "min": low if math.isfinite(low) else str(low),
            "max": high if math.isfinite(high) else str(high),
            "requires_grad": tensor.requires_grad,
        }
        row[key] = evidence
        if not finite:
            raise FloatingPointError(f"Nonfinite Proto evidence at {key}")
        if dtype is not None and tensor.dtype != dtype:
            raise RuntimeError(f"Unexpected Proto dtype at {key}: {tensor.dtype}")
        if count_fp16_range:
            outside = 0
            if low < -_FP16_MAX:
                outside += int(torch.count_nonzero(value < -_FP16_MAX))
            if high > _FP16_MAX:
                outside += int(torch.count_nonzero(value > _FP16_MAX))
            evidence["outside_fp16_range"] = outside
        return evidence

    def _watch_gradient(self, tensor, key):
        evidence = self.evidence["a_backward"]
        dtype = tensor.dtype

        def observe_gradient(gradient):
            if key in evidence:
                raise RuntimeError(f"Repeated Proto.cv2 A gradient at {key}")
            self._observe(gradient, evidence, key, dtype=dtype)

        tensor.register_hook(observe_gradient)

    def _forward_cv2(self, incoming):
        if self.evidence is None:
            raise RuntimeError("Proto.cv2 was called outside an observed step")
        branch = "A" if torch.is_grad_enabled() else "N"
        row = {"branch": branch, "grad_enabled": torch.is_grad_enabled()}
        self.evidence["cv2_calls"].append(row)
        if not torch.is_autocast_enabled(incoming.device.type):
            raise RuntimeError("Historical outer autocast is required at Proto.cv2")
        self._observe(incoming, row, "input", dtype=torch.float16)
        with torch.autocast(incoming.device.type, enabled=False):
            convolved = self.cv2.conv(incoming.float())
            self._observe(convolved, row, "conv_fp32", dtype=torch.float32, count_fp16_range=True)
            normalized = self.cv2.bn(convolved)
            self._observe(normalized, row, "bn_fp32", dtype=torch.float32)
            activated = self.cv2.act(normalized)
            self._observe(activated, row, "silu_fp32", dtype=torch.float32)
            result = activated.to(incoming.dtype)
        self._observe(result, row, "recast", dtype=incoming.dtype)
        if branch == "A":
            if not all(tensor.requires_grad and tensor.grad_fn is not None
                       for tensor in (convolved, normalized, activated, result)):
                raise RuntimeError("Proto.cv2 A has lost its gradient graph")
            self._watch_gradient(convolved, "conv_fp32")
            self._watch_gradient(result, "recast")
        elif any(tensor.requires_grad or tensor.grad_fn is not None
                 for tensor in (convolved, normalized, activated, result)):
            raise RuntimeError("Proto.cv2 N unexpectedly has a gradient graph")
        return result

    def _observe_cv3(self, _module, _inputs, output):
        row = {}
        self.evidence["cv3"].append(row)
        self._observe(output, row, "output", dtype=torch.float16)

    def forward_receipt(self, *, expect_normal):
        expected = ["A", "N"] if expect_normal else ["A"]
        if [row["branch"] for row in self.evidence["cv2_calls"]] != expected:
            raise RuntimeError("Proto.cv2 did not receive the expected A/N calls")
        if len(self.evidence["cv3"]) != 1:
            raise RuntimeError("Expected one native A call to Proto.cv3")
        return self.evidence

    def backward_receipt(self, *, scale):
        if self.evidence["a_backward"].keys() != {"conv_fp32", "recast"}:
            raise RuntimeError("Proto.cv2 A did not receive full backward coverage")
        self.evidence["gradient_scale_at_backward"] = scale
        return self.evidence
