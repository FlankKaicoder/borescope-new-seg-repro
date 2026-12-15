"""CPU fixtures for B04's one-step semantic overflow guard. No model weights or datasets."""
from copy import deepcopy
import json
from unittest import TestCase, main

import torch
from torch import nn

from .finite_semantic import _guard, protect


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 2, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(2, eps=.001, momentum=.03)
        self.act = nn.SiLU(inplace=True)
        with torch.no_grad():
            self.conv.weight.fill_(1.)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def inputs(overflow):
    x = torch.arange(64).reshape(2, 2, 4, 4).half().div(64)
    return x.mul(10000 if overflow else 1).requires_grad_()


def scoped(block, x):
    return _guard(block, 3072, torch.device("cpu"), x.shape)


class Semantic(TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, state)
        self.block = Block()

    def tearDown(self):
        b = self.block
        self.assertNotIn("forward", vars(b))
        self.assertFalse(any(p._backward_hooks for p in b.parameters()))
        self.assertFalse(torch.cuda.is_initialized() or torch.is_autocast_enabled("cpu"))

    def compare(self, overflow):
        b = self.block
        original = deepcopy(b)
        x = inputs(overflow)
        ref = x.detach().clone().requires_grad_()
        state = torch.get_rng_state()
        with torch.autocast("cpu", dtype=torch.float16):
            raw = original.conv(ref)
            bad = int((~torch.isfinite(raw)).sum())
            if overflow:
                with torch.autocast("cpu", enabled=False):
                    y0 = original(ref.float()).half()
            else:
                y0 = original(ref)
        dy = torch.linspace(-1, 1, x.numel()).reshape_as(x).half()
        y0.backward(dy)
        calls = []
        hook = b.conv.register_forward_hook(lambda m, a, t: calls.append(t.dtype))
        try:
            with scoped(b, x) as info:
                with torch.autocast("cpu", dtype=torch.float16), torch.autograd.graph.save_on_cpu():
                    y = b(x)
                y.backward(dy)
        finally:
            hook.remove()
        self.assertTrue(torch.equal(y, y0) and torch.equal(x.grad, ref.grad))
        self.assertGreater(float(x.grad.abs().max()), 0)
        self.assertFalse(x._backward_hooks or y._backward_hooks)
        for p, q in zip(b.parameters(), original.parameters(), strict=True):
            self.assertTrue(torch.equal(p.grad, q.grad))
        self.assertTrue(all(torch.equal(t, original.state_dict()[k]) for k,t in b.state_dict().items()))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(int(b.bn.num_batches_tracked), 1)
        self.assertEqual(calls, [torch.float16, torch.float32] if overflow else [torch.float16])
        self.assertEqual(info["applied"], overflow)
        self.assertEqual(info["bad"], bad)
        if overflow:
            self.assertGreater(info["fp32_max"], 65504)
            self.assertEqual(info["outside_fp16_range"], bad)
            self.assertTrue(info["cast_gradients_equal"])
        json.dumps(info, allow_nan=False)

    def test_native(self):
        self.compare(False)

    def test_retry(self):
        self.compare(True)

    def test_no_intervention_before_failure(self):
        with protect(self.block, 3071) as info:
            self.assertNotIn("forward", vars(self.block))
        self.assertFalse(info["applied"])

    def test_nonfinite_input(self):
        x = inputs(False)
        x.detach().flatten()[0] = float("nan")
        with self.assertRaisesRegex(ValueError, "input"), scoped(self.block, x), torch.autocast("cpu", dtype=torch.float16):
            self.block(x)
        self.assertEqual(int(self.block.bn.num_batches_tracked), 0)

    def test_failed_retry(self):
        self.block.conv.weight.data.fill_(float("inf"))
        x = inputs(False)
        with self.assertRaisesRegex(ValueError, "retry"), scoped(self.block, x), torch.autocast("cpu", dtype=torch.float16):
            self.block(x)
        self.assertEqual(int(self.block.bn.num_batches_tracked), 0)

    def test_failed_recast(self):
        self.block.bn.bias.data.fill_(100000.)
        x = inputs(True)
        with self.assertRaisesRegex(ValueError, "output"), scoped(self.block, x), torch.autocast("cpu", dtype=torch.float16):
            self.block(x)
        self.assertEqual(int(self.block.bn.num_batches_tracked), 1)

    def test_missing_backward(self):
        x = inputs(False)
        with self.assertRaisesRegex(ValueError, "Incomplete"), scoped(self.block, x), torch.autocast("cpu", dtype=torch.float16):
            self.block(x)

    def test_nonfinite_gradient(self):
        x = inputs(True)
        with self.assertRaisesRegex(ValueError, "gradient"), scoped(self.block, x):
            with torch.autocast("cpu", dtype=torch.float16):
                y = self.block(x)
            y.backward(torch.full_like(y, float("inf")))

    def test_bad_cast_gradient(self):
        x = inputs(True)
        hook = x.register_hook(lambda grad: grad + 1)
        try:
            with self.assertRaisesRegex(ValueError, "cast gradient"), scoped(self.block, x):
                with torch.autocast("cpu", dtype=torch.float16):
                    y = self.block(x)
                y.sum().backward()
        finally:
            hook.remove()

    def test_reject_eval_and_wrong_precision(self):
        x = inputs(False)
        with self.assertRaisesRegex(ValueError, "input"), scoped(self.block, x):
            self.block(x)
        with self.assertRaisesRegex(ValueError, "mode"), scoped(self.block.eval(), x):
            self.fail()


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
