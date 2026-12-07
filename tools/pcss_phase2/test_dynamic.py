"""Focused CPU checks for the C4 dynamic weighting contract."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from tools.pcss_phase2.dynamic import (
    EPSILON,
    dynamic_joint_loss,
    dynamic_vjp_context,
    lambda_for_norms,
    verify_unscaled_joint_proto,
)
from tools.pcss_v04.core import bn_buffers_bitwise_equal, bn_snapshot


def model_and_forward():
    model = nn.Module()
    head = nn.Module()
    head.proto = nn.Module()
    head.proto.cv2 = nn.Sequential(nn.Conv2d(1, 1, kernel_size=1, bias=False), nn.BatchNorm2d(1), nn.SiLU())
    model.model = nn.ModuleList([head])
    model.region_parameter = nn.Parameter(torch.tensor(0.75))
    captured = {}
    precision = SimpleNamespace(evidence={"a_backward": captured})
    with torch.no_grad():
        head.proto.cv2[0].weight.fill_(0.5)
    x = torch.linspace(-1., 1., 8).reshape(2, 1, 2, 2)
    convolved = head.proto.cv2[0](x)
    recast = head.proto.cv2[2](head.proto.cv2[1](convolved))

    def watch(key):
        def record(grad):
            if key in captured:
                raise RuntimeError("Repeated precision observation")
            captured[key] = grad.detach()
        return record

    convolved.register_hook(watch("conv_fp32"))
    recast.register_hook(watch("recast"))
    yolo = recast.square().mean()
    pcss = (recast + 0.3).square().mean()
    main = yolo + 8 * model.region_parameter.square()
    forward = {"yolo": yolo, "main": main, "decoder_active": True,
               "auxiliary": {"pcss": {"loss": pcss}}}
    return model, forward, precision


class DynamicWeightTests(unittest.TestCase):
    def test_norm_formula_and_null_ratio(self):
        cap = lambda_for_norms(50., 1.)
        self.assertEqual(cap["lambda_eff"], 24.)
        self.assertFalse(cap["triggered"])
        hit = lambda_for_norms(1., 2.)
        self.assertEqual(hit["lambda_eff"], 1. / (2. + EPSILON))
        self.assertLessEqual(hit["weighted_pcss_over_yolo"], 1.)
        self.assertIsNone(lambda_for_norms(0., 0.)["raw_pcss_over_yolo"])
        self.assertEqual(lambda_for_norms(0., 1.)["lambda_eff"], 0.)
        self.assertEqual(lambda_for_norms(1e-14, 0.)["lambda_eff"], 1e-14 / EPSILON)
        with self.assertRaisesRegex(ValueError, "finite nonnegative"):
            lambda_for_norms(float("nan"), 1.)

    def test_scaled_vjps_preserve_bn_and_verify_actual_joint(self):
        observations = []
        for scale in (1., 64.):
            with dynamic_vjp_context():
                model, forward, precision = model_and_forward()
                before = bn_snapshot(model)
                scaler = torch.amp.GradScaler("cpu", init_scale=scale)
                optimizer = torch.optim.AdamW(model.parameters())
                scratch = {}
                observed_hooks = precision.evidence["a_backward"]
                loss, receipt = dynamic_joint_loss(model, forward, scaler, precision=precision, verify=scratch)
                self.assertEqual(receipt["amp_scale"], scale)
                self.assertEqual(receipt["vjp_count"], 2)
                self.assertTrue(receipt["vjp_bn_bitwise_unchanged"])
                self.assertTrue(bn_buffers_bitwise_equal(before, bn_snapshot(model)))
                self.assertIs(observed_hooks, precision.evidence["a_backward"])
                self.assertEqual(observed_hooks, {})
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                self.assertEqual(set(observed_hooks), {"conv_fp32", "recast"})
                comparison = verify_unscaled_joint_proto(model, scratch)
                self.assertEqual(scratch, {})
                self.assertLess(comparison["relative_l2_error"], 1e-5)
                self.assertAlmostEqual(float(model.region_parameter.grad), 12.)
                observations.append(receipt)
        for field in ("lambda_eff", "yolo_grad_l2", "pcss_grad_l2"):
            self.assertEqual(observations[0][field], observations[1][field])

    def test_empty_skips_vjps_and_keeps_exact_main(self):
        model, forward, precision = model_and_forward()
        forward["decoder_active"] = False
        with patch.object(torch.autograd, "grad", side_effect=AssertionError("No VJP on an empty auxiliary batch")):
            scratch = {}
            result, receipt = dynamic_joint_loss(model, forward, None, precision=precision, verify=scratch)
        self.assertIs(forward["main"], result)
        self.assertFalse(receipt["active"])
        self.assertEqual(receipt["vjp_count"], 0)
        self.assertIsNone(verify_unscaled_joint_proto(model, scratch))

    def test_nonfinite_unscaled_gradient_stops(self):
        model, forward, precision = model_and_forward()
        yolo = forward["yolo"]
        forward["auxiliary"]["pcss"]["loss"] = (yolo - yolo).sqrt()
        scaler = torch.amp.GradScaler("cpu", init_scale=1.)
        with self.assertRaisesRegex(ValueError, "Nonfinite C4 unscaled"):
            dynamic_joint_loss(model, forward, scaler, precision=precision)
        self.assertEqual(precision.evidence["a_backward"], {})
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()

