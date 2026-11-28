"""Check dtype handling with the native BCE and box losses on CPU."""

from types import SimpleNamespace
import unittest

import torch
from ultralytics.utils.loss import BboxLoss

from tools.exp18.fp32_fixed_targets import fixed_supervision


class FixedSupervisionTests(unittest.TestCase):
    def test_actual_loss_inputs_share_fp32_scores_boxes_and_dfl(self):
        criterion = SimpleNamespace(assigner=torch.nn.Identity(), bce=torch.nn.BCEWithLogitsLoss(),
                                    bbox_loss=BboxLoss(reg_max=4))
        scores = torch.tensor([[[.830098], [.686071], [0.]]])
        boxes = torch.tensor([[[.125, .25, 1.375, 1.625]]]).expand(1, 3, 4)
        foreground = torch.tensor([[True, True, False]])
        index = torch.zeros((1, 3), dtype=torch.long)
        targets = (index, boxes, scores, foreground, index)
        original = criterion.assigner.forward
        observations = []
        for dtype in (torch.float32, torch.float16):
            logits = torch.tensor([[[1.25], [-.5], [.75]]], dtype=dtype)
            points = torch.tensor([[.5, .5], [.5, 1.5], [1.5, .5]], dtype=dtype)
            strides = torch.full((3, 1), 8, dtype=dtype)
            image_size = torch.tensor([16, 16], dtype=dtype)
            with torch.autocast("cpu", enabled=dtype == torch.float16, dtype=torch.float16):
                with fixed_supervision(criterion, lambda *_: targets) as (observed, casts):
                    _, assigned_boxes, assigned_scores, fg, _ = criterion.assigner(logits, boxes)
                    bce = criterion.bce(logits, assigned_scores.to(dtype))
                    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, scores)
                    self.assertEqual(float(bce), float(expected))
                    if dtype == torch.float16:
                        rounded = torch.nn.functional.binary_cross_entropy_with_logits(logits, scores.half())
                        self.assertNotEqual(float(bce), float(rounded))
                    iou, dfl = criterion.bbox_loss(
                        torch.zeros((1, 3, 16), dtype=dtype), assigned_boxes.to(dtype), points,
                        assigned_boxes, assigned_scores, assigned_scores.sum(), fg, image_size, strides)
                    self.assertTrue(torch.isfinite(iou) and torch.isfinite(dfl))
            self.assertEqual(casts, {"native_dtype": str(dtype), "shared_dtype": "torch.float32"})
            self.assertTrue(torch.equal(observed["bce_scores"], scores))
            self.assertEqual(observed["dfl_foreground"].shape, (2, 4))
            self.assertEqual(criterion.assigner.forward, original)
            observations.append(observed)
        self.assertFalse(torch.equal(scores.half().float(), scores))
        self.assertTrue(all(torch.equal(value, observations[1][key]) for key, value in observations[0].items()))
        self.assertFalse(torch.cuda.is_initialized())
