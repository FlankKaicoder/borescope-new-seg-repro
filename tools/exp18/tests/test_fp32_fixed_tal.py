"""Use the installed TAL implementation on a synthetic CPU batch."""

import unittest

import torch
from ultralytics.utils.tal import TaskAlignedAssigner

from tools.exp18.fp32_fixed_tal import fixed_positive_assignment


class FixedAssignmentTests(unittest.TestCase):
    def test_keeps_native_scoring_and_freezes_only_discrete_edges(self):
        assigner = TaskAlignedAssigner(topk=2, num_classes=2, stride=[8, 16, 32])
        anchors = torch.tensor([[2., 2.], [4., 4.], [6., 6.], [8., 8.]])
        box = torch.tensor([0., 0., 12., 12.])
        boxes = box.repeat(1, 4, 1)
        targets = box.repeat(1, 1, 1)
        labels = torch.zeros((1, 1, 1))
        valid = torch.ones((1, 1, 1), dtype=torch.bool)
        reference_scores = torch.tensor([[[.91, 0.], [.79, 0.], [.41, 0.], [.34, 0.]]])
        changed_scores = torch.tensor([[[.1, 0.], [.4, 0.], [.3, 0.], [.9, 0.]]])
        boxes_and_targets = (boxes, anchors, labels, targets, valid)
        reference = assigner(reference_scores, *boxes_and_targets)
        changed = assigner(changed_scores, *boxes_and_targets)
        self.assertEqual(int(reference[3].sum()), 2)
        self.assertFalse(torch.equal(reference[3], changed[3]))
        with fixed_positive_assignment(assigner, reference[3], reference[4]):
            replay = assigner(reference_scores, *boxes_and_targets)
            fixed = assigner(changed_scores, *boxes_and_targets)
        self.assertTrue(all(x.dtype == y.dtype and torch.equal(x, y)
                            for x, y in zip(reference, replay, strict=True)))
        self.assertTrue(torch.equal(reference[3], fixed[3]))
        self.assertTrue(torch.equal(reference[4], fixed[4]))
        self.assertFalse(torch.equal(reference[2], fixed[2]))
        self.assertTrue(torch.equal(changed[3], assigner(changed_scores, *boxes_and_targets)[3]))
        self.assertFalse(torch.cuda.is_initialized())
