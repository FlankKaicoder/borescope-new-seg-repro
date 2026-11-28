"""Targeted CPU regression for numerical metrics and the frozen BN VJP probe."""

from types import SimpleNamespace
import unittest

import torch

from tools.exp18.amp_gate import Budget, FP32_LIMITS, fp32_profile
from tools.exp18.fp32_numerical import _bn_local_vjp, relative_loss, vector_metrics


class NumericalTests(unittest.TestCase):
    def test_budget_matrix_and_relative_metrics(self):
        profile = fp32_profile({"synthetic": True})
        self.assertEqual(profile["steps"], [2071, 2064, 2079])
        self.assertEqual(profile["limits"], FP32_LIMITS)
        self.assertEqual(profile["limits"]["component_autograd"], 18 + 8 + 2 + 4)
        self.assertEqual(relative_loss(0., 0.), 0.)
        self.assertIsNone(relative_loss(0., 1.))
        zero = torch.zeros(3)
        self.assertEqual(vector_metrics(zero, zero)["cosine"], 1.)
        self.assertIsNone(vector_metrics(zero, zero + 1.)["relative_l2"])
        value = torch.tensor([3., 4.])
        self.assertEqual(vector_metrics(value, -value)["relative_l2"], 2.)
        self.assertEqual(vector_metrics(value, -value)["cosine"], -1.)

    def test_local_vjp_uses_one_component_call(self):
        bn = torch.nn.BatchNorm2d(3)
        a = torch.arange(180, dtype=torch.float32).reshape(3, 3, 4, 5) / 157.
        n = a[:2] * .7 + .1
        variance, mean = torch.var_mean(a, dim=(0, 2, 3), unbiased=False)
        stats = SimpleNamespace(mean=mean, biased_variance=variance, elements_per_channel=60)
        budget = Budget(FP32_LIMITS)
        evidence = _bn_local_vjp(bn, stats, n, budget)
        self.assertEqual(budget.counts["component_autograd"], 1)
        self.assertEqual(evidence["N_sample_shape"], [2, 3, 4, 5])
        for result in (evidence["forward"], *evidence["gradient"].values()):
            self.assertLessEqual(result["relative_l2"], 1e-4)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
