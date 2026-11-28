"""Targeted CPU regression for numerical metrics and the frozen BN VJP probe."""

from types import SimpleNamespace
import unittest

import torch

from tools.exp18.amp_gate import Budget, FP32_LIMITS, fp32_profile
from tools.exp18.fp32_numerical import (_bn_local_vjp, compare_precisions, gradient_domain_metrics,
                                       gradient_domain_slices, relative_loss, vector_metrics)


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

    def test_gradient_domain_slices_preserve_offsets_and_neck16_subset(self):
        names = [(name, torch.empty(count)) for name, count in (
            ("model.0.conv.weight", 2), ("model.11.conv.weight", 1), ("model.16.cv2.bn.weight", 1),
            ("model.23.proto.weight", 1), ("region_projection.0.weight", 2))]
        layout = gradient_domain_slices(names)
        self.assertEqual(layout, {"backbone": [[0, 2]], "neck": [[2, 3], [3, 4]], "neck16": [[3, 4]],
                                  "projection_head": [[5, 7]]})
        reference = torch.tensor([3., 4., 1., 2., 10., 1., 0.])
        observed = torch.tensor([3., 4., 1., 0., 100., 0., 1.])
        measured = gradient_domain_metrics(reference, observed, layout)
        self.assertEqual(measured["backbone"]["relative_l2"], 0.)
        self.assertAlmostEqual(measured["neck"]["relative_l2"], 2. / 5.**.5)
        self.assertEqual(measured["neck16"]["relative_l2"], 1.)
        self.assertIsNone(measured["neck16"]["cosine"])
        self.assertEqual(measured["projection_head"]["cosine"], 0.)
        self.assertIsNone(gradient_domain_metrics(reference, observed, {"absent": []})["absent"])

    def test_pair_checks_pre_state_without_changing_global_gate(self):
        row = {"step": 2071, "arm": "j1", "aa_control": False,
               "shared": {"matching": "frozen"}, "head_active": False,
               "starting_state": {"weights_sha256": "W", "bn_sha256": "B"},
               "restored_rng_sha256": "R", "input_record_sha256": "I", "parameter_domain_sha256": "P",
               "gradient_domain_slices": {"backbone": [[0, 2]], "neck": [], "neck16": [], "projection_head": []},
               "loss": {"total": 1.}, "joint_decomposition": {"relative_l2": 0.}}
        value, other = torch.tensor([1., 0.]), torch.tensor([1., .1])
        bn = {"bn": {"running_mean": torch.zeros(2), "running_var": torch.ones(2), "num_batches_tracked": torch.tensor(1)}}
        profile = fp32_profile({"synthetic": True})
        fp32 = (row, {"joint": value}, bn)
        observed = compare_precisions(fp32, (row, {"joint": other}, bn), profile)
        self.assertEqual(observed["failures"], ["gradient:joint"])
        self.assertGreaterEqual(observed["gradients"]["joint"]["cosine"], .99)
        self.assertEqual(observed["gradient_domains"]["joint"]["backbone"], observed["gradients"]["joint"])
        changed = {**row, "starting_state": {"weights_sha256": "W", "bn_sha256": "changed"}}
        with self.assertRaisesRegex(ValueError, "identity differs"):
            compare_precisions(fp32, (changed, {"joint": other}, bn), profile)


if __name__ == "__main__":
    unittest.main()
