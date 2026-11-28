"""Synthetic CPU checks for the R4-C gradient evidence bridge."""

import os
from pathlib import Path
import unittest

import numpy as np
import torch

from tools.exp18.data import new_epoch_loader
from tools.exp18.fp32_j1_diagnostic import _TrainCardinality, compare_gradients, graph_signature, write_gradients


class DiagnosticTests(unittest.TestCase):
    def test_named_npz_domains_and_direct_joint_residual(self):
        root = Path(os.environ["EXP18_DIAGNOSTIC_TEST_ROOT"]).resolve(strict=True) / "named_payloads"
        root.mkdir()
        named = [(n, None) for n in ("model.0.w", "model.11.w", "model.16.w", "region_projection.0.w")]
        rows = []
        for mode in ("fp32", "amp"):
            base = np.array([1., 2., 3., 0.], dtype=np.float32)
            observed = base + (np.array([0., 0., .3, 0.], dtype=np.float32) if mode == "amp" else 0.)
            data = {"yolo": observed, "supcon8": np.array([1., 0., 0., 2.], dtype=np.float32)}
            data["joint"] = data["yolo"] + data["supcon8"]
            rows.append({"precision": mode, "gradient_files": {name: write_gradients(root / f"{mode}_{name}.npz", named,
                         [x.reshape(1) for x in values]) for name, values in data.items()}})
        metrics, attribution = compare_gradients(root, rows)
        self.assertAlmostEqual(metrics["neck16"]["joint"]["relative_delta"], .1, places=6)
        self.assertEqual(metrics["projection_head"]["yolo"]["A_L2"], 0.)
        self.assertIsNone(metrics["projection_head"]["yolo"]["cosine"])
        self.assertEqual(attribution["all"]["recomposition_residual_L2"], 0.)

    def test_graph_signature_counts_different_topologies(self):
        x = torch.ones(3, requires_grad=True)
        first = graph_signature((x * 2).sum())
        second = graph_signature((x * 2).sum())
        third = graph_signature((x.square() * 2).sum())
        self.assertEqual(first, second)
        self.assertNotEqual(second["sha256"], third["sha256"])
        self.assertFalse(torch.cuda.is_initialized())

    def test_native_loader_can_read_cardinality_without_accessing_samples(self):
        dataset = _TrainCardinality()
        loader = new_epoch_loader(dataset, 0, seed=42, horizon=200)
        self.assertEqual(len(loader.sampler), 668)
        self.assertEqual(len(loader), 21)
        self.assertEqual(loader.batch_size, 32)
        with self.assertRaisesRegex(RuntimeError, "cannot iterate"):
            dataset[0]
        with self.assertRaisesRegex(RuntimeError, "cannot collate"):
            loader.collate_fn([])
