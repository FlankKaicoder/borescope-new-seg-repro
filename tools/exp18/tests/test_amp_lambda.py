"""Synthetic CPU acceptance for the common AMP lambda engineering stage."""

import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from tools.exp18.amp_gate import Budget, case_profile, GIB
from tools.exp18.amp_lambda import _append, _audit_calls, _audit_memory, audit, component_payloads, main
from tools.exp18.amp_packets import lambda_packet_sources
from tools.exp18.bn import buffer_snapshot, buffers_equal, cpu_rng_state, rng_equal
from tools.exp18.common import digest, sha256, write_json_exclusive
from tools.exp18.fp32_j1_diagnostic import write_gradients
from tools.exp18.lambda_candidate import case_order, metrics, solve
from tools.exp18.lambda_profile import ARMS, COMPONENTS, calibration_profile, recovery_packet_profile
from tools.exp18.model import AForward, add_state_head, forward_joint, forward_joint_arms, pool_raw_regions
from tools.exp18.storage_v2 import relative_receipt

ROOT = Path(__file__).resolve().parents[3]


class LambdaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = calibration_profile(ROOT)

    def test_frozen_profiles_and_unauthorized_operations(self):
        p = self.profile
        self.assertEqual([row["step"] for row in p["cases"]], [2060, 2059, 2064, 2068, 2076, 2079])
        self.assertEqual([row["step"] for row in recovery_packet_profile(p)["cases"]], [2060, 2059, 2068, 2076])
        self.assertEqual([r["position"] for r in p["states"]], [0, 105, 1050, 2100])
        self.assertEqual(len(case_order(p)), 24)
        self.assertEqual(p["limits"]["component_autograd"], 72)
        self.assertEqual(p["prepare_limits"]["epoch_rebuild"], 0)
        self.assertIsNone(p["lambda_state"])
        self.assertEqual(digest(case_profile(ROOT)), p["amp_profile_sha256"])
        for operation in ("prepare-lambda-train", "calibrate-amp"):
            with self.assertRaisesRegex(ValueError, "approval"):
                main([operation, "--output", "undeclared-output"])
        budget = Budget(p["limits"])
        for _ in range(72):
            budget.take("component_autograd")
        for name in ("component_autograd", "joint_backward", "optimizer_update", "EMA_update", "train", "VAL", "TEST"):
            with self.assertRaisesRegex(ValueError, "budget"):
                budget.take(name)

    def _rows(self, q=.01):
        return [{"state": state, "step": step, "metrics": {
            arm: {"backbone": {"q": q}, "neck": {"q": q}} for arm in ARMS}}
            for state, step in case_order(self.profile)]

    def test_candidate_is_shared_and_fresh_caps_upper_bound(self):
        rows = self._rows()
        candidate = solve(rows, self.profile)
        self.assertEqual(candidate["candidate_lambda"], 2.)
        self.assertEqual(candidate["fp32_bits"], "40000000")
        self.assertEqual(len(candidate["historical_medians"]), 6)
        rows[0]["metrics"][ARMS[1]]["neck"]["q"] = .08
        candidate = solve(rows, self.profile)
        self.assertLessEqual(candidate["candidate_lambda"], 1.25)
        self.assertEqual(candidate["upper_at"], ["fresh", 2060, ARMS[1], "neck", "pointwise"])

    def test_zeros_nonfinite_and_no_intersection(self):
        rows = self._rows()
        rows[0]["metrics"][ARMS[0]]["neck"]["q"] = None
        rows[-1]["metrics"][ARMS[0]]["backbone"]["q"] = 0.
        self.assertEqual(solve(rows, self.profile)["candidate_lambda"], 2.)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            solve(rows[:-1], self.profile)
        for q, message in ((float("nan"), "Invalid"), (1., "No common")):
            altered = copy.deepcopy(rows)
            altered[0]["metrics"][ARMS[0]]["neck"]["q"] = q
            with self.assertRaisesRegex(ValueError, message):
                solve(altered, self.profile)
        for row in rows[6:12]:
            row["metrics"][ARMS[0]]["backbone"]["q"] = 0.
        with self.assertRaisesRegex(ValueError, "Zero"):
            solve(rows, self.profile)

    def test_real_interval_can_contain_no_binary32_value(self):
        rows = self._rows()
        for row in rows:
            row["metrics"][ARMS[0]]["backbone"]["q"] = .01 / (1. + 2e-8)
            row["metrics"][ARMS[1]]["backbone"]["q"] = .03 / (1. + 8e-8)
        with self.assertRaisesRegex(ValueError, "no positive finite FP32"):
            solve(rows, self.profile)

    def test_domains_ignore_projection_and_head_in_ratio(self):
        base = {"model.0.weight": 2., "model.16.weight": 4., "region_projection.weight": 10., "state_head.weight": 0.}
        data = {label: {name: np.array([value], dtype=np.float32) for name, value in base.items()}
                for label in COMPONENTS}
        for arm in ARMS:
            data[arm]["region_projection.weight"][0] = 100.
            data[arm]["state_head.weight"][0] = 200.
        observed = metrics(data)
        self.assertEqual(observed[ARMS[0]]["backbone"]["q"], 1.)
        self.assertEqual(observed[ARMS[0]]["neck"]["q"], 1.)
        self.assertIsNone(observed[ARMS[0]]["state_head"]["q"])
        data["main"]["model.16.weight"][0] = 0.
        with self.assertRaisesRegex(ValueError, "Neck main"):
            metrics(data)
        for arm in ARMS:
            data[arm]["model.16.weight"][0] = 0.
        self.assertIsNone(metrics(data)[ARMS[0]]["neck"]["q"])
        data["main"]["model.0.weight"][0] = 0.
        with self.assertRaisesRegex(ValueError, "Backbone"):
            metrics(data)

    def test_shared_graph_matches_single_arm_and_three_vjps(self):
        torch.manual_seed(42)
        model = nn.Module()
        model.model = nn.Sequential(nn.Conv2d(3, 64, 1), nn.BatchNorm2d(64),
                                    *[nn.Identity() for _ in range(14)], nn.Conv2d(64, 64, 1))
        model.region_projection = nn.Linear(64, 3)
        add_state_head(model, seed=77)
        single = copy.deepcopy(model)
        a = torch.randn(2, 3, 2, 2)
        n = torch.randn(2, 3, 2, 2)
        mask = torch.ones(2, 4, 4, dtype=torch.long)
        regions = SimpleNamespace(cells=np.ones(2, dtype=np.int64), slots=np.arange(2),
                                  ordinals=np.zeros(2, dtype=np.int64), max_instances=1)
        plan = {"a_rows": (0, 1), "n_rows": (0, 1), "permutation": (1, 0),
                "weights": (.5, .5), "sha256": "a" * 64}
        budget = Budget(self.profile["limits"])
        calls = []

        def a_forward(model, batch, _):
            budget.take("A")
            p3 = model.model(batch["img"])
            return AForward(p3.square().mean(), model.region_projection(p3.mean((2, 3))).square().mean(), p3)

        def n_forward(model, images):
            budget.take("N")
            return model.model(images)

        args = ({"img": a, "masks": mask}, regions, n, mask, regions, plan)
        shared = {"lambda_state": 1., "a_forward": a_forward, "n_forward": n_forward}
        rng = cpu_rng_state()
        branches = forward_joint_arms(model, *args, arms=ARMS, **shared)
        self.assertTrue(rng_equal(rng, cpu_rng_state()))
        self.assertEqual(int(model.model[1].num_batches_tracked), 1)
        after = buffer_snapshot(model)
        values, evidence = component_payloads(model, branches, torch.amp.GradScaler("cpu", init_scale=1.),
                                                1., budget, calls.append)
        self.assertTrue(buffers_equal(model, after))
        self.assertEqual(calls, list(COMPONENTS))
        self.assertEqual(dict(budget.counts), {"A": 1, "N": 1, "component_autograd": 3})
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        for arm in ARMS:
            self.assertGreater(evidence[arm]["N_grad_norm"], 0.)
            other = forward_joint(copy.deepcopy(single), *args, arm=arm, **shared)
            self.assertEqual(evidence[arm]["loss"], float(other.state.detach()))
        self.assertTrue(0. < metrics(values)[ARMS[0]]["backbone"]["q"])
        self.assertFalse(torch.cuda.is_initialized())

    def test_composite_packets_keep_two_original_and_four_new(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            profile = copy.deepcopy(self.profile)
            real = case_profile(ROOT)
            recovered = recovery_packet_profile(profile)

            def manifest(directory, p):
                directory.mkdir()
                rows = []
                for c in p["cases"]:
                    f = directory / f"step_{c['step']:04d}.pt"
                    f.write_bytes(f.name.encode())
                    rows.append({"step": c["step"], "source_record_sha256": c["record_sha256"],
                                 **relative_receipt(directory, f)})
                path = directory / "train_packets.json"
                write_json_exclusive(path, {"status": "PREPARED_TRAIN_PASS", "schema": "EXP18_3080TI_FROZEN_TRAIN_PACKET_V1",
                                            "profile_sha256": digest(p), "packets": rows})
                return path, rows

            legacy, old = manifest(root / "original", real)
            profile["smoke_train_manifest_sha256"] = sha256(legacy)
            recovered = recovery_packet_profile(profile)
            new, rows = manifest(root / "recovered", recovered)
            calls = new.parent / "attempts.jsonl"
            calls.write_bytes(b"snapshot")
            packets = {r["step"]: {"origin": "smoke_sealed", **r} for r in old if r["step"] in profile["reused_steps"]}
            packets.update({r["step"]: {"origin": "r5_A_recovered_N_prepared", **r} for r in rows})
            composite = new.parent / "lambda_packets.json"
            smoke_binding = {"path": str(legacy), "sha256": sha256(legacy)}
            write_json_exclusive(composite, {
                "status": "PREPARED_LAMBDA_TRAIN_PASS", "profile_sha256": digest(profile), "smoke_train": smoke_binding,
                "recovered_train": relative_receipt(new.parent, new), "attempts": relative_receipt(new.parent, calls),
                "counts": {k: profile["prepare_limits"][k] for k in ("historical_A_packet_load", "epoch_rebuild", "prepared_packet_save")},
                "packets": [packets[c["step"]] for c in profile["cases"]]})
            permit = SimpleNamespace(document={"lambda_packets": {"path": str(composite), "sha256": sha256(composite)},
                                               "train_packets": smoke_binding})
            with patch("tools.exp18.amp_packets.ROOT", root):
                readers = lambda_packet_sources(permit, profile, real)
                self.assertEqual(readers[2064].root, legacy.parent)
                self.assertEqual(readers[2060].root, new.parent)
                (new.parent / "step_2060.pt").write_bytes(b"altered synthetic fixture")
                with self.assertRaisesRegex(ValueError, "size or SHA"):
                    lambda_packet_sources(permit, profile, real)

    def test_offline_audit_recomputes_all_cases_and_rejects_changed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = None
            approval = "a" * 64
            def reserve(op, ordinal):
                _append(root / "attempts.jsonl", {"operation": op, "ordinal": ordinal, "case": case, "approval_sha256": approval})
            p = self.profile
            budget = Budget(p["limits"], reserve=reserve)
            per_case = ("snapshot_restore", "A", "N", "component_autograd", "component_autograd", "component_autograd")
            for op in p["limits"]:
                if op not in per_case:
                    for _ in range(p["limits"][op]):
                        budget.take(op)
            evidence = {"total": 12*GIB, "free_before": 11*GIB, "sampled_minimum_free": GIB,
                        "peak_allocated": 9*GIB, "peak_reserved": 10*GIB, "margin": GIB,
                        "allocator_headroom": GIB, "passes": True}
            rows = []
            for phase in ("setup", "setup_end"):
                _append(root / "memory.jsonl", {"phase": phase, **evidence})
            for state, step in case_order(p):
                case = {"state": state, "step": step}
                for op in per_case:
                    budget.take(op)
                for phase in ("A", "N", *COMPONENTS, "released", "end"):
                    _append(root / "memory.jsonl", {**case, "phase": phase, **evidence})
                names = (("model.0.weight", None), ("model.16.weight", None), ("state_head.weight", None))
                values = {key: [np.array([x], dtype=np.float32) for x in (
                    (100., 200., 0.) if key == "main" else (1., 2., 3.))]
                    for key in COMPONENTS}
                gradients = {key: write_gradients(root / f"{state}_{step}_{key}.npz", names, arrays)
                             for key, arrays in values.items()}
                rows.append({**case, "memory": evidence, "gradients": gradients,
                             "metrics": metrics({key: dict(zip((n for n, _ in names), arrays, strict=True))
                                                 for key, arrays in values.items()})})
            _audit_calls(root, p, approval)
            _audit_memory(root, rows, p)
            result = root / "lambda_result.json"
            candidate = solve(rows, p)
            write_json_exclusive(result, {"status": "AMP_LAMBDA_CANDIDATE_PENDING_REVIEW", "profile_sha256": digest(p),
                                          "counts": p["limits"], "approval_sha256": approval, "rows": rows,
                                          "candidate": candidate, "evidence": [
                                              relative_receipt(root, root / name)
                                              for name in ("attempts.jsonl", "memory.jsonl")]})
            self.assertEqual(audit(result, p)["candidate"]["candidate_lambda"], 2.)
            (root / rows[-1]["gradients"]["main"]["file"]).write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "size or SHA"):
                audit(result, p)
            _append(root / "memory.jsonl", {**case, "phase": "A", **evidence})
            with self.assertRaisesRegex(ValueError, "telemetry"):
                _audit_memory(root, rows, p)
