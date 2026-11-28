"""Targeted regressions for H200 freeze, quota receipts and refusal before imports."""

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from tools.exp18 import formal_preflight as formal
from tools.exp18.formal_capacity import capacity

ROOT = Path(__file__).resolve().parents[3]


class FormalPreflightTests(unittest.TestCase):
    def test_locked_arm_order_and_approved_lambda(self):
        result = formal.verify(ROOT)
        self.assertEqual(result["arm_order"], ["j1", "a1_true", "a1_shuffled"])
        self.assertEqual(result["lambda_by_arm"],
                         {"j1": None, "a1_true": 10.198122024536133, "a1_shuffled": 10.198122024536133})
        self.assertEqual(result["pretraining_status"], "EXP18_FINAL_PRETRAINING_VALIDATION_HOLD")
        self.assertFalse(result["formal_training_authorized"])
        self.assertEqual(result["formal_claims"], 0)
        self.assertIsNone(json.loads((ROOT / "configs/exp18/runtime_storage_v2_h200.json").read_bytes())["lambda_state"])

    def test_semantic_mismatch_rejected_even_with_matching_user_file_sha(self):
        arm_file = "a1_shuffled.json"
        original = formal.read_json
        def changed_loader(path):
            value = original(path)
            if path.name == arm_file:
                value["lambda_state"] = 1.0
            return value
        with patch.object(formal, "read_json", side_effect=changed_loader):
            with self.assertRaisesRegex(ValueError, "Locked formal H200 configuration differs: a1_shuffled"):
                formal.verify(ROOT)

    def test_project_quota_and_all_val_records(self):
        evidence = ROOT / formal.EVIDENCE
        load = lambda n: formal.read_json(evidence / n)
        inputs = [load(n) for n in ("LIVE_STORAGE_AND_VAL.json", "COLD_VERIFICATION.json",
                                    "ARCHIVE_SIZE_METADATA.json", "FORMAL_RUNTIME_REPLAY.json")]
        actual = capacity(ROOT, *inputs)
        self.assertEqual(actual, load("FORMAL_CAPACITY.json"))
        self.assertEqual(actual["prediction_file_count"], 73920)
        self.assertEqual(actual["formal_storage_gate"], "HOLD")
        self.assertLess(actual["quota_available_bytes"], actual["planning_required_bytes"])
        self.assertGreater(actual["physical_device_available_bytes"], actual["quota_available_bytes"])

    def test_train_entry_refuses_before_framework(self):
        code = """import sys
from tools.exp18.formal_preflight import main
try:
    main(['train'])
except ValueError as exc:
    assert 'formal training is locked' in str(exc)
else:
    raise AssertionError('Formal entry was not refused')
assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules
"""
        completed = subprocess.run([sys.executable, "-B", "-S", "-c", code], cwd=ROOT,
                                   capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
