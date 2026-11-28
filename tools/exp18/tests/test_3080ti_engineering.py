"""CPU tests for the RTX 3080 Ti engineering authority, cases, and invariants."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from tools.exp18 import amp_gate
from tools.exp18.amp_gate import Budget, GIB, LIMITS, Permit, case_profile, memory_evidence
from tools.exp18.amp_packets import compare_case
from tools.exp18.common import digest, sha256, write_json_exclusive
from tools.exp18.native_v2_bridge import NativeV2Bridge, run_native_v2
from tools.exp18.protocol import make_protocol
from tools.exp18.storage_v2 import CheckpointRepository

REPO = Path(__file__).resolve().parents[3]
PRIVATE = REPO / "private_assets/exp18_3080ti_tests"


class Gate3080TiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = case_profile(REPO)

    def test_exact_cases_and_call_schedule(self):
        p = self.profile
        self.assertEqual([c["step"] for c in p["cases"]], [2071, 2079, 2064, 984, 932, 355, 2129])
        self.assertEqual([c["N_images"] for c in p["cases"]], [0, 6, 9, 0, 13, 16, 14])
        self.assertEqual(sum(c["source"]["kind"] == "REBUILD_EPOCH" for c in p["cases"]), 4)
        self.assertEqual(sum(c["source"]["kind"] == "R5_CACHE" for c in p["cases"]), 3)
        self.assertEqual(len(amp_gate.case_schedule()), 17)
        self.assertEqual(LIMITS["N"], 10)
        self.assertIsNone(p["lambda_state"])
        self.assertFalse(p["formal_training_authorized"])

    def test_packet_evidence_and_identity_bound(self):
        native = {"step": 7, "augmented_tensors_sha256": "alpha", "ordered_sources_sha256": "beta"}
        matching = {"sha256": "gamma", "a_rows": [5]}
        traces, n_replay = [{"trace_sha256": "bound"}], [{"N": "pool"}]
        row = {"native": native, "traces": traces, "matching": matching, "N_replay": n_replay}
        case = {"record_sha256": digest(row), "native_sha256": digest(native), "traces_sha256": digest(["bound"]),
                "N_replay_sha256": digest(n_replay), "matching_sha256": "gamma", "S": 1, "N_images": 1}
        compare_case(case, row, native, traces, matching, n_replay)
        with self.assertRaisesRegex(ValueError, "sealed data"):
            compare_case(case, row, native, traces, matching, [{"N": "different"}])
        with self.assertRaisesRegex(ValueError, "N/S"):
            compare_case({**case, "S": 2}, row, native, traces, matching, n_replay)
        bridge = object.__new__(NativeV2Bridge)
        p = SimpleNamespace(batch={"j2_replay": [SimpleNamespace(compact_record=lambda: traces[0])]},
                            replay_records=n_replay, plan=SimpleNamespace(sha256="gamma"))
        self.assertEqual(bridge.packet_evidence_v2({"native": native, "prepared": p}), {
            "images_sha256": "beta", "A_sha256": "alpha", "augmentation_sha256": digest(traces),
            "N_sha256": digest(n_replay), "matching_sha256": "gamma"})

    def test_allocated_peak_and_nvml_both_constrain_margin(self):
        spec = {"total": 12*GIB, "free_before": 11*GIB, "sampled_minimum_free": 2*GIB,
                "peak_allocated": 8*GIB, "peak_reserved": 10*GIB}
        self.assertTrue(memory_evidence(**spec)["passes"])
        self.assertFalse(memory_evidence(**{**spec, "sampled_minimum_free": GIB-1})["passes"])
        self.assertFalse(memory_evidence(**{**spec, "peak_reserved": 10*GIB+1})["passes"])
        with self.assertRaisesRegex(ValueError, "Invalid"):
            memory_evidence(**{**spec, "peak_allocated": 11*GIB})

    def test_budget_stops_before_extra_use(self):
        budget = Budget()
        for _ in range(17):
            budget.take("joint_backward")
        with self.assertRaisesRegex(ValueError, "exhausted"):
            budget.take("joint_backward")
        self.assertEqual(budget.counts["joint_backward"], 17)
        for name in ("optimizer_update", "component_autograd", "VAL", "TEST", "unregistered"):
            with self.assertRaisesRegex(ValueError, "exhausted"):
                budget.take(name)
            self.assertEqual(budget.counts[name], 0)

    def test_no_permit_fails_before_frameworks_or_output(self):
        child = """
import sys
from pathlib import Path
from tools.exp18.engineering3080 import main
for operation in ('prepare-train','amp-smoke'):
    try: main([operation,'--output',sys.argv[1]])
    except ValueError as e: assert 'approval' in str(e)
    else: raise AssertionError(operation)
assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules
assert not Path(sys.argv[1]).exists()
"""
        output = PRIVATE / uuid.uuid4().hex
        subprocess.run([sys.executable, "-B", "-c", child, str(output)], cwd=REPO, check=True)

    def test_train_only_guard_blocks_heldout_before_open(self):
        from tools.exp18.guards import TrainOnlyGuard
        guard = TrainOnlyGuard((PRIVATE,))
        with self.assertRaisesRegex(ValueError, "VAL"):
            guard.check_read(PRIVATE / "images" / "val" / "sentinel.jpg")
        with self.assertRaises(PermissionError):
            guard.check_read(PRIVATE / "images" / "test" / "sentinel.jpg")

    def test_amp_tempdir_survives_the_write_and_delete_guard(self):
        child = """
import sys, tempfile
from pathlib import Path
from tools.exp18.amp_smoke import isolated_io
from tools.exp18.guards import configure_retained_tempdir
root = Path(sys.argv[1])
owned = root / 'tmp'
owned.mkdir(parents=True)
configure_retained_tempdir(owned)
with isolated_io(root):
    assert Path(tempfile.gettempdir()) == owned
    with tempfile.TemporaryDirectory() as directory:
        marker = Path(directory) / 'marker.txt'
        marker.write_text('synthetic', encoding='utf-8')
    assert marker.read_text(encoding='utf-8') == 'synthetic'
"""
        subprocess.run([sys.executable, "-B", "-c", child, str(PRIVATE / uuid.uuid4().hex)],
                       cwd=REPO, check=True)

    def test_formal_v2_not_enabled_by_the_scientific_draft(self):
        with self.assertRaisesRegex(ValueError, "CPU phase forbids train"):
            run_native_v2(lambda: self.fail("constructing native bridge"), make_protocol(200), None, None, None, None)
        path = PRIVATE / uuid.uuid4().hex
        with self.assertRaisesRegex(ValueError, "CPU phase forbids train"):
            CheckpointRepository(path, {}, create=True, max_bytes=100, native_protocol=make_protocol(200))
        self.assertFalse(path.exists())

    def test_stage_and_quota_cannot_be_swapped(self):
        # Synthetic receipts remain under private unit test storage.
        output_root = (PRIVATE / uuid.uuid4().hex).resolve()
        output_root.mkdir(parents=True)
        output, code = output_root / "case", "a"*40
        sha = lambda path: sha256(path)
        g0 = output_root / "synthetic_g0.json"
        fs = output_root / "synthetic_fs.json"
        write_json_exclusive(g0, {"status": "G0_R_ENGINEERING_PASS", "code_commit": code, "gpu_uuid": "synthetic_gpu",
                                  "output_mount": str(output_root), "project_free_bytes": 32*GIB,
                                  "output_inode_bound": 80, "project_free_inodes": 500})
        write_json_exclusive(fs, {"status": "LINUX_STORAGE_PROBE_PASS", "output_mount": str(output_root)})
        spec = {"schema": "EXP18_ENGINEERING_APPROVAL_V1", "stage": "amp_smoke", "gpu_uuid": "synthetic_gpu",
                "decision": "APPROVED_ENGINEERING_ONLY", "formal_training_authorized": False, "lambda_state": None,
                "profile_sha256": digest(self.profile), "code_commit": code, "output": str(output), "limits": LIMITS,
                "train_packets": {"path": "mock_manifest.json", "sha256": "b"*64},
                "g0_revision": {"path": str(g0), "sha256": sha(g0)}, "linux_filesystem": {"path": str(fs), "sha256": sha(fs)}}
        approved = output_root / "synthetic_approval.json"
        write_json_exclusive(approved, spec)
        with patch.object(amp_gate, "ROOT", output_root), patch("shutil.disk_usage", return_value=SimpleNamespace(free=32*GIB)):
            permit = Permit(approved, sha(approved), stage="amp_smoke", profile=self.profile, code=code, output=output)
            self.assertEqual(permit.stage, "amp_smoke")
            with self.assertRaisesRegex(ValueError, "does not bind"):
                Permit(approved, sha(approved), stage="prepare_train", profile=self.profile, code=code, output=output)
            with self.assertRaisesRegex(ValueError, "SHA"):
                Permit(approved, "0"*64, stage="amp_smoke", profile=self.profile, code=code, output=output)
        with patch.object(amp_gate, "ROOT", output_root), patch("shutil.disk_usage", return_value=SimpleNamespace(free=32*GIB-1)):
            with self.assertRaisesRegex(ValueError, "insufficient"):
                Permit(approved, sha(approved), stage="amp_smoke", profile=self.profile, code=code, output=output)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
