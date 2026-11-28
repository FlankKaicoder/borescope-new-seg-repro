"""CPU tests for the temporary checkpoint type and AMP replay step wiring."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tools.exp18.amp_gate import Budget, Permit
from tools.exp18.amp_short_restore import PACKETS, ShortArm, compare_restore, fingerprints, main, short_profile
from tools.exp18.checkpoint import ImmutableCheckpointStore, PROBE_KIND, validate_payload
from tools.exp18.optimizer import CPUModelEMA
from tools.exp18.protocol import make_protocol
from tools.exp18.tests.test_recovery import BINDINGS, make


class ShortRestoreTests(unittest.TestCase):
    def test_matrix_and_missing_permit(self):
        p = short_profile(Path(__file__).resolve().parents[3])
        self.assertEqual(PACKETS, (2064, 2071, 2079))
        self.assertEqual([r["S"] for r in p["steps"]], [12, 0, 6])
        self.assertEqual([p["limits"][k] for k in ("A", "N", "optimizer_update")], [12, 6, 12])
        self.assertEqual(p["restore_after"], 2)
        with self.assertRaisesRegex(ValueError, "permission"):
            main(["run", "--output", "unowned"])

    def test_exact_replay_reuses_core_and_separates_temporary_checkpoint(self):
        engine, _, scaler = make()
        engine.scheduler.last_epoch = -1
        trainer = SimpleNamespace(model=engine.model, optimizer=engine.optimizer, scheduler=engine.scheduler,
                                  scaler=scaler, ema=CPUModelEMA(engine.model), _model_train=engine.model.train)
        profile = short_profile(Path(__file__).resolve().parents[3])
        protocol = make_protocol(200)
        with (TemporaryDirectory() as temporary, patch.object(torch.cuda, "get_rng_state_all", return_value=[]),
              patch.object(torch.cuda, "set_rng_state_all") as cuda_set_rng):
            permit = object.__new__(Permit)
            permit.stage, permit.sha256, permit.output = "short_restore", "a" * 64, Path(temporary).resolve()
            permit.document = {"limits": profile["limits"]}
            bindings = {**BINDINGS, "purpose": "short_restore", "engineering_approval_sha256": permit.sha256}
            budget = Budget(profile["limits"])
            arm = ShortArm(trainer, "a1_true", protocol, profile, bindings, permit, budget)
            store = ImmutableCheckpointStore(permit.output / "continuous", bindings, create=True, engineering=permit, budget=budget)

            def synthetic_forward(_packet, step):
                loss = arm.model.loss(torch.randn(4, 4), active=step != 2)
                return SimpleNamespace(total=loss, state=loss * 0, head_active=step != 2, yolo=loss,
                                       supcon=loss * 0, matching_sha256="b" * 64)

            with patch.object(arm, "forward_batch", side_effect=synthetic_forward):
                rows = []
                for step in range(1, 4):
                    row = arm.apply({"source_record_sha256": "d" * 64}, step, lambda _phase: None)
                    rows.append(row)
                    record = arm.capture()
                    if step == 2:
                        self.assertEqual(row["head_before"], row["head_after"])
                        self.assertEqual(record["artifact_kind"], PROBE_KIND)
                        with self.assertRaisesRegex(ValueError, "own engineering permit"):
                            validate_payload(record, bindings)
                        anchor = store.save(record)
                        at_two = fingerprints(record)
                recorded = fingerprints(record)
                arm.restore(store.load(anchor))
                self.assertTrue(compare_restore(at_two, fingerprints(arm.capture()))["match"])
                replay = arm.apply({"source_record_sha256": "d" * 64}, 3, lambda _phase: None)
                self.assertTrue(compare_restore(recorded, fingerprints(arm.capture()), rows[2], replay)["match"])
                self.assertFalse(compare_restore(recorded, {**recorded, "bn": "wrong"})["match"])
            self.assertEqual(arm.head_updates, 2)
            self.assertEqual([budget.counts[k] for k in ("joint_backward", "optimizer_update", "EMA_update")], [4, 4, 4])
            self.assertEqual([budget.counts[k] for k in ("checkpoint_save", "checkpoint_readback", "checkpoint_restore")], [1, 1, 1])
            cuda_set_rng.assert_called_once_with([])
        self.assertFalse(torch.cuda.is_initialized())
