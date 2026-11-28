"""Linux, CPU-only exercise of the real cold V2 transaction and process boundaries."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import shutil
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tools.exp18.amp_cold_restore import ARM, BYTES_PER_CHECKPOINT, PACKETS, PHASE_LIMITS, STAGE, hold, journal_for, main, profile, run_phase, save_json, supervise
from tools.exp18.amp_gate import Budget, Permit
from tools.exp18.amp_short_restore import ShortArm
from tools.exp18.checkpoint import COLD_PROBE_KIND, ImmutableCheckpointStore, _BoundedWriter, capture_training_state, restore_training_state, validate_payload
from tools.exp18.common import sha256
from tools.exp18.guards import TrainOnlyGuard, configure_retained_tempdir
from tools.exp18.optimizer import CPUModelEMA
from tools.exp18.protocol import make_protocol, require_operation
from tools.exp18.storage_journal import attempt_id
from tools.exp18.tests.test_recovery import BINDINGS, make

REPO = Path(__file__).resolve().parents[3]


class SyntheticArm(ShortArm):
    def forward_batch(self, packet, step):
        self.budget.take("A")
        active = step != 2
        if active:
            self.budget.take("N")
        x = torch.randn(4, 4) * (.5 + random.random() + float(np.random.random()))
        loss = self.model.loss(x, active=active)
        return SimpleNamespace(total=loss, state=loss * 0, yolo=loss, supcon=loss * 0, head_active=active,
                               matching_sha256=packet["case"]["matching_sha256"])

    def capture(self, *, journal_prefix=None):
        return capture_training_state(self.model, self.optimizer, self.scheduler, self.ema, bindings=self.bindings,
            position={"global_update": self.step, "epoch": 0, "batch_position": self.step}, sampler_state=self._cursor(),
            head_active_updates=self.head_updates, scaler=self.scaler, counters={"optimizer_attempts": self.step, "amp_skips": 0},
            extra={"purpose": STAGE, "journal_prefix": journal_prefix})

    def restore(self, record):
        restored = restore_training_state(self.model, self.optimizer, self.scheduler, self.ema, record,
                                          bindings=self.bindings, scaler=self.scaler)
        self.step, self.head_updates = restored["position"]["global_update"], restored["head_active_updates"]
        if restored["sampler"] != self._cursor():
            raise ValueError("Synthetic sampler mismatch")


@contextmanager
def synthetic_setup(phase, bindings, budget):
    for operation in ("cuda_init", "model", "COCO_load", "stride_forward", "EMA_clone"):
        budget.take(operation)  # Reservation rehearsal only. CPU Toy and no real model or allocations.
    configured = profile(REPO)
    engine, _, scaler = make(seed={"P1": 42, "P2": 192, "P3": 297}[phase])
    engine.scheduler.last_epoch = -1
    trainer = SimpleNamespace(model=engine.model, optimizer=engine.optimizer, scheduler=engine.scheduler,
                              scaler=scaler, ema=CPUModelEMA(engine.model), _model_train=engine.model.train)
    arm = SyntheticArm(trainer, ARM, make_protocol(200), configured, bindings, None, budget)
    cases = {r["step"]: r for r in configured["steps"]}

    def packet(step):
        return {"source_record_sha256": cases[step]["record_sha256"], "case": cases[step]}

    def compare(step, row, _state):
        if row is not None:
            assert row["source_step"] == PACKETS[step-1] and row["head_active"] == (step != 2)

    yield arm, packet, lambda _phase: None, compare


def child(root, phase):
    bindings = json.loads((root / "BINDINGS.json").read_bytes())
    torch.set_num_threads(1)
    temp = root / f"temp_{phase}"
    temp.mkdir()
    configure_retained_tempdir(temp)
    with TrainOnlyGuard((root,)) as guard:
        run_phase(root, phase, bindings, lambda budget: synthetic_setup(phase, bindings, budget),
                  retirement=lambda path, sha: guard.retire_storage_v2_payload(path, sha, probe_root=root))
        save_json(root / "P3_CPU_GUARD.json", {**guard.receipt(), "CUDA_initialized": torch.cuda.is_initialized()})


def write_root():
    parent = Path(os.environ.get("EXP18_COLD_CPU_ROOT", REPO / "private_assets" / "exp18_cold_restore_cpu")).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    output = parent / attempt_id()
    output.mkdir()
    return output


class ColdRestoreTests(unittest.TestCase):
    def test_frozen_budget_and_permit_gate(self):
        p = profile(REPO)
        self.assertEqual([row["step"] for row in p["steps"]], [2064, 2071, 2079])
        self.assertEqual([row["S"] for row in p["steps"]], [12, 0, 6])
        self.assertEqual([p["limits"][k] for k in ("A", "N", "optimizer_update", "checkpoint_restore")], [4, 3, 4, 2])
        self.assertNotIn("A", PHASE_LIMITS["P3"])
        with self.assertRaisesRegex(ValueError, "permission"):
            main(["run", "--output", "unowned"])
        with self.assertRaisesRegex(ValueError, "permission"):
            main(["worker", "--phase", "P2", "--output", "unowned"])
        with self.assertRaisesRegex(ValueError, "forbids train"):
            require_operation("train", make_protocol(200))
        self.assertFalse(torch.cuda.is_initialized())

    def test_checkpoint_permit_separation_and_byte_bound(self):
        import io
        work = write_root()
        permit = object.__new__(Permit)
        permit.stage, permit.sha256, permit.output = STAGE, "d" * 64, work
        configured = profile(REPO)
        permit.document = {"limits": configured["limits"]}
        bindings = {**BINDINGS, "purpose": STAGE, "engineering_approval_sha256": permit.sha256}
        engine, _, scaler = make()
        with patch.object(torch.cuda, "get_rng_state_all", return_value=[]):
            record = capture_training_state(engine.model, engine.optimizer, engine.scheduler, engine.ema,
                bindings=bindings, position={"global_update": 0}, sampler_state={"next_batch": 0},
                head_active_updates=0, scaler=scaler, model_origin=COLD_PROBE_KIND, engineering=permit)
        store = ImmutableCheckpointStore(work / "bounded", bindings, create=True, engineering=permit,
                                         budget=Budget(configured["limits"]), max_bytes=BYTES_PER_CHECKPOINT)
        self.assertEqual(store.save(record)["artifact_kind"], COLD_PROBE_KIND)
        with self.assertRaisesRegex(ValueError, "own engineering permit"):
            validate_payload(record, bindings)
        permit.stage = "short_restore"
        with self.assertRaisesRegex(ValueError, "own engineering permit"):
            validate_payload(record, bindings, engineering=permit)
        sink = _BoundedWriter(io.BytesIO(), 3)
        sink.write(b"abc")
        with self.assertRaisesRegex(ValueError, "byte limit"):
            sink.write(b"d")
        self.assertEqual(sink.stream.getvalue(), b"abc")
        self.assertFalse(torch.cuda.is_initialized())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Requires Linux SIGKILL and flock")
    def test_cold_processes_and_pre_model_hold(self):
        base = write_root()
        print(f"EXP18_COLD_EVIDENCE={base}", flush=True)
        root = base / "positive"
        anchor1, anchor2 = base / "orphan", base / "pending_retire"
        bindings = {**BINDINGS, "purpose": STAGE, "arm_id": ARM, "execution_id": attempt_id()}

        def worker(phase):
            if phase in ("P2", "P3"):
                shutil.copytree(root, anchor1 if phase == "P2" else anchor2)
            return [sys.executable, "-B", "-u", "-m", __name__, "worker", str(root), phase]

        result = supervise(root, bindings, worker, scope="synthetic_cpu")
        journal = journal_for(root, bindings)
        self.assertEqual(result["restored_steps"], [2, 3])
        self.assertEqual(result["retired"], [1])
        guard = json.loads((root / "P3_CPU_GUARD.json").read_bytes())
        self.assertFalse(guard["CUDA_initialized"])
        self.assertEqual(guard["events"]["verified_CPU_loads"], 1)

        successor = journal.checkpoints[3]["generation"]
        shutil.copytree(root / "checkpoints" / successor, anchor1 / "checkpoints" / successor)
        pending = journal_for(anchor2, bindings)
        old = pending.checkpoints[1]["receipt"]
        pending.append("RETIRE_BEGIN", step=1, artifact_sha256=old["sha256"])

        def setup_forbidden(_budget):
            raise AssertionError("Invalid cold resume reached setup")

        for path, phase, reason in ((anchor1, "P2", "Uncommitted or missing checkpoint generation"),
                                    (anchor2, "P3", "Interrupted VAL, retirement or restore")):
            before = {file.relative_to(path).as_posix(): sha256(file) for file in path.rglob("*") if file.is_file()}
            try:
                with self.assertRaisesRegex(ValueError, reason):
                    try:
                        run_phase(path, phase, bindings, setup_forbidden)
                    except ValueError as exc:
                        hold(path, phase, exc)
                        raise
            finally:
                after = {file.relative_to(path).as_posix(): sha256(file) for file in path.rglob("*") if file.is_file()
                         and file.name != "HOLD.json"}
                self.assertEqual(before, after, "Invalid resume modified crash evidence")
            negative = json.loads((path / "HOLD.json").read_bytes())
            self.assertEqual(negative["status"], "V2_COLD_RESTORE_HOLD")
            self.assertEqual(negative["attempts_sha256"], before["attempts.jsonl"])

        torn = base / "torn_journal"
        shutil.copytree(anchor1, torn, ignore=shutil.ignore_patterns("HOLD.json"))
        with (torn / "journal.jsonl").open("ab") as f:
            f.write(b"{")
        with self.assertRaisesRegex(ValueError, "Torn journal line"):
            run_phase(torn, "P2", bindings, setup_forbidden)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "worker":
        child(Path(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
