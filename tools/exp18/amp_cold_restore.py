"""A1-Shuffled cold-process V2 probe. The native entry requires its own permit."""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .amp_gate import Budget, COLD_RESTORE_LIMITS, DISK_RESERVE, ENGINEERING_BYTES, GIB, Permit, case_profile, read_bound_json
from .amp_lambda import _append, _disk_bound
from .amp_short_restore import CANDIDATE, CONTENT, PACKETS, fingerprints, short_profile
from .common import digest, require, sha256, write_json_exclusive
from .storage_journal import StorageJournal, attempt_id, fsync_directory, lease
from .storage_policy import load_storage_profile, policy
from .storage_v2 import CheckpointRepository, check_recovery, publish_checkpoint, restore_checkpoint, verify_receipt

STAGE = "v2_cold_restore"
ARM = "a1_shuffled"
BYTES_PER_CHECKPOINT = 64 * 1024**2
SHORT_VERIFICATION = "f8ce634a5465e2c4d6963dfc9c8eb025ce603abd7918eae5237c210388401130"
PHASES = ("P1", "P2", "P3")
SETUP = dict(cuda_init=1, model=1, COCO_load=1, stride_forward=1, EMA_clone=1)
PHASE_LIMITS = {
    "P1": {**SETUP, "A": 3, "N": 2, "joint_backward": 3, "optimizer_update": 3, "EMA_update": 3,
           "prepared_packet_load": 3, "checkpoint_save": 3, "checkpoint_readback": 3, "interrupt": 1},
    "P2": {**SETUP, "A": 1, "N": 1, "joint_backward": 1, "optimizer_update": 1, "EMA_update": 1,
           "prepared_packet_load": 1, "checkpoint_save": 1, "checkpoint_readback": 1, "checkpoint_restore": 1,
           "interrupt": 1},
    "P3": {**SETUP, "checkpoint_restore": 1, "retire": 1},
}
INTERRUPTS = {"P1": "after_update_3", "P2": "after_checkpoint_commit_3"}
TRAJECTORY = (*[key for key in CONTENT if key != "extra"], "bn")


def profile(repo):
    short = short_profile(repo)
    expected = sum((Counter(row) for row in PHASE_LIMITS.values()), Counter())
    require(expected == +Counter(COLD_RESTORE_LIMITS), "Cold probe totals differ from phase limits")
    return {**short, "schema": "EXP18_V2_COLD_PROBE_V1", "arms": [ARM], "limits": COLD_RESTORE_LIMITS.copy(),
            "phase_limits": PHASE_LIMITS, "interrupts": INTERRUPTS, "short_verification_sha256": SHORT_VERIFICATION,
            "source_short_profile_sha256": digest(short), "max_output_bytes": GIB, "checkpoint_max_bytes": BYTES_PER_CHECKPOINT,
            "min_initial_free_bytes": 9 * GIB, "max_reserved_bytes": 8 * GIB}


def journal_for(root, bindings, *, create=False):
    return StorageJournal(root / "journal.jsonl", bindings, policy(200), create=create, cold_probe=True)


def read_attempts(root):
    path = root / "attempts.jsonl"
    raw = path.read_bytes() if path.exists() else b""
    require(not raw or raw.endswith(b"\n"), "Torn cold probe budget ledger")
    counts = {phase: Counter() for phase in PHASES}
    phase_index = 0
    for line in raw.splitlines():
        row = json.loads(line)
        phase, operation = row["phase"], row["operation"]
        require(phase in PHASES and PHASES.index(phase) >= phase_index, "Cold probe phase ledger is out of order")
        phase_index = PHASES.index(phase)
        counts[phase][operation] += 1
        require(counts[phase][operation] == row["ordinal"] <= PHASE_LIMITS[phase].get(operation, 0),
                "Cold probe ledger exceeds phase reservations")
    return counts


class PhaseBudget(Budget):
    def __init__(self, root, phase):
        super().__init__(COLD_RESTORE_LIMITS)
        self.root, self.phase = root, phase
        counts = read_attempts(root)
        require(all(counts[p] == PHASE_LIMITS[p] for p in PHASES[:PHASES.index(phase)])
                and not any(counts[p] for p in PHASES[PHASES.index(phase):]), "Cold probe phase is ambiguous or already used")
        self.counts.update(sum(counts.values(), Counter()))
        self.local = Counter()

    def take(self, name):
        require(self.local[name] < PHASE_LIMITS[self.phase].get(name, 0), "Operation exceeds phase budget: " + name)
        super().take(name)
        self.local[name] += 1
        _append(self.root / "attempts.jsonl", {"phase": self.phase, "operation": name, "ordinal": self.local[name]})
        fsync_directory(self.root)


def save_json(path, data):
    write_json_exclusive(path, data)
    fsync_directory(path.parent)


def stop_at(root, phase, journal, budget):
    budget.take("interrupt")
    save_json(root / f"{phase}_STOP.json", {"pid": os.getpid(), "point": INTERRUPTS[phase], "prefix": journal.prefix})
    # Only the supervisor can advance past a stop. SIGKILL bypasses all cleanup handlers.
    while True:
        signal.pause()


def validate_phase(journal, phase):
    expected = {"P1": (0, 0, []), "P2": (2, 3, [1, 2]), "P3": (3, 3, [1, 2, 3])}
    check_recovery(journal)
    require(journal.pending_step is None
            and (journal.persisted, journal.executed, journal.rolling) == expected[phase]
            and not journal.retired, "Unexpected cold probe start cursor or slots")
    if phase != "P1":
        require(journal.rows[-1]["event"] == ("UPDATE_EXECUTED" if phase == "P2" else "CHECKPOINT_COMMIT"),
                "Previous interruption missed its registered boundary")


def run_phase(root, phase, bindings, setup, *, engineering=None, retirement=None, interrupt=stop_at):
    """Execute one owned phase. Scan and check the previous boundary before setup."""
    require(not (root / "HOLD.json").exists(), "Cold probe has an existing HOLD")
    with lease(root, create=phase == "P1"):
        journal = journal_for(root, bindings, create=phase == "P1")
        budget = PhaseBudget(root, phase)
        repo = CheckpointRepository(root / "checkpoints", bindings, create=phase == "P1", max_bytes=BYTES_PER_CHECKPOINT,
                                    engineering=engineering, budget=budget, retirement=retirement)
        repo.scan(journal)
        validate_phase(journal, phase)
        with setup(budget) as (adapter, load_packet, pulse, compare_historical):
            def capture(prefix=None):
                record = adapter.capture(journal_prefix=journal.prefix if prefix is None else prefix)
                pulse("capture")
                return record

            def save(record):
                record["extra"]["journal_prefix"] = journal.prefix
                _disk_bound(root, GIB, BYTES_PER_CHECKPOINT)
                publish_checkpoint(repo, journal, record, lambda _event, _step: None)
                _disk_bound(root, GIB)

            if phase == "P1":
                journal.append("RUN_BEGIN", attempt=attempt_id())
                save(capture())
            else:
                def restore(record):
                    expected = fingerprints(record)
                    adapter.restore(record)
                    observed = fingerprints(capture(record["extra"]["journal_prefix"]))
                    save_json(root / f"{phase}_RESTORE.json", {"step": journal.persisted, "expected": expected,
                                                              "observed": observed, "match": expected == observed})
                    require(expected == observed, "Cold-start checkpoint state differs from disk")
                    compare_historical(journal.persisted, None, observed)
                    pulse("restored")
                    return record

                restore_checkpoint(repo, journal, restore)
                if phase == "P3":
                    pulse("before_retire")
                    repo.retire(journal)
                    repo.scan(journal)
                    require(journal.rolling == [2, 3] and journal.retired == {1}, "Cold probe retirement differs")
                    return

            for step in range(journal.executed + 1, 4):
                source = PACKETS[step-1]
                budget.take("prepared_packet_load")
                packet = load_packet(source)
                journal.append("ATTEMPT_BEGIN", step=step, attempt=journal.run_attempt)
                row = adapter.apply(packet, step, pulse)
                record = capture()
                fp = fingerprints(record)
                compare_historical(step, row, fp)
                evidence = {**row, "epoch": 1, "batch_position": step, "arm_id": ARM,
                            "state": {key: fp[key] for key in TRAJECTORY},
                            "checkpoint_anchor_sha256": journal.checkpoints[journal.persisted]["receipt"]["sha256"]}
                replay_sha = digest({k: v for k, v in evidence.items() if k != "checkpoint_anchor_sha256"})
                # Preserve the second observed result even if the Journal rejects replay.
                save_json(root / f"{phase}_STEP_{step}.json", {"evidence": evidence, "replay_sha256": replay_sha})
                journal.append("UPDATE_EXECUTED", step=step, attempt=journal.run_attempt, evidence=evidence, replay_sha256=replay_sha)
                if phase == "P1" and step == 3:
                    interrupt(root, phase, journal, budget)
                    raise RuntimeError("Interruption helper unexpectedly returned")
                save(record)
                if phase == "P2":
                    interrupt(root, phase, journal, budget)
                    raise RuntimeError("Interruption helper unexpectedly returned")


def supervise(root, bindings, worker, *, timeout=180, scope):
    """Own exclusively a single three-process run. Never resume after an unexpected exit."""
    require(os.name == "posix" and root == root.resolve(), "Cold probe requires Linux and an unaliased new output")
    root.mkdir()
    fsync_directory(root.parent)
    save_json(root / "BINDINGS.json", bindings)
    phase = None
    try:
        for phase in PHASES:
            with (root / f"{phase}.log").open("xb", buffering=0) as log:
                child = subprocess.Popen(worker(phase), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                stop = root / f"{phase}_STOP.json"
                deadline = time.monotonic() + timeout
                try:
                    if phase in INTERRUPTS:
                        while not stop.is_file() and child.poll() is None and time.monotonic() < deadline:
                            time.sleep(.025)
                        require(stop.is_file() and child.poll() is None, f"{phase} did not reach its expected stop; see log")
                        # The marker may be newly created. Wait for its entire, fsynced line before killing.
                        while time.monotonic() < deadline:
                            raw = stop.read_bytes()
                            if raw.endswith(b"\n"):
                                break
                            time.sleep(.025)
                        else:
                            raise ValueError("Cold probe stop marker was incomplete")
                        marker = json.loads(raw)
                        require(marker["pid"] == child.pid and marker["point"] == INTERRUPTS[phase]
                                and marker["prefix"] == journal_for(root, bindings).prefix,
                                "Cold probe stop marker identity differs")
                        with stop.open("rb") as marker_stream:
                            os.fsync(marker_stream.fileno())
                        fsync_directory(root)
                        child.kill()
                        code = child.wait(timeout=10)
                        require(code == -signal.SIGKILL, "Cold probe child did not receive the intended SIGKILL")
                    else:
                        code = child.wait(timeout=timeout)
                        require(code == 0, f"{phase} failed; see log")
                finally:
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=10)
                    os.fsync(log.fileno())
            save_json(root / f"{phase}_EXIT.json", {"phase": phase, "pid": child.pid, "returncode": code})
            require(read_attempts(root)[phase] == PHASE_LIMITS[phase], "Cold probe phase did not match its registered calls")
        outcome = audit(root, bindings, scope)
        save_json(root / "RESULT.json", outcome)
        return outcome
    except BaseException as exc:
        if not (root / "HOLD.json").exists():
            hold(root, phase, exc)
        raise


def hold(root, phase, exc):
    journal = root / "journal.jsonl"
    attempts = root / "attempts.jsonl"
    save_json(root / "HOLD.json", {"status": "V2_COLD_RESTORE_HOLD", "phase": phase, "reason": str(exc),
        "journal_sha256": sha256(journal) if journal.is_file() else None,
        "attempts_sha256": sha256(attempts) if attempts.is_file() else None, "lambda_state": None})


def audit(root, bindings, scope):
    journal = journal_for(root, bindings)
    require(journal.persisted == journal.executed == 3 and journal.rolling == [2, 3] and journal.retired == {1},
            "Cold probe final cursor or retention differs")
    require({p.name for p in (root / "checkpoints").iterdir()} ==
            {row["generation"] for row in journal.checkpoints.values()}, "Cold probe checkpoint directories differ")
    for step, spec in journal.checkpoints.items():
        directory, receipt = root / "checkpoints" / spec["generation"], spec["receipt"]
        payload = directory / receipt["file"]
        committed = json.loads(payload.with_suffix(".commit.json").read_bytes())
        owner = json.loads((directory / "owner.json").read_bytes())
        require(committed == receipt and owner["owner_id"] == receipt["owner_id"], "Cold probe checkpoint ownership differs")
        if step in journal.retired:
            require(not os.path.lexists(payload), "Retired cold probe checkpoint still exists")
        else:
            verify_receipt(directory, receipt)
    counts = Counter(r["event"] for r in journal.rows)
    expected_events = {"RUN_BEGIN": 1, "CHECKPOINT_COMMIT": 4, "ATTEMPT_BEGIN": 4, "UPDATE_EXECUTED": 4,
                       "SEGMENT_ABANDONED": 1, "RECOVERY_BEGIN": 2, "RECOVERY_COMPLETE": 2,
                       "RETIRE_BEGIN": 1, "RETIRE_COMMIT": 1}
    require(counts == expected_events and not journal.expected_replay, "Cold probe final event counts differ")
    last = [r["fields"]["replay_sha256"] for r in journal.rows
            if r["event"] == "UPDATE_EXECUTED" and r["fields"]["step"] == 3]
    require(len(last) == 2 and last[0] == last[1], "Cold probe replay fingerprint changed")
    process = [json.loads((root / f"{phase}_EXIT.json").read_bytes()) for phase in PHASES]
    restores = [json.loads((root / f"{phase}_RESTORE.json").read_bytes()) for phase in PHASES[1:]]
    require(len({p["pid"] for p in process}) == 3 and [p["returncode"] for p in process] == [-9, -9, 0]
            and [r["step"] for r in restores] == [2, 3] and all(r["expected"] == r["observed"] for r in restores),
            "Cold probe restored process evidence differs")
    reservations = read_attempts(root)
    require(reservations == PHASE_LIMITS, "Cold probe complete reservation counts differ")
    _disk_bound(root, GIB)
    return {"status": "V2_COLD_RESTORE_CPU_PASS" if scope == "synthetic_cpu" else "V2_COLD_RESTORE_GPU_PASS_PENDING_REVIEW",
            "scope": scope, "lambda_state": None, "formal_training_authorized": False, "events": dict(counts),
            "process": process, "replay_sha256": last[0], "phase_reservations": reservations,
            "journal": journal.prefix, "restored_steps": [2, 3], "rolling": journal.rolling, "retired": sorted(journal.retired),
            "checkpoint_receipts": {str(step): spec["receipt"] for step, spec in journal.checkpoints.items()}}


def check_native_storage(permit):
    entry = permit.document["g0_revision"]
    g0 = read_bound_json(entry["path"], entry["sha256"])
    parent = permit.output.parent.resolve(strict=True)
    fs_path = Path(g0["output_mount"]).resolve(strict=True)
    require(os.uname().nodename == g0["host"] and parent.stat().st_dev == fs_path.stat().st_dev,
            "Cold probe host or filesystem identity differs")
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE,OPTIONS", "-T", parent], text=True, timeout=8).split()
    project = subprocess.check_output(["lsattr", "-p", "-d", parent], text=True, timeout=8).split()
    stats = os.statvfs(parent)
    require(len(fs) == 2 and fs[0] == "xfs" and "prjquota" in fs[1].split(",")
            and int(project[0]) == g0["project_id"]
            and stats.f_bavail * stats.f_frsize >= ENGINEERING_BYTES + DISK_RESERVE
            and stats.f_favail >= g0["output_inode_bound"], "Cold probe XFS capacity or project differs")


def sealed_inputs(permit, repo):
    from .amp_packets import SealedPackets
    p = permit.document["train_packets"]
    return SealedPackets(p["path"], p["sha256"], case_profile(repo), steps=PACKETS)


def historical_reference(permit, p):
    entry = permit.document["short_verification"]
    proof = read_bound_json(entry["path"], entry["sha256"])
    require(proof["profile_sha256"] == p["source_short_profile_sha256"], "Sealed short profile differs")
    root = Path(proof["output"])
    def read(name):
        key = f"{ARM}/{name}.json"
        return read_bound_json(root / key, proof["evidence"][key])
    rows = {step: read(f"continuous_{step}") for step in range(1, 4)}
    states = {2: read("restore")["expected"], 3: read("comparison")["expected"]}

    def compare(step, row, current):
        require(row is None or row == rows[step], "Native update differs from sealed short run")
        if step in states:
            require(all(current[k] == states[step][k] for k in TRAJECTORY),
                    "Native state domains differ from sealed short run")
    return compare


@contextmanager
def native_setup(root, phase, permit, p, protocol, bindings, scoped, compare, budget):
    import torch
    from unittest.mock import patch
    from .amp_gate import memory_evidence
    from .amp_short_restore import ShortArm
    from .amp_smoke import Samples, resource_preflight
    from .fp32_j1_diagnostic import j1_setup_metadata
    from .model import native_state_dict
    from .native_adapter import INITIAL_NATIVE, INITIAL_PROJECTION, RetainedRunLease, _legacy_state_hash, native_trainer_factory

    device = resource_preflight(permit.document["gpu_uuid"])
    require(device["free"] >= p["min_initial_free_bytes"], "Cold probe starts with less than 9 GiB free GPU memory")
    g0_entry = permit.document["g0_revision"]
    g0 = read_bound_json(g0_entry["path"], g0_entry["sha256"])
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=5).strip()
    require(driver == g0["driver"], "Cold probe GPU driver differs from G0")
    config, context = j1_setup_metadata(root)
    require(not torch.cuda.is_initialized(), "Cold probe initialized CUDA before reservation")
    budget.take("cuda_init")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    from ultralytics.utils.tal import TaskAlignedAssigner
    tal = TaskAlignedAssigner._forward

    def cuda_only(assigner, *args):
        require(args[0].device.type == "cuda", "TAL attempted CPU fallback after GPU failure")
        return tal(assigner, *args)

    with (RetainedRunLease(root / "native_setup.lock", bindings, create=phase == "P1") as model_lease,
          Samples(device["uuid"]) as probes, patch.object(TaskAlignedAssigner, "_forward", cuda_only)):
        fsync_directory(root)

        def pulse(where):
            torch.cuda.synchronize()
            probes._sample()
            m = memory_evidence(total=device["total"], free_before=device["free"], sampled_minimum_free=min(probes.values),
                                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                                margin=p["memory_margin_bytes"])
            _append(root / "memory.jsonl", {"phase": phase, "where": where, **m})
            require(m["passes"] and m["peak_reserved"] <= p["max_reserved_bytes"], "Cold probe crossed GPU memory bound")

        trainer = native_trainer_factory(context, config, protocol, root / f"native_{phase}", ARM,
                                         lease=model_lease, engineering=permit, budget=budget)
        model = trainer.model
        projection = {k: item for k, item in model.named_parameters() if k.startswith("region_projection.")}
        controls = p["precision"]
        require(trainer.amp and trainer.scaler.get_scale() == controls["scale"]
                and torch.get_autocast_dtype("cuda") == torch.float16
                and torch.backends.cuda.matmul.allow_tf32 == controls["matmul_tf32"]
                and torch.backends.cudnn.allow_tf32 == controls["cudnn_tf32"]
                and _legacy_state_hash(native_state_dict(model)) == INITIAL_NATIVE
                and _legacy_state_hash(projection) == INITIAL_PROJECTION,
                "Cold probe AMP controls or model identity differ")
        pulse("setup")
        yield ShortArm(trainer, ARM, protocol, p, bindings, permit, budget), scoped.load, pulse, compare
        pulse("end")


def native_worker(root, phase, permit, p, protocol, repo, bindings):
    from .amp_smoke import isolated_io
    from .guards import configure_retained_tempdir
    scoped = sealed_inputs(permit, repo)
    compare = historical_reference(permit, p)
    scratch = root / f"environment_{phase}"
    with isolated_io(root) as guard:
        scratch.mkdir()
        for variable in ("YOLO_CONFIG_DIR", "XDG_CACHE_HOME", "TORCH_HOME", "TMPDIR", "MPLCONFIGDIR"):
            path = scratch / variable.lower()
            path.mkdir()
            os.environ[variable] = str(path)
        configure_retained_tempdir(scratch / "tmpdir")
        os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", CUDA_VISIBLE_DEVICES="0")
        setup = partial(native_setup, root, phase, permit, p, protocol, bindings, scoped, compare)
        try:
            run_phase(root, phase, bindings, setup, engineering=permit,
                      retirement=partial(guard.retire_storage_v2_payload, probe_root=root))
        except BaseException as exc:
            hold(root, phase, exc)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("describe", "run", "worker"))
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=PHASES)
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    p = profile(repo)
    if args.operation == "describe":
        print(json.dumps({**p, "profile_sha256": digest(p)}, sort_keys=True, indent=2))
        return 0
    require(args.approval and args.approval_sha256 and args.output, "Independent cold GPU engineering permission required")
    from .engineering3080 import checked_commit
    permit = Permit(args.approval, args.approval_sha256, stage=STAGE, profile=p, code=checked_commit(repo), output=args.output)
    _, protocol = load_storage_profile(repo / "configs/exp18/runtime_storage_v2_h200.json", repo)
    root = permit.output
    check_native_storage(permit)
    identity = {"purpose": STAGE, "engineering_approval_sha256": permit.sha256, "arm_id": ARM,
                "code_sha256": digest(permit.document["code_commit"]), "protocol_sha256": digest(protocol),
                "matching_sha256": digest([case["matching_sha256"] for case in p["steps"]]),
                "storage_config_sha256": sha256(repo / "configs/exp18/runtime_storage_v2_h200.json"),
                "train_manifest_sha256": p["train_manifest_sha256"], "temporary_candidate": CANDIDATE}
    if args.operation == "worker":
        require(args.phase is not None, "Missing cold probe phase")
        bindings = json.loads((root / "BINDINGS.json").read_bytes())
        require(bindings == {**identity, "execution_id": bindings.get("execution_id")} and bindings["execution_id"],
                "Worker execution identity does not match permit")
        native_worker(root, args.phase, permit, p, protocol, repo, bindings)
        return 0
    require(args.phase is None, "Supervisor cannot accept a worker phase")
    sealed_inputs(permit, repo)
    historical_reference(permit, p)

    def worker(phase):
        return [sys.executable, "-B", "-u", "-m", "tools.exp18.amp_cold_restore", "worker", "--phase", phase,
                "--approval", str(args.approval.resolve()), "--approval-sha256", permit.sha256, "--output", str(root)]

    report = supervise(root, {**identity, "execution_id": attempt_id()}, worker, scope="native")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
