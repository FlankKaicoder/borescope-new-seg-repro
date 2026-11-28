"""EXP18 H200 native V2 runtime. Describe is model-free; execution needs independent authority."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from .common import digest, require, sha256, write_json_exclusive
from .formal_preflight import FOLDER, RUN_ROOT, read_json, sources, verify
from .guards import TrainOnlyGuard
from .protocol import ARMS, make_protocol
from .storage_journal import attempt_id, fsync_directory, lease
from .storage_policy import MAX_REPLAY_UPDATES, policy

GIB = 1024**3
MIB = 1024**2
FROZEN_LOCK = "8e0b1d68f14539e37bd5db008bf380c8aacadf1b1e8d93de6fd179004c855137"
APPROVAL_SCHEMA = "EXP18_FORMAL_V2_EXECUTION_APPROVAL_V1"
VAL_OUTPUT = "summary_metrics_only"


def collect_plan(repo):
    repo = Path(repo).resolve(strict=True)
    require(sha256(repo / FOLDER / "SHA_BINDINGS.json") == FROZEN_LOCK, "Frozen H200 configuration identity differs")
    verified = verify(repo)
    require(verified["formal_training_authorized"] is False, "Frozen H200 base unexpectedly grants execution")
    shared = read_json(repo / FOLDER / "protocol.json")
    shared["VAL"]["prediction_dump"] = VAL_OUTPUT
    shared["VAL"].pop("same_pass_writer")
    arms = {arm: read_json(repo / FOLDER / (arm + ".json")) for arm in ARMS}
    require(shared["arm_order"] == list(ARMS) and shared["arms_serial"], "H200 sequence differs")
    return shared, arms


def sizing_for():
    caps = {"checkpoint_bytes": 64 * MIB, "epoch_bytes": 1638 * MIB, "weight_bytes": 32 * MIB}
    summary = 480 * 64 * 1024
    journal, diagnostics, temporary = 448 * MIB, 32 * MIB, GIB
    work = (16 * caps["checkpoint_bytes"] + 7 * caps["epoch_bytes"] + 13 * caps["weight_bytes"]
            + summary + journal + diagnostics + temporary)
    reserve = max(8 * GIB, (work + 4) // 5)
    return {**caps, "val_summary_bytes": summary, "journal_bytes": journal, "diagnostics_bytes": diagnostics,
            "logs_and_temporary_bytes": temporary, "workspace_payload_bytes": work, "workspace_reserve": reserve,
            "required_bytes": work + reserve}


def available(path):
    stats = os.statvfs(path)
    return stats.f_bavail * stats.f_frsize


def evaluator_sha256(shared, implementation_sha256):
    return digest({"VAL": shared["VAL"], "implementation_source_sha256": implementation_sha256})


class FormalV2Protocol(dict):
    def __init__(self, values, authority):
        super().__init__(values)
        self.authority = authority

    def __deepcopy__(self, memo):
        return type(self)(deepcopy(dict(self), memo), self.authority)


def require_formal_protocol(operation, protocol):
    require(type(protocol) is FormalV2Protocol and type(protocol.authority) is FormalAuthority
            and protocol.authority.validated, "Independent formal V2 execution authority required")
    require(operation in ("train", "evaluate", "export")
            and protocol["arm"] in ARMS and dict(protocol) == protocol.authority.protocol_values(protocol["arm"]),
            "Formal V2 operation or immutable scientific fields differ")


class FormalAuthority:
    def __init__(self, repo, path, expected_sha):
        require(path is not None and isinstance(expected_sha, str) and re.fullmatch(r"[a-f0-9]{64}", expected_sha),
                "Independent formal V2 execution approval is required")
        self.repo = Path(repo).resolve(strict=True)
        self.path, self.sha = Path(path).absolute(), expected_sha
        split_parts = {"val", "validation", "test", "test_split", "testing_split"}
        require(not any(p.casefold() in split_parts for p in self.path.parts), "Formal approval cannot be in a held-out path")
        require(self.path.resolve(strict=True) == self.path and sha256(self.path) == expected_sha,
                "Formal execution approval SHA differs")
        doc = read_json(self.path)
        require(doc.get("schema") == APPROVAL_SCHEMA and doc.get("decision") == "APPROVED_FORMAL_H200_V2"
                and doc.get("formal_training_authorized") is True and doc.get("formal_val_authorized") is True
                and doc.get("test_authorized") is False and doc.get("frozen_bindings_sha256") == FROZEN_LOCK
                and doc.get("arm_order") == list(ARMS) and doc.get("run_root") == str(RUN_ROOT)
                and doc.get("max_effective_updates_per_arm") == 4200 and doc.get("max_val_passes_total") == 480
                and isinstance(doc.get("execution_id"), str) and re.fullmatch(r"[a-f0-9]{32}", doc["execution_id"]),
                "Formal training/VAL scope differs from independent approval")
        from .engineering3080 import checked_commit
        require(doc.get("code_commit") == checked_commit(self.repo)
                and doc.get("implementation_source_sha256") == sources(self.repo)["manifest_sha256"],
                "Authorized formal implementation SHA differs")
        self.shared, self.arms = collect_plan(self.repo)
        self.document = doc
        self.origin_document, self.origin_sha = doc, self.sha
        self.continuation = doc.get("continuation")
        if self.continuation is not None:
            record = self.continuation
            require(record["arm"] == "j1" and 0 < record["checkpoint_step"] < record["executed_step"],
                    "Formal continuation anchor differs")
            original = Path(record["origin_approval"])
            require(original.is_absolute() and original.resolve(strict=True) == original
                    and sha256(original) == record["origin_approval_sha256"],
                    "Original formal approval SHA differs")
            origin = read_json(original)
            runtime_changes = {"code_commit", "implementation_source_sha256", "issued_utc", "authorization_source", "continuation"}
            require("continuation" not in origin and
                    {key: value for key, value in origin.items() if key not in runtime_changes} ==
                    {key: value for key, value in doc.items() if key not in runtime_changes},
                    "Formal continuation changed the original authorization scope")
            self.origin_document, self.origin_sha = origin, record["origin_approval_sha256"]
        self.root = Path(RUN_ROOT)
        parent = self.root.parent
        require(parent.resolve(strict=True) == parent and self.root.resolve() == self.root,
                "Formal workspace is missing or aliased")
        self.sizing = sizing_for()
        require(doc.get("sizing_sha256") == digest(self.sizing), "Approved formal capacity differs")
        self.workspace_reserve = self.sizing["workspace_reserve"]
        runtime = doc.get("runtime", {})
        require(runtime.get("gpu") == "NVIDIA GeForce RTX 3080 Ti" and runtime.get("cuda_devices") == 1
                and runtime.get("torch") == "2.8.0+cu128" and runtime.get("cuda") == "12.8"
                and runtime.get("ultralytics") == "8.4.117" and set(runtime) ==
                {"gpu", "cuda_devices", "torch", "torchvision", "cuda", "ultralytics", "python"},
                "Formal framework or GPU environment differs")
        self.validated = True

    def check_capacity(self, *, fresh):
        required = self.sizing["required_bytes"] if fresh else self.workspace_reserve
        require(available(self.root.parent) >= required, "Project storage capacity is insufficient")

    def check_workspace_headroom(self, bytes_needed):
        free = available(self.root.parent)
        require(free >= self.workspace_reserve + bytes_needed, "V2 workspace reserve reached")
        return free

    def protocol_values(self, arm):
        frozen = self.arms[arm]
        base = make_protocol(200)
        base.update(phase="EXP18_FORMAL", formal_training_authorized=True, arm=arm, lambda_state=frozen["lambda_state"])
        base["future_validation"]["prediction_dump"] = VAL_OUTPUT
        base["budgets"] = {"effective_optimizer_updates": 4200, "VAL_passes": 160, "TEST_accesses": 0}
        base["storage"] = {**policy(200), "formal_storage_gate": "PASS",
                           "native_replay_updates_authorized": MAX_REPLAY_UPDATES}
        return base

    def protocol(self, arm):
        return FormalV2Protocol(self.protocol_values(arm), self)

    @property
    def active_evaluator_sha256(self):
        return evaluator_sha256(self.shared, self.document["implementation_source_sha256"])

    def bindings(self, arm):
        historical = self.continuation is not None and arm == self.continuation["arm"]
        document, approval_sha = (self.origin_document, self.origin_sha) if historical else (self.document, self.sha)
        code_sha = document["implementation_source_sha256"]
        return {"execution_id": document["execution_id"], "arm_id": arm, "approval_sha256": approval_sha,
                "code_sha256": code_sha,
                "protocol_sha256": self.arms[arm]["shared_protocol_sha256"],
                "matching_sha256": self.shared["data"]["sealed_matching_activity_sha256"],
                "data_sha256": self.shared["data"]["release_manifest_sha256"],
                "replay_summary_sha256": self.shared["data"]["runtime_replay_summary_sha256"],
                "evaluator_sha256": evaluator_sha256(self.shared, code_sha)}

    def work(self, arm):
        return Path(self.arms[arm]["output"])

    def native_config(self):
        from .data import load_runtime_config
        cfg = load_runtime_config()
        data = self.shared["data"]
        cfg.update(weight=self.shared["initialization"]["checkpoint"], replay_summary=data["runtime_replay_summary"],
                   replay_summary_sha256=data["runtime_replay_summary_sha256"],
                   replay_epochs_root=data["runtime_replay_epochs_root"],
                   runtime=self.document["runtime"],
                   framework_sources_sha256=self.shared["VAL"]["framework_source_sha256"],
                   resources={"recovery_bytes": self.sizing["checkpoint_bytes"], "reserve_bytes": self.workspace_reserve})
        return cfg

    def child_argv(self, action, *arguments):
        return [sys.executable, "-B", "-u", "-m", "tools.exp18.formal_v2", action, *map(str, arguments),
                "--approval", str(self.path), "--approval-sha256", self.sha]

    def worker_argv(self, spec):
        return self.child_argv("cache-worker", spec)


class FormalIOGuard(TrainOnlyGuard):
    """Grant read-only access to the authorized VAL copy only inside its callback."""

    def __init__(self, authority, arm, *, scratch=None):
        frozen = authority.shared["VAL"]["val_metadata"]
        self.val_root = Path(frozen["val_config"]["path"]).resolve()
        self.work = authority.work(arm)
        self.val_active = False
        outputs = (self.work,)
        if scratch is not None:
            require(scratch.parent == authority.root,
                    "Native environment escaped its arm scratch scope")
            outputs = (*outputs, scratch)
        super().__init__(outputs, raw_roots=("/root/autodl-tmp/损伤训练数据集",))

    @contextmanager
    def io(self):
        sys.addaudithook(self._audit)
        self.active = True
        try:
            yield
        finally:
            self.active = False

    @contextmanager
    def val_reads(self):
        require(not self.val_active, "Nested formal VAL scope")
        self.val_active = True
        try:
            yield
        finally:
            self.val_active = False

    def check_read(self, value):
        if self.val_active and isinstance(value, (str, bytes, os.PathLike)):
            if Path(os.fsdecode(value)).resolve().is_relative_to(self.val_root):
                from .guards import CPUExecutionGuard
                return CPUExecutionGuard.check_read(self, value)
        return super().check_read(value)

    def retire(self, path, expected_sha):
        path = Path(path)
        require(path.is_relative_to(self.work) and path.resolve(strict=True) == path
                and self._v2_retirement is None and path.stat().st_nlink == 1 and sha256(path) == expected_sha,
                "Retirement escaped verified native V2 ownership")
        ancestry = path.relative_to(self.work).parts
        name = path.name
        checkpoint = re.fullmatch(r"update_(\d{6})_r0\.pt", name)
        eligible = ((len(ancestry) == 3 and ancestry[0] == "checkpoints" and checkpoint
                     and int(checkpoint[1]) % 105 == 0 and int(checkpoint[1]) not in (0, 2100, 4200))
                    or (len(ancestry) == 3 and ancestry[0] == "epoch_cache" and re.fullmatch(r"batch_\d{3}\.packet", name))
                    or (len(ancestry) == 2 and ancestry[0] == "artifacts" and re.fullmatch(r"best_weights_\d{4}_(master|ema)\.pt", name)))
        require(eligible, "Native V2 retirement is not an owned rolling payload")
        self._v2_retirement = path
        try:
            path.unlink()
        finally:
            self._v2_retirement = None
        fsync_directory(path.parent)

    def retire_receipt(self, directory, receipt):
        from .storage_v2 import verify_receipt
        self.retire(verify_receipt(directory, receipt), receipt["sha256"])


def assert_owner(root, authority, *, create):
    path = root / "V2_OWNER.json"
    value = {"approval_sha256": authority.origin_sha, "execution_id": authority.origin_document["execution_id"],
             "runtime_source_sha256": authority.origin_document["implementation_source_sha256"]}
    if create:
        write_json_exclusive(path, value)
        fsync_directory(root)
        fsync_directory(root.parent)
    else:
        require(path.is_file() and not path.is_symlink() and read_json(path) == value, "Formal V2 root ownership differs")


def prepare_worker(authority, spec):
    from .native_adapter import _prepare_epoch
    spec = spec.absolute()
    require(spec.name == "spec.json" and spec.parent.parent in {authority.work(arm) / "epoch_cache" for arm in ARMS}
            and re.fullmatch(r"\d{6}_[a-f0-9]{32}", spec.parent.name)
            and spec.resolve(strict=True) == spec, "Native CPU builder escaped its generation")
    data = read_json(spec)
    arm, epoch = data["arm"], data["epoch"]
    require(arm in ARMS and type(epoch) is int and 0 <= epoch < 200 and data["bindings"] == authority.bindings(arm)
            and spec.parent.parent == authority.work(arm) / "epoch_cache", "Native CPU builder epoch, bindings or arm differs")
    assert_owner(authority.root, authority, create=False)
    authority.check_workspace_headroom(authority.sizing["epoch_bytes"])
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Native packet builder needs a CPU-only subprocess")
    ipc = authority.root / f"ipc_{spec.parent.name[-12:]}"
    guard = FormalIOGuard(authority, arm, scratch=ipc)
    with guard.io():
        _prepare_epoch({"directory": str(spec.parent), "arm": arm, "epoch": epoch, "bindings": data["bindings"],
                        "v2_epoch_bytes": authority.sizing["epoch_bytes"], "config": authority.native_config(), "ipc": ipc,
                        "protocol": authority.protocol(arm)})


def run_arm(authority, arm, *, resume):
    from .formal_v2_cache import NativePacketProvider
    from .formal_v2_outputs import NativeValidation, last_v2
    from .native_adapter import NativeAdapter
    from .native_v2_bridge import NativeV2Bridge, run_native_v2
    from .storage_journal import StorageJournal
    from .storage_v2 import CheckpointRepository, check_recovery

    require(arm in ARMS, "Unknown formal arm")
    assert_owner(authority.root, authority, create=False)
    require(not (authority.root / "HOLD.json").exists(), "Formal V2 HOLD requires review")
    for previous in ARMS[:ARMS.index(arm)]:
        verify_completed_arm(authority, previous)
    authority.check_capacity(fresh=False)
    root, protocol = authority.work(arm), authority.protocol(arm)
    bindings = authority.bindings(arm)
    # Redirect incidental Python and framework output without applying CPU mode.
    scratch = authority.root / f"rt_{ARMS.index(arm)}_{attempt_id()[:8]}"
    guard = FormalIOGuard(authority, arm, scratch=scratch)
    with guard.io():
        from .fp32_j1_diagnostic import configure_j1_workspace
        from .guards import configure_tensor_ipc
        configure_j1_workspace(scratch)
        configure_tensor_ipc(scratch / "tmp")
        config = authority.native_config()
        if resume:
            journal = StorageJournal(root / "journal.jsonl", bindings, protocol["storage"])
            check_recovery(journal, native=True)
            require(not journal.complete, "Completed arm must be verified rather than resumed")
            repository = CheckpointRepository(root / "checkpoints", bindings, create=False, native_protocol=protocol,
                                              max_bytes=authority.sizing["checkpoint_bytes"], retirement=guard.retire)
            repository.scan(journal)
        native = NativeAdapter(config, protocol, bindings, root, arm=arm, v2=True, resume=resume)

        def resources():
            return {"workspace_free_bytes": authority.check_workspace_headroom(authority.sizing["checkpoint_bytes"])}

        try:
            if not resume:
                for part in ("artifacts", "epoch_cache"):
                    (root / part).mkdir()
                fsync_directory(root)
                journal = StorageJournal(root / "journal.jsonl", bindings, protocol["storage"], create=True)
                repository = CheckpointRepository(root / "checkpoints", bindings, create=True, native_protocol=protocol,
                                                  max_bytes=authority.sizing["checkpoint_bytes"], retirement=guard.retire)
            provider = NativePacketProvider(native, authority, guard.retire_receipt)
            val = NativeValidation(protocol, authority.shared["VAL"], scratch, guard)
            outcome = run_native_v2(lambda: NativeV2Bridge(
                native, protocol=protocol, packet_provider=provider, validation=val,
                last_export=partial(last_v2, bindings=bindings, max_bytes=authority.sizing["weight_bytes"]),
                resources=resources, evaluator_sha256=authority.active_evaluator_sha256,
                weight_max_bytes=authority.sizing["weight_bytes"], retirement=guard.retire_receipt),
                protocol, bindings, root, journal, repository, resume=resume)
            require(outcome["updates"] == 4200 and outcome["validation_jobs"] == 160
                    and outcome["permanent_checkpoints"] == [0, 2100, 4200], "Formal H200 endpoint differs")
            endpoint = next(row["fields"] for row in reversed(journal.rows) if row["event"] == "TRAIN_COMPLETE")
            write_json_exclusive(root / "DONE.json", {**outcome, "journal": journal.prefix, "bindings": bindings,
                "E200_VAL": {job: val["artifact"] for (step, job), val in journal.val.items() if step == 4200},
                "best": journal.best[4200], "last": endpoint["endpoints"]})
            fsync_directory(root)
        finally:
            native.close()


def verify_completed_arm(authority, arm):
    from .storage_journal import StorageJournal
    from .storage_v2 import verify_receipt, verify_validation
    root, bindings = authority.work(arm), authority.bindings(arm)
    state = read_json(root / "DONE.json")
    journal = StorageJournal(root / "journal.jsonl", bindings, authority.protocol(arm)["storage"])
    require(state["status"] == "NATIVE_COMPLETE" and state["bindings"] == bindings and state["journal"] == journal.prefix
            and journal.complete and journal.persisted == 4200 and len(journal.val) == 160 and not journal.rolling,
            "Previous arm endpoint/VAL ledger is incomplete")
    final = next(row["fields"] for row in reversed(journal.rows) if row["event"] == "TRAIN_COMPLETE")
    for receipt in final["endpoints"].values():
        verify_receipt(root / "artifacts", receipt)
    for receipt in journal.val.values():
        verify_validation(root / "artifacts", receipt, formal=True)


def release_repaired_hold(authority):
    """Reopen one authorized V2 checkpoint while retaining the original HOLD."""
    from .storage_journal import StorageJournal
    from .storage_v2 import CheckpointRepository, check_recovery, verify_validation

    anchor = authority.continuation
    marker = authority.root / "HOLD.json"
    archived = authority.root / f"HOLD_{anchor['hold_sha256'][:12]}.json"
    if not marker.exists():
        require(sha256(archived) == anchor["hold_sha256"], "Original HOLD evidence is missing or differs")
        return
    require(not archived.exists() and sha256(marker) == anchor["hold_sha256"], "Active HOLD differs from the authorized repair")
    stop = read_json(marker)
    arm = anchor["arm"]
    require(stop["arm"] == arm and stop["execution_id"] == authority.document["execution_id"]
            and stop["reason"] == "VAL_WORKERS_NOT_RELEASED_AFTER_COMPLETED_PASSES"
            and stop["journal_sha256"] == anchor["journal_sha256"], "Original HOLD identity differs")
    work, bindings, protocol = authority.work(arm), authority.bindings(arm), authority.protocol(arm)
    journal_path = work / "journal.jsonl"
    require(sha256(journal_path) == anchor["journal_sha256"], "HOLD journal bytes differ")
    journal = StorageJournal(journal_path, bindings, protocol["storage"])
    check_recovery(journal, native=True)
    require(journal.persisted == stop["J1_committed_update"] == anchor["checkpoint_step"]
            and journal.executed == stop["J1_executed_update"] == anchor["executed_step"]
            and journal.pending_step is None and journal.boundary_evaluation_complete
            and len(journal.val) == stop["validation_commits"]
            and set(journal.tail_steps) == set(range(journal.persisted + 1, journal.executed + 1))
            and journal.checkpoints[journal.persisted]["receipt"]["sha256"] == anchor["checkpoint_sha256"],
            "HOLD checkpoint, completed VAL or replay range differs")
    repository = CheckpointRepository(work / "checkpoints", bindings, create=False, native_protocol=protocol,
                                      max_bytes=authority.sizing["checkpoint_bytes"])
    repository.scan(journal)
    for receipt in journal.val.values():
        verify_validation(work / "artifacts", receipt, formal=True)
    marker.rename(archived)
    fsync_directory(authority.root)


def oom_events():
    path = Path("/sys/fs/cgroup/memory.events")
    return {key: int(n) for key, n in (line.split() for line in path.read_text().splitlines())} if path.is_file() else None


def supervise(authority, *, resume):
    require(os.name == "posix", "Formal runtime requires Linux")
    root = authority.root
    authority.check_capacity(fresh=not resume)
    require(authority.continuation is None or resume, "Formal repair must resume the original run")
    if not resume:
        require(not root.exists(), "Formal root already exists")
        root.mkdir()
    with lease(root, create=not resume):
        assert_owner(root, authority, create=not resume)
        if authority.continuation is not None:
            release_repaired_hold(authority)
        require(not (root / "HOLD.json").exists() and not (root / "FORMAL_COMPLETE.json").exists(),
                "Formal V2 run is held or complete")
        for arm in ARMS:
            work = authority.work(arm)
            if (work / "DONE.json").is_file():
                verify_completed_arm(authority, arm)
                continue
            args = ["--resume"] if resume and work.exists() else []
            before = oom_events()
            log = root / f"worker_{arm}_{attempt_id()}.log"
            with log.open("xb") as stream:
                rc = subprocess.run(authority.child_argv("arm-worker", arm, *args), cwd=authority.repo,
                                    stdout=stream, stderr=subprocess.STDOUT).returncode
                stream.flush()
                os.fsync(stream.fileno())
            if rc != 0:
                after = oom_events()
                interrupted = rc in (-signal.SIGTERM, -signal.SIGKILL) and before is not None and before == after
                path = root / (f"interrupted_{arm}_{attempt_id()}.json" if interrupted else "HOLD.json")
                write_json_exclusive(path, {"arm": arm, "returncode": rc, "log": log.name,
                                            "cgroup_before": before, "cgroup_after": after})
                fsync_directory(root)
                raise RuntimeError("Formal V2 worker stopped. Journal and all artifacts retained")
            verify_completed_arm(authority, arm)
        write_json_exclusive(root / "FORMAL_COMPLETE.json", {"arms": list(ARMS), "updates": 12600, "VAL": 480, "TEST": 0,
                             "reports": {arm: f"{arm}/DONE.json" for arm in ARMS}})
        fsync_directory(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("describe", "train", "arm-worker", "cache-worker"))
    parser.add_argument("target", nargs="?")
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    if args.operation == "describe":
        shared, arms = collect_plan(repo)
        implementation = sources(repo)["manifest_sha256"]
        sizing = sizing_for()
        print(json.dumps({"status": "FORMAL_V2_WIRING_DESCRIBED", "authorization": "NOT_GRANTED", "frozen_lock": FROZEN_LOCK,
                         "arm_order": shared["arm_order"], "lambda_by_arm": {k: v["lambda_state"] for k, v in arms.items()},
                         "code_source_sha256": implementation, "evaluator_sha256": evaluator_sha256(shared, implementation),
                         "run_root": str(RUN_ROOT), "VAL_output": VAL_OUTPUT, "planned_VAL_passes": shared["VAL"]["total_native_passes"],
                         "sizing": sizing, "sizing_sha256": digest(sizing),
                         "formal_claims": 0, "VAL": 0, "TEST": 0}, sort_keys=True, indent=2))
        return 0
    authority = FormalAuthority(repo, args.approval, args.approval_sha256)
    if args.operation == "train":
        require(args.target is None, "Formal train runs the frozen arm sequence")
        supervise(authority, resume=args.resume)
    elif args.operation == "arm-worker":
        run_arm(authority, args.target, resume=args.resume)
    else:
        require(args.target is not None and not args.resume, "Native cache worker requires an exact spec")
        prepare_worker(authority, Path(args.target))
    return 0


if __name__ == "__main__":
    # Use the imported module for both the CLI and the protocol type check.
    from tools.exp18.formal_v2 import main as entry

    raise SystemExit(entry())
