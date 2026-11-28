"""Isolated three-arm AMP update and one-step checkpoint replay."""

import argparse
import gc
import json
from pathlib import Path
import warnings
from unittest.mock import patch

from .amp_gate import Budget, GIB, Permit, SHORT_RESTORE_LIMITS, case_profile, memory_evidence
from .amp_lambda import _append, _disk_bound
from .common import digest, require, sha256, write_json_exclusive
from .engineering3080 import checked_commit
from .lambda_profile import SMOKE_MANIFEST_SHA, calibration_profile
from .protocol import ARMS, validate_protocol
from .storage_journal import fsync_directory
from .storage_policy import load_storage_profile

PACKETS = (2064, 2071, 2079)
CANDIDATE = 10.198122024536133
STATUS = "AMP_SHORT_RESTORE_PASS_PENDING_REVIEW"
CONTENT = ("state", "ema", "optimizer", "scheduler", "scaler", "rng", "backend", "position", "sampler",
           "training_modes", "optimizer_names", "counters", "head_active_updates", "extra")


def short_profile(repo):
    smoke = case_profile(repo)
    cal = calibration_profile(repo)
    cases = {c["step"]: c for c in smoke["cases"]}
    return {"schema": "EXP18_TRAIN_ONLY_AMP_SHORT_RESTORE_V1", "authorization": "NOT_GRANTED",
            "train_manifest_sha256": SMOKE_MANIFEST_SHA, "amp_profile_sha256": digest(smoke),
            "lambda_profile_sha256": digest(cal), "candidate_lambda": CANDIDATE, "lambda_state": None,
            "formal_training_authorized": False, "horizon": 200, "seed": 42, "arms": list(ARMS),
            "steps": [cases[step] for step in PACKETS], "restore_after": 2, "replay": [3],
            "limits": SHORT_RESTORE_LIMITS.copy(), "memory_margin_bytes": GIB, "max_output_bytes": 8 * GIB,
            "precision": cal["amp"]}


def fingerprints(record):
    from .checkpoint import state_hash

    result = {k: state_hash(record[k]) for k in CONTENT}
    result["bn"] = state_hash({k: v for k, v in record["state"].items()
                              if k.endswith(("running_mean", "running_var", "num_batches_tracked"))})
    result["full"] = state_hash(record)
    return result


class ShortArm:
    def __init__(self, trainer, arm, protocol, profile, bindings, permit, budget):
        from .optimizer import HeadAwareEMA

        self.trainer, self.arm, self.protocol, self.profile = trainer, arm, protocol, profile
        self.model, self.optimizer, self.scheduler, self.scaler = (
            trainer.model, trainer.optimizer, trainer.scheduler, trainer.scaler)
        self.ema = trainer.ema = HeadAwareEMA(trainer.ema)
        self.bindings, self.permit, self.budget = bindings, permit, budget
        self.step, self.head_updates = 0, 0
        self.check_phase = None
        require(not self.optimizer.state and self.ema.updates == 0 and self.scheduler.last_epoch == -1,
                "Short probe did not start from fresh native state")
        self.trainer.epoch = 0
        self.trainer._model_train()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.scheduler.step()

    def before_batch(self, step):
        from .schedule import point

        require(self.step + 1 == step and self.scheduler.last_epoch == 0, "Short probe cursor or scheduler differs")
        schedule = point(step, self.profile["horizon"])
        groups = self.optimizer.param_groups
        require([g["param_group"] for g in groups] == ["weight", "bn", "bias"], "AdamW groups differ")
        for g, lr, decay in zip(groups, schedule["lr"], schedule["weight_decay"], strict=True):
            require(list(g["betas"]) == schedule["betas"] and g["weight_decay"] == decay
                    and g["eps"] == 1e-8, "AdamW recipe differs")
            g["lr"] = lr

    def forward_batch(self, packet, step):
        import torch
        from .bn import buffer_snapshot
        from .native_adapter import native_joint_forward

        spec = self.profile["steps"][step-1]
        require(packet["source_record_sha256"] == spec["record_sha256"] and packet["native"]["step"] == spec["step"],
                "Short probe packet identity differs")
        before = buffer_snapshot(self.model)
        coefficient = self.profile["candidate_lambda"] if self.arm != "j1" else 1.
        result = native_joint_forward(self.trainer, packet["prepared"], self.arm, coefficient, budget=self.budget,
                                      after_traversal=self.check_phase)
        after = buffer_snapshot(self.model)
        require(result.matching_sha256 == spec["matching_sha256"]
                and result.head_active == (self.arm != "j1" and spec["S"] > 0)
                and before.keys() == after.keys() and all(
                    int(v["num_batches_tracked"] - before[k]["num_batches_tracked"]) == 1
                    and torch.isfinite(v["running_mean"]).all().item() and torch.isfinite(v["running_var"]).all().item()
                    for k, v in after.items()), "Short probe matching/BN identity or finite check differs")
        return result

    def _cursor(self):
        return {"epoch": 0, "next_batch": self.step, "source_steps": list(PACKETS),
                "next_source_step": PACKETS[self.step] if self.step < len(PACKETS) else None}

    def capture(self, *, journal_prefix=None):
        from .checkpoint import COLD_PROBE_KIND, PROBE_KIND, capture_training_state

        extra = {"purpose": self.permit.stage, "last_source_step": PACKETS[self.step-1] if self.step else None}
        if journal_prefix is not None:
            extra["journal_prefix"] = journal_prefix
        kind = COLD_PROBE_KIND if self.permit.stage == "v2_cold_restore" else PROBE_KIND
        return capture_training_state(self.model, self.optimizer, self.scheduler, self.ema, bindings=self.bindings,
            position={"global_update": self.step, "epoch": 0, "batch_position": self.step}, sampler_state=self._cursor(),
            head_active_updates=self.head_updates, scaler=self.scaler, counters={"optimizer_attempts": self.step, "amp_skips": 0},
            extra=extra, model_origin=kind, engineering=self.permit)

    def restore(self, record):
        from .checkpoint import restore_training_state

        result = restore_training_state(self.model, self.optimizer, self.scheduler, self.ema, record,
                                       bindings=self.bindings, scaler=self.scaler, engineering=self.permit)
        self.step, self.head_updates = result["position"]["global_update"], result["head_active_updates"]
        require(result["sampler"] == self._cursor(), "Restored short-probe packet cursor differs")

    def head_fingerprint(self):
        from .checkpoint import _tree, state_hash

        p = getattr(self.model, "state_head", None)
        if p is None:
            return None
        return state_hash(_tree((p.weight, self.ema.ema.state_head.weight, self.optimizer.state.get(p.weight),
                                 self.ema.head_active_updates), native=True))

    def apply(self, packet, step, pulse):
        from .execution import joint_optimizer_update

        head_before = self.head_fingerprint()
        scale_before = self.scaler.get_scale()
        self.check_phase = pulse
        row = joint_optimizer_update(self, packet, step, clip=self.protocol["train"]["clip_global_norm"],
                                     head_active_updates=self.head_updates, require_components=True,
                                     budget=self.budget, check_phase=pulse)
        self.step, self.head_updates = step, row["head_active_updates"]
        head_after = self.head_fingerprint()
        if not row["head_active"]:
            require(head_before == head_after, "Empty batch changed master head, EMA head or AdamW head slot")
        return {**row, "source_step": PACKETS[step-1], "input_record_sha256": packet["source_record_sha256"],
                "lr": [g["lr"] for g in self.optimizer.param_groups], "scale_before": scale_before,
                "scale_after": self.scaler.get_scale(), "head_before": head_before, "head_after": head_after}


def compare_restore(expected, actual, reference_row=None, replay_row=None):
    hashes = [k for k in expected if expected[k] != actual.get(k)]
    update = [] if reference_row is None else [k for k in reference_row if reference_row[k] != replay_row.get(k)]
    return {"match": not hashes and not update and expected.keys() == actual.keys(),
            "different_state_domains": hashes, "different_update_fields": update}


def run(permit, profile, smoke_profile, protocol):
    require(isinstance(permit, Permit) and permit.stage == "short_restore"
            and permit.document["profile_sha256"] == digest(profile), "Independent short recovery permission required")
    from .fp32_j1_diagnostic import configure_j1_workspace, j1_setup_metadata
    validate_protocol(protocol)
    root = permit.output
    configure_j1_workspace(root)
    import torch
    from .amp_packets import SealedPackets
    from .amp_smoke import Samples, isolated_io, resource_preflight
    from .checkpoint import ImmutableCheckpointStore
    from .native_adapter import INITIAL_NATIVE, INITIAL_PROJECTION, RetainedRunLease, _legacy_state_hash, native_trainer_factory
    from .model import native_state_dict

    activity = {"arm": None, "pass": "setup", "logical_step": 0}
    results = {}

    def reserve(name, ordinal):
        _append(root / "attempts.jsonl", {"operation": name, "ordinal": ordinal, **activity, "approval_sha256": permit.sha256})

    budget = Budget(profile["limits"], reserve=reserve)
    with RetainedRunLease(root / "run.lock", {"approval_sha256": permit.sha256}, create=True) as lease:
        try:
            baseline = resource_preflight(permit.document["gpu_uuid"])
            require(baseline["name"] == "NVIDIA GeForce RTX 3080 Ti" and baseline["total"] == 12 * GIB,
                    "Short probe GPU differs from the frozen topology")
            train = permit.document["train_packets"]
            scoped = SealedPackets(train["path"], train["sha256"], smoke_profile, steps=PACKETS)
            config, context = j1_setup_metadata(root)

            def memory(samples, phase):
                torch.cuda.synchronize()
                samples._sample()
                m = memory_evidence(total=baseline["total"], free_before=baseline["free"],
                                    sampled_minimum_free=min(samples.values), peak_allocated=torch.cuda.max_memory_allocated(),
                                    peak_reserved=torch.cuda.max_memory_reserved(), margin=profile["memory_margin_bytes"])
                _append(root / "memory.jsonl", {**activity, "phase": phase, **m})
                require(m["passes"], "Short probe crossed 1 GiB memory margin")

            def save(record, store):
                _disk_bound(root, profile["max_output_bytes"])
                receipt = store.save(record)
                fsync_directory(store.directory)
                _disk_bound(root, profile["max_output_bytes"])
                return {**receipt, "directory": str(store.directory.relative_to(root))}

            with isolated_io(root):
                packets = {}
                for step in PACKETS:
                    budget.take("prepared_packet_load")
                    packets[step] = scoped.load(step)
                require(not torch.cuda.is_initialized(), "Short probe initialized CUDA before its call reservation")
                budget.take("cuda_init")
                torch.cuda.init()
                from ultralytics.utils.tal import TaskAlignedAssigner
                tal_forward = TaskAlignedAssigner._forward

                def tal_cuda_only(assigner, *args):
                    require(args[0].device.type == "cuda", "Native TAL attempted CPU fallback after GPU failure")
                    return tal_forward(assigner, *args)

                head_seed = None
                for arm in ARMS:
                    activity.update(arm=arm, **{"pass": "setup"}, logical_step=0)
                    torch.cuda.reset_peak_memory_stats()
                    with Samples(baseline["uuid"]) as samples:
                        trainer = native_trainer_factory(context, config, protocol, root / arm, arm,
                                                         lease=lease, engineering=permit, budget=budget)
                        precision = profile["precision"]
                        require(trainer.amp and torch.get_autocast_dtype("cuda") == torch.float16
                                and torch.backends.cuda.matmul.allow_tf32 == precision["matmul_tf32"]
                                and torch.backends.cudnn.allow_tf32 == precision["cudnn_tf32"]
                                and trainer.scaler.get_scale() == precision["scale"], "Short probe AMP controls differ")
                        model = trainer.model
                        projection = {k: p for k, p in model.named_parameters() if k.startswith("region_projection.")}
                        require(_legacy_state_hash(native_state_dict(model)) == INITIAL_NATIVE
                                and _legacy_state_hash(projection) == INITIAL_PROJECTION,
                                "Short probe native or projection initialization differs")
                        if arm != "j1":
                            sha = _legacy_state_hash({"state_head.weight": model.state_head.weight})
                            require(head_seed is None or head_seed == sha, "Auxiliary head initializations differ")
                            head_seed = sha
                        bindings = {"purpose": "short_restore", "engineering_approval_sha256": permit.sha256, "arm": arm,
                                    "code_sha256": digest(permit.document["code_commit"]), "protocol_sha256": digest(protocol),
                                    "matching_sha256": digest([c["matching_sha256"] for c in profile["steps"]]),
                                    "train_manifest_sha256": train["sha256"], "temporary_candidate": CANDIDATE if arm != "j1" else None}
                        execution = ShortArm(trainer, arm, protocol, profile, bindings, permit, budget)
                        baseline_store = ImmutableCheckpointStore(root / arm / "continuous", bindings, create=True,
                                                                   engineering=permit, budget=budget)
                        replay_store = ImmutableCheckpointStore(root / arm / "replayed", bindings, create=True,
                                                                 engineering=permit, budget=budget)
                        memory(samples, "setup")
                    memory(samples, "setup_end")
                    activity["pass"] = "continuous"
                    checkpoints = [save(execution.capture(), baseline_store)]
                    states, observations = {}, {}

                    def update(step, segment):
                        activity.update(logical_step=step, **{"pass": segment})
                        torch.cuda.reset_peak_memory_stats()
                        with (Samples(baseline["uuid"]) as probes,
                              patch.object(TaskAlignedAssigner, "_forward", tal_cuda_only)):
                            row = execution.apply(packets[PACKETS[step-1]], step, lambda phase: memory(probes, phase))
                            record = execution.capture()
                            memory(probes, "capture")
                        memory(probes, "end")
                        write_json_exclusive(root / arm / f"{segment}_{step}.json", row)
                        return row, record

                    for step in (1, 2, 3):
                        row, record = update(step, "continuous")
                        observations[step], states[step] = row, fingerprints(record)
                        checkpoints.append(save(record, baseline_store))
                        del record
                    activity.update(logical_step=2, **{"pass": "restore"})
                    # The directory is a reporting field, not part of the store's own receipt.
                    torch.cuda.reset_peak_memory_stats()
                    with Samples(baseline["uuid"]) as probes:
                        recovered = baseline_store.load({k: v for k, v in checkpoints[2].items() if k != "directory"})
                        execution.restore(recovered)
                        received = fingerprints(execution.capture())
                        memory(probes, "restore")
                    memory(probes, "restore_end")
                    restoration = compare_restore(states[2], received)
                    write_json_exclusive(root / arm / "restore.json", {"comparison": restoration, "expected": states[2],
                                                                        "observed": received, "anchor": checkpoints[2]})
                    require(restoration["match"], "Short checkpoint restoration state differs")
                    del recovered
                    replay, record = update(3, "replayed")
                    after = fingerprints(record)
                    outcome = compare_restore(states[3], after, observations[3], replay)
                    write_json_exclusive(root / arm / "comparison.json", {"comparison": outcome, "expected": states[3],
                                                                          "observed": after, "restore": restoration})
                    require(outcome["match"], "Short checkpoint replay result differs")
                    checkpoint = save(record, replay_store)
                    results[arm] = {"restored_at": 2, "compared_at": 3, "restore": restoration, "replay": outcome,
                                    "head_updates": execution.head_updates, "continuous": checkpoints,
                                    "replayed": checkpoint, "final_fingerprint": after}
                    del record, model, projection, execution, trainer, baseline_store, replay_store
                    gc.collect()
                    torch.cuda.empty_cache()
            counts = {k: budget.counts[k] for k in profile["limits"]}
            require(counts == profile["limits"], "Short recovery call budget did not match its frozen schedule")
            report = {"status": STATUS, "approval_sha256": permit.sha256, "profile_sha256": digest(profile),
                      "code_commit": permit.document["code_commit"], "counts": counts, "arms": results,
                      "candidate_lambda": CANDIDATE, "lambda_state": None, "formal_training_authorized": False}
            write_json_exclusive(root / "short_result.json", report)
            fsync_directory(root)
            return report
        except BaseException as exc:
            write_json_exclusive(root / "hold.json", {"status": "AMP_SHORT_RESTORE_HOLD", "activity": activity,
                "reason": str(exc), "completed_arms": list(results), "counts": {k: budget.counts[k] for k in profile["limits"]},
                "approval_sha256": permit.sha256, "profile_sha256": digest(profile), "lambda_state": None,
                "formal_training_authorized": False})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("describe", "run"))
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--approval-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    profile = short_profile(repo)
    if args.operation == "describe":
        print(json.dumps({**profile, "profile_sha256": digest(profile)}, sort_keys=True, indent=2))
        return 0
    require(args.approval and args.approval_sha256 and args.output, "Independent short recovery permission required")
    permit = Permit(args.approval, args.approval_sha256, stage="short_restore", profile=profile,
                    code=checked_commit(repo), output=args.output)
    _, protocol = load_storage_profile(repo / "configs/exp18/runtime_storage_v2_h200.json", repo)
    result = run(permit, profile, case_profile(repo), protocol)
    print(json.dumps({"status": result["status"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
