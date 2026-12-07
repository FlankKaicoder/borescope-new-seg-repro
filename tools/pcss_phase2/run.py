"""Run an exclusive real TRAIN smoke, then the five fresh H200 Phase 2 arms."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch
from uuid import uuid4

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory
from tools.pcss_v04 import pilot_run
from .packets import ARMS, Phase2Packets, owned_arm
from .runtime import PRECISION_FILE, PRECISION_SHA, enter_epoch, initialize, train_step

SOURCE = Path(__file__).resolve().parents[2]
PROFILE_FILE = SOURCE / "configs/pcss_phase2/phase2_seed42.json"
EVAL_EPOCHS = tuple(range(5, 201, 5))


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def source_sha256():
    code = sorted(Path(__file__).resolve().parent.glob("*.py"))
    files = [*code, PROFILE_FILE, PRECISION_FILE]
    return digest({path.relative_to(SOURCE).as_posix(): sha256(path) for path in files})


def profile():
    frozen = pilot_run.json_read(PROFILE_FILE)
    require(frozen["arms_serial"] == list(ARMS) and tuple(frozen["val_epochs"]) == EVAL_EPOCHS
            and frozen["val_jobs"] == list(pilot_run.VAL_JOBS) and frozen["test_authorized"] is False
            and frozen["formal_h200_authorized"] is True and frozen["seed"] == 42
            and frozen["effective_updates_per_arm"] == 4200 and frozen["roi_size"] == [16, 16]
            and sha256(PRECISION_FILE) == PRECISION_SHA, "Phase 2 frozen scientific scope differs")
    return frozen


def approved_val(config):
    from tools.exp18.formal_v2 import collect_plan
    from tools.pcss_v04.pilot_val import _frozen_evaluator

    historical = config["historical_exp18_checkout"]
    require(subprocess.check_output(["git", "-C", historical, "rev-parse", "HEAD"], text=True).strip()
            == pilot_run.HISTORICAL_COMMIT
            and not subprocess.check_output(["git", "-C", historical, "status", "--porcelain", "-uno"], text=True),
            "Frozen historical H200 source checkout differs")
    val = collect_plan(historical)[0]["VAL"]
    return val, _frozen_evaluator(val)


def published_config(base, code_commit):
    frozen = profile()
    path = base / "CONFIG.json"
    marker = {"profile": frozen, "code_commit": code_commit, "execution_id": uuid4().hex,
              "source_sha256": source_sha256(), "profile_file_sha256": sha256(PROFILE_FILE)}
    require(len(code_commit) == 40 and all(x in "0123456789abcdef" for x in code_commit),
            "Expected source deployment commit")
    write_json_exclusive(path, marker)
    return marker


def read_config(base):
    path = base / "CONFIG.json"
    marker = pilot_run.json_read(path)
    require(marker["profile"] == profile() and marker["source_sha256"] == source_sha256()
            and marker["profile_file_sha256"] == sha256(PROFILE_FILE), "Run source or approved profile changed")
    return path, marker


def smoke_pass(base, marker):
    root = base / "smoke"
    starts = [pilot_run.json_read(root / arm / "START.json") for arm in ARMS]
    rows_by_arm = {}
    for arm in ARMS:
        owned = root / arm
        receipt = pilot_run.json_read(owned / "DONE.json")
        rows = jsonl(owned / "steps.jsonl")
        require(receipt["effective_updates"] == 21 and len(rows) == 21
                and sha256(owned / "steps.jsonl") == receipt["steps_sha256"],
                "Smoke update set incomplete")
        require(all(row["adamw_calls"] == 1 and row["amp_skips"] == 0 for row in rows),
                "Smoke has a repeated or skipped update")
        rows_by_arm[arm] = rows
    same = ("initial_native_sha256", "initial_projection_sha256", "coco_sha256")
    require(all(all(record[k] == starts[0][k] for k in same) for record in starts), "Fresh smoke models diverged")
    require(starts[0]["initial_decoder_sha256"] is None and
            len({x["initial_decoder_sha256"] for x in starts[1:]}) == 1 and
            starts[3]["initial_decoder_p3_sha256"], "Smoke decoder initialization differs")
    for i, j1 in enumerate(rows_by_arm["c0"]):
        for arm, rows in rows_by_arm.items():
            record = rows[i]
            require(all(record[k] == j1[k] for k in pilot_run.IDENTITY_KEYS), "Smoke identity differs across arms")
            if j1["eligible_class_exposures"] == [0] * 6:
                require(record["decoder_updates"] == (rows[i-1]["decoder_updates"] if i else 0)
                        and not record["active_rois"] and not record["normal_images"], "Empty auxiliary decoder/N advanced")
    for arm in ("c3", "c4"):
        require(any(row["active_rois"] for row in rows_by_arm[arm])
                and any(not row["active_rois"] and row["decoder_updates"] for row in rows_by_arm[arm]),
                "Smoke lacks a real post-active empty pair batch")
    require(all(row["p3_validity"] is not None for row in rows_by_arm["c3"]), "Multiscale geometry smoke missing")
    require(all(row["joint_amp_check"] is not None for row in rows_by_arm["c4"] if row["active_rois"]),
            "Missing C4 real joint update check")
    payload = {"status": "PASS", "config_sha256": sha256(base / "CONFIG.json"),
               "source_sha256": marker["source_sha256"], "val_accesses": 0, "test_accesses": 0,
               "arm_done_sha256": {arm: sha256(root / arm / "DONE.json") for arm in ARMS}}
    write_json_exclusive(base / "SMOKE_PASS.json", payload)


def train_worker(base, mode, arm):
    config_path, marker = read_config(base)
    config = marker["profile"]
    if mode == "formal":
        smoke = pilot_run.json_read(base / "SMOKE_PASS.json")
        require(smoke["status"] == "PASS" and smoke["config_sha256"] == sha256(config_path)
                and smoke["source_sha256"] == marker["source_sha256"],
                "Formal Phase 2 requires the same-source real smoke PASS")
    owned = base / mode / arm
    owned.mkdir(exist_ok=False)
    scratch = pilot_run.set_scratch(owned)
    os.chdir(scratch / "tmp")
    # Source imports and spawned CPU packet workers share the exact deployed tree.
    os.environ["PYTHONPATH"] = str(SOURCE)
    started, clock = pilot_run.now(), time.perf_counter()
    bindings = {"arm_id": arm, "code_commit": marker["code_commit"], "config_sha256": digest(config),
                "execution_id": marker["execution_id"], "source_sha256": marker["source_sha256"],
                "approval_sha256": sha256(config_path), "stage": mode}
    owned_arm(owned, bindings)
    progress = {"arm": arm, "status": "HOLD", "stage": mode, "phase": "INITIALIZE",
                "last_committed_step": 0, "attempted_step": None}

    try:
        import torch
        from ultralytics.utils.tal import TaskAlignedAssigner
        from tools.pcss_v04 import pilot_val
        from tools.pcss_v04.train_packets import _train_index, adapt_prepared

        val, evaluator_identity = approved_val(config)
        guard = pilot_run.PilotIO(owned, val)
        original_tal = TaskAlignedAssigner._forward

        def require_cuda(assigner, scores, *args):
            require(scores.is_cuda, "CUDA OOM: native TAL attempted CPU fallback")
            return original_tal(assigner, scores, *args)

        former = base / mode / "c0" / "steps.jsonl"
        reference = jsonl(former) if arm != "c0" and former.is_file() else []
        with (guard.scope(),
              patch.multiple(pilot_val, ARMS=ARMS, EPOCHS=EVAL_EPOCHS),
              patch.object(TaskAlignedAssigner, "_forward", require_cuda)):
            index = _train_index()
            packets = Phase2Packets(owned, bindings=bindings)
            adapter, identity = initialize(arm, config)
            if arm != "c0" and former.with_name("START.json").is_file():
                control0 = pilot_run.json_read(former.with_name("START.json"))
                require(all(identity[k] == control0[k] for k in
                            ("initial_native_sha256", "initial_projection_sha256", "coco_sha256")),
                        "Fresh native/projection state differs between arms")
            (owned / "checkpoints").mkdir()
            e0 = pilot_run.checkpoint(owned, adapter, bindings, 0, 0)
            write_json_exclusive(owned / "START.json", {"arm": arm, "stage": mode, "started_at": started,
                "code_commit": marker["code_commit"], "config_sha256": digest(config), "bindings": bindings,
                "from_fresh_coco": True, **identity, "e0_checkpoint": e0, "evaluator_sha256": digest(evaluator_identity)})
            evaluator = pilot_val.PilotValidation(output=owned / "val", scratch=owned / "val_runtime",
                      frozen=val, guard=guard, bindings=bindings) if mode == "formal" else None
            best, totals, jobs, saved = {}, [0] * 6, None, e0
            horizon = 200 if mode == "formal" else 1
            with ((owned / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as steps,
                  (owned / "epochs.jsonl").open("x", encoding="utf-8", newline="\n") as epochs):
                for epoch in range(1, horizon + 1):
                    epoch_clock = time.perf_counter()
                    progress["phase"] = "TRAIN_PACKET_IDENTITY"
                    enter_epoch(adapter, epoch)
                    cursor = packets.open_epoch(epoch - 1)
                    for batch_index in range(config["batches_per_epoch"]):
                        step = (epoch - 1) * 21 + batch_index + 1
                        progress.update(phase="TRAIN_PACKET_IDENTITY", attempted_step=step, adamw_calls=0,
                                        proto_cv2=None, dynamic=None)
                        raw = cursor.next_batch()
                        prepared = raw["prepared"]
                        packet = adapt_prepared(prepared, index=index)
                        evidence = packet["evidence"]
                        require(raw["native"]["step"] == step and raw["frozen_exposure_by_class"]["5"] == 0
                                and evidence["native_batch_sha256"] == raw["native"]["augmented_tensors_sha256"]
                                and evidence["matching_sha256"] == raw["matching_sha256"],
                                "Phase 2 sealed TRAIN native, matching or Tip curl identity differs")
                        selected = [raw["frozen_exposure_by_class"][str(k)] for k in (0, 1, 2, 3, 4, 6)]
                        support = None
                        if arm == "c3":
                            from .multiscale import audit_roi_support
                            support = audit_roi_support(prepared, packet, index=index)
                        progress["phase"] = "TRAIN_FORWARD_AND_VJP"
                        row = train_step(adapter, packet, arm, config, step, selected,
                                         previous=reference[step-1] if len(reference) >= step else None,
                                         smoke=mode=="smoke", progress=progress, p3_validity=support)
                        totals = [x+y for x,y in zip(totals, selected, strict=True)]
                        pilot_run.append_row(steps, row)
                        progress["last_committed_step"] = step
                        del raw, packet, prepared
                    summary = {"epoch": epoch, "step": step}
                    if epoch in EVAL_EPOCHS or mode == "smoke":
                        progress["phase"] = "CHECKPOINT"
                        saved = pilot_run.checkpoint(owned, adapter, bindings, epoch, step)
                        summary["checkpoint"] = saved
                    if epoch in EVAL_EPOCHS:
                        progress["phase"] = "VAL_BOUNDARY"
                        validate_at = pilot_run.verify_file(owned, saved)
                        jobs = evaluator.run_epoch(adapter, epoch=epoch, checkpoint_path=validate_at,
                                                   role_state_sha256=saved["role_state_sha256"])
                        require(set(jobs) == set(pilot_run.VAL_JOBS), "Incomplete scheduled VAL")
                        summary["val"] = jobs
                        pilot_run.read_candidate_eval(owned, jobs, saved, epoch, best)
                    summary["seconds"] = time.perf_counter() - epoch_clock
                    pilot_run.append_row(epochs, summary)
                    progress["phase"] = "RELEASE_TEMP_PACKETS"
                    packets.release_committed(cursor, summary)
                    print(f"{arm} {mode} epoch={epoch} update={step} sec={summary['seconds']:.2f}"
                          f" val={'val' in summary} amp_skips=0", flush=True)
            require(guard.cpu.events["blocked_TEST"] == guard.train.events["blocked_TEST"] == 0,
                    "Blocked TEST access attempted")
            if mode == "formal":
                require(step == 4200 and totals == config["frozen_class_exposures"]
                        and jobs and set(best) == {"MASTER", "EMA"}
                        and adapter.ema.head_active_updates == (0 if arm == "c0" else config["frozen_active_aux_steps"]),
                        "Formal Phase 2 endpoint population or clocks differ")
            write_json_exclusive(owned / "DONE.json", {"arm": arm, "stage": mode, "status": "TRAIN_COMPLETE",
                "started_at": started, "finished_at": pilot_run.now(), "seconds": time.perf_counter() - clock,
                "effective_updates": step, "val_passes": 160 if mode == "formal" else 0, "amp_skips": 0, "TEST": 0,
                "steps_sha256": sha256(owned / "steps.jsonl"), "epochs_sha256": sha256(owned / "epochs.jsonl"),
                "frozen_class_exposures": totals, "endpoint": {"checkpoint": saved, "val": jobs, "best": best}})
            fsync_directory(owned)
    except BaseException as exc:
        progress.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(),
                        recorded_at=pilot_run.now())
        write_json_exclusive(owned / "HOLD.json", progress)
        raise


def supervise(base, code_commit, *, smoke_only=False, use_existing_smoke=False):
    marker = read_config(base)[1] if use_existing_smoke else published_config(base, code_commit)
    require(marker["code_commit"] == code_commit, "Launcher code commit differs from the frozen run")
    stages = ["formal"] if use_existing_smoke else (["smoke"] if smoke_only else ["smoke", "formal"])
    if not use_existing_smoke:
        needed = 205 * 64 * 1024**2 + 2 * 1024**3 + 6 * 1024**3
        require(shutil.disk_usage(base).free >= needed, "Storage lacks all scheduled full snapshots plus active replay reserve")
    for mode in stages:
        root = base / mode
        root.mkdir(exist_ok=False)
        status = {}
        for arm in ARMS:
            with (root / f"{arm}.stdout.log").open("xb") as out, (root / f"{arm}.stderr.log").open("xb") as err:
                print(f"{pilot_run.now()} launch {mode} {arm}", flush=True)
                argv = [sys.executable, "-B", "-u", "-m", "tools.pcss_phase2.run",
                        "worker", str(base), mode, arm]
                proc = subprocess.run(argv, cwd=SOURCE, stdout=out, stderr=err, check=False)
                status[arm] = proc.returncode
            if proc.returncode:
                hold_path = root / arm / "HOLD.json"
                hold = pilot_run.json_read(hold_path) if hold_path.is_file() else {}
                print(f"{pilot_run.now()} HOLD {mode} {arm}: {hold.get('error', proc.returncode)}", flush=True)
                # A common dependency failure also affects arms that have not yet started.
                if mode == "smoke" or not hold or hold.get("phase") in ("INITIALIZE", "TRAIN_PACKET_IDENTITY"):
                    break
        write_json_exclusive(base / (mode.upper() + "_EXIT.json"), status)
        require(set(status) == set(ARMS) and all(code == 0 for code in status.values()),
                f"{mode} did not complete all five arms: {status}")
        if mode == "smoke":
            smoke_pass(base, marker)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    parent = commands.add_parser("supervise")
    parent.add_argument("base", type=Path)
    parent.add_argument("commit")
    mode = parent.add_mutually_exclusive_group()
    mode.add_argument("--smoke-only", action="store_true")
    mode.add_argument("--use-existing-smoke", action="store_true")
    child = commands.add_parser("worker")
    child.add_argument("base", type=Path)
    child.add_argument("mode", choices=("smoke", "formal"))
    child.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    require(isinstance(args.base, Path) and args.base.absolute() == base and base == SOURCE.parent,
            "Phase 2 execution must use the source within its independent owned server base")
    if args.cmd == "worker":
        train_worker(base, args.mode, args.arm)
    else:
        supervise(base, args.commit, smoke_only=args.smoke_only, use_existing_smoke=args.use_existing_smoke)
