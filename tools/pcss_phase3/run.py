"""Run one authorized Fresh-COCO Phase 3 arm, with its own real TRAIN smoke."""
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
from tools.pcss_phase2 import runtime
from tools.pcss_phase2.run import EVAL_EPOCHS, approved_val, jsonl, profile as phase2_profile
from tools.pcss_v04 import pilot_run

from .packets import ARMS, Phase3Packets, owned_arm

SOURCE = Path(__file__).resolve().parents[2]
PROFILE = SOURCE / "configs/pcss_phase3/phase3_seed42.json"
PHASE2_COMMIT = "d39f6e12d4f3f262efba9440134d6415adbe9d28"
C2 = Path("/root/p2h200_seed42_20261207_r2/formal/c2")
C2_FILES = {
    "START.json": "47cfb4139160bb2ab90f5b081302365208cc91d47ad3f0f0b5fc3d889b0ad33a",
    "DONE.json": "68e8ca2e72977cf3156fc0a68531d7ab7d0433ef1eed1551f4f5aaa8b1af41a3",
    "steps.jsonl": "0698b04674278e1b98a872eb949681e1ba2f237934e8354e8f0c722cc9ab123e",
}


def profile():
    base = phase2_profile()
    control = pilot_run.json_read(PROFILE)
    require(control["phase2_commit"] == PHASE2_COMMIT and control["arms_serial"] == list(ARMS)
            and control["formal_h200_authorized"] is True and control["test_authorized"] is False
            and control["arms"]["j0"] == {"name": "Native YOLO11n-seg", "branch": "native",
                                          "proto_weight": 0, "p3_weight": 0, "dynamic": False}
            and control["arms"]["c5"] == {**base["arms"]["c2"], "name": "PCSS-Shuffled"},
            "Phase 3 scope differs from the authorized matrix")
    return {**base, **control}


def source_sha256():
    files = [PROFILE, runtime.PRECISION_FILE, SOURCE / "configs/pcss_phase2/phase2_seed42.json"]
    files.extend(Path(__file__).parent.glob("*.py"))
    files.extend((SOURCE / "tools/pcss_phase2").glob("*.py"))
    return digest({p.relative_to(SOURCE).as_posix(): sha256(p) for p in sorted(files)})


def read_reference():
    require(all(sha256(C2 / name) == expected for name, expected in C2_FILES.items()),
            "Phase 2 C2 reference SHA256 differs")
    done = pilot_run.json_read(C2 / "DONE.json")
    require(done["status"] == "TRAIN_COMPLETE" and done["effective_updates"] == 4200
            and done["val_passes"] == 160 and done["TEST"] == 0, "Phase 2 reference is incomplete")
    rows = jsonl(C2 / "steps.jsonl")
    require(len(rows) == 4200 and all(r["step"] == i and r["amp_skips"] == 0
            for i, r in enumerate(rows, 1)), "Phase 2 replay reference clock differs")
    return pilot_run.json_read(C2 / "START.json"), rows


def admission(base, arm):
    if arm == "j0":
        return None
    path = base / "C5_ADMISSION.json"
    require(path.is_file(), "C5 requires an independent full-coverage TRAIN fairness receipt")
    receipt = pilot_run.json_read(path)
    require(receipt["status"] == "PASS" and receipt["steps"] == 4200
            and receipt["recipient_polygons"] == 497 and receipt["roi_exposures"] == 22437
            and receipt["active_steps"] == 3901 and receipt["c2_steps_sha256"] == C2_FILES["steps.jsonl"]
            and receipt["population_preserved"] is True and receipt["added_invalid_centers"] == 0
            and receipt["steps_without_fair_assignment"] == 0,
            "C5 TRAIN-only fairness admission has not passed")
    require(sha256(base / "SHUFFLE_REPLAY_PLAN.jsonl") == receipt["replay_plan_sha256"]
            and sha256(base / "SHUFFLE_AUDIT.json") == receipt["audit_sha256"],
            "C5 frozen donor plan or fairness receipt changed")
    return sha256(path)


def make_config(base, arm, commit):
    require(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit), "Expected deployed Git commit")
    if arm == "c5":
        j0 = base.with_name(base.name.removesuffix("_c5")) / "formal/j0/DONE.json"
        finished = pilot_run.json_read(j0)
        require(finished["status"] == "TRAIN_COMPLETE" and finished["effective_updates"] == 4200,
                "C5 follows the finished J0 formal run")
    marker = {"profile": profile(), "arm": arm, "code_commit": commit, "source_sha256": source_sha256(),
              "profile_file_sha256": sha256(PROFILE), "execution_id": uuid4().hex,
              "c2_reference": C2_FILES, "c5_admission_sha256": admission(base, arm)}
    write_json_exclusive(base / "CONFIG.json", marker)
    return marker


def read_config(base, arm):
    path = base / "CONFIG.json"
    marker = pilot_run.json_read(path)
    require(marker["profile"] == profile() and marker["arm"] == arm and marker["source_sha256"] == source_sha256()
            and marker["profile_file_sha256"] == sha256(PROFILE) and marker["c2_reference"] == C2_FILES
            and marker["c5_admission_sha256"] == admission(base, arm), "Phase 3 source or admission changed")
    return path, marker


def native_packet(raw):
    from tools.exp18 import data

    batch = raw["batch"]
    return {"native_batch": batch, "regions": None, "auxiliary": None, "evidence": {
        "native_batch_sha256": data.native_batch_digest(batch),
        "matching_sha256": None, "target_bytes_sha256": None, "normal_replay_sha256": None,
        "replay_trace_sha256": digest([trace.sha256 for trace in batch["j2_replay"]]),
    }}


def update(adapter, packet, arm, config, step, selected, *, progress, smoke):
    from tools.pcss_v04 import train_model

    if arm == "c5":
        from .shuffled import forward_shuffled
        with patch.object(train_model, "forward_train", forward_shuffled):
            return runtime.train_step(adapter, packet, arm, config, step, selected,
                                      progress=progress, smoke=smoke, previous=None)
    from .native import forward_j0

    # The historical no-N update path supplies optimizer, scaling, clipping and EMA.
    # J0 supplies the only forward callback and a packet with no auxiliary tensors.
    native_update = dict(config, arms={"j0": dict(config["arms"]["j0"], branch="j1")})
    with (patch.object(train_model, "forward_train", forward_j0),
          patch.object(runtime, "branch_exposures", lambda *_: [0] * 6)):
        row = runtime.train_step(adapter, packet, arm, native_update, step, selected,
                                 progress=progress, smoke=smoke, previous=None)
    require(row["loss"] == row["yolo_loss"] and not row["active_rois"] and not row["normal_images"]
            and not row["decoder_updates"], "J0 includes an auxiliary update")
    row["supcon_loss"] = None
    return row


def compare_native(row, expected):
    keys = ("step", "epoch", "batch_index", "images", "lr", "native_batch_sha256", "trace_sha256")
    require(all(row[k] == expected[k] for k in keys), "Phase 3 native replay or schedule differs from Phase 2 C2")


def train_worker(base, mode, arm):
    config_path, marker = read_config(base, arm)
    config = marker["profile"]
    if mode == "formal":
        smoke = pilot_run.json_read(base / "SMOKE_PASS.json")
        require(smoke["status"] == "PASS" and smoke["config_sha256"] == sha256(config_path)
                and smoke["source_sha256"] == marker["source_sha256"] and smoke["arm"] == arm,
                "Formal Phase 3 requires same-source smoke PASS")
    owned = base / mode / arm
    owned.mkdir(exist_ok=False)
    scratch = pilot_run.set_scratch(owned)
    os.chdir(scratch / "tmp")
    os.environ["PYTHONPATH"] = str(SOURCE)
    started, clock = pilot_run.now(), time.perf_counter()
    bindings = {"arm_id": arm, "code_commit": marker["code_commit"], "config_sha256": digest(config),
                "execution_id": marker["execution_id"], "source_sha256": marker["source_sha256"],
                "approval_sha256": sha256(config_path), "stage": mode}
    owned_arm(owned, bindings)
    progress = {"arm": arm, "stage": mode, "status": "HOLD", "phase": "INITIALIZE",
                "last_committed_step": 0, "attempted_step": None}
    try:
        from ultralytics.utils.tal import TaskAlignedAssigner
        from tools.pcss_v04 import pilot_val
        from tools.pcss_v04.train_packets import _train_index, adapt_prepared

        reference_init, references = read_reference()
        val, evaluator_identity = approved_val(config)
        guard = pilot_run.PilotIO(owned, val)
        original_tal = TaskAlignedAssigner._forward

        def require_cuda(assigner, scores, *args):
            require(scores.is_cuda, "CUDA OOM: native TAL attempted CPU fallback")
            return original_tal(assigner, scores, *args)

        with (guard.scope(), patch.multiple(pilot_val, ARMS=ARMS, EPOCHS=EVAL_EPOCHS),
              patch.object(TaskAlignedAssigner, "_forward", require_cuda)):
            if arm == "j0":
                from .native import initialize_j0
                adapter, identity = initialize_j0(config)
            else:
                from .shuffled import adapt_shuffled
                donor_rows = jsonl(base / "SHUFFLE_REPLAY_PLAN.jsonl")
                require(len(donor_rows) == 4200 and all(row["step"] == i for i, row in enumerate(donor_rows, 1)),
                        "C5 frozen donor plan has missing or duplicate steps")
                index = _train_index()
                adapter, identity = runtime.initialize("c2", config)
            names = ["initial_native_sha256", "coco_sha256", "evaluator_sha256"]
            identity["evaluator_sha256"] = digest(evaluator_identity)
            if arm == "c5":
                names.extend(("initial_projection_sha256", "initial_decoder_sha256"))
            require(all(identity[name] == reference_init[name] for name in names),
                    "Fresh Phase 3 model or evaluator differs from accepted C2")
            packets = Phase3Packets(owned, bindings=bindings)
            (owned / "checkpoints").mkdir()
            saved = pilot_run.checkpoint(owned, adapter, bindings, 0, 0)
            write_json_exclusive(owned / "START.json", {"arm": arm, "stage": mode, "started_at": started,
                "code_commit": marker["code_commit"], "config_sha256": digest(config), "bindings": bindings,
                "from_fresh_coco": True, **identity, "e0_checkpoint": saved,
                "c5_admission_sha256": marker["c5_admission_sha256"]})
            evaluator = (pilot_val.PilotValidation(output=owned / "val", scratch=owned / "val_runtime",
                         frozen=val, guard=guard, bindings=bindings) if mode == "formal" else None)
            best, total, jobs = {}, [0] * 6, None
            horizon = config["epochs_per_arm"] if mode == "formal" else 1
            with ((owned / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as steps,
                  (owned / "epochs.jsonl").open("x", encoding="utf-8", newline="\n") as epochs):
                for epoch in range(1, horizon + 1):
                    epoch_clock = time.perf_counter()
                    progress["phase"] = "TRAIN_PACKET_IDENTITY"
                    runtime.enter_epoch(adapter, epoch)
                    cursor = packets.open_epoch(epoch - 1)
                    for batch_index in range(config["batches_per_epoch"]):
                        step = (epoch - 1) * config["batches_per_epoch"] + batch_index + 1
                        progress.update(phase="TRAIN_PACKET_IDENTITY", attempted_step=step, adamw_calls=0, proto_cv2=None)
                        raw = cursor.next_batch()
                        ref = references[step - 1]
                        require(raw["native"]["step"] == step
                                and raw["native"]["augmented_tensors_sha256"] == ref["native_batch_sha256"],
                                "Frozen real TRAIN batch differs")
                        selected = [0] * 6
                        if arm == "j0":
                            packet = native_packet(raw)
                        else:
                            prepared = raw["prepared"]
                            canonical = adapt_prepared(prepared, index=index)
                            require(canonical["evidence"]["target_bytes_sha256"] == ref["roi_target_sha256"]
                                    and canonical["evidence"]["matching_sha256"] == ref["matching_sha256"]
                                    and canonical["evidence"]["normal_replay_sha256"] == ref["n_replay_sha256"]
                                    and raw["frozen_exposure_by_class"]["5"] == 0,
                                    "Canonical C5 route differs before applying the shuffled donor")
                            selected = [raw["frozen_exposure_by_class"][str(k)] for k in (0, 1, 2, 3, 4, 6)]
                            packet = adapt_shuffled(prepared, canonical, frozen_step=donor_rows[step - 1], index=index)
                            require(packet["evidence"]["target_bytes_sha256"] == ref["roi_target_sha256"],
                                    "C5 supervision changed while assigning donors")
                        require(packet["evidence"]["replay_trace_sha256"] == ref["trace_sha256"],
                                "Phase 3 augmentation identity differs")
                        progress["phase"] = "TRAIN_FORWARD"
                        row = update(adapter, packet, arm, config, step, selected, progress=progress, smoke=mode == "smoke")
                        compare_native(row, ref)
                        if arm == "c5":
                            for key in ("active_rois", "normal_images", "selected_class_exposures",
                                        "eligible_class_exposures", "class_exposures", "decoder_updates"):
                                require(row[key] == ref[key], f"C5 differs from C2 on {key}")
                            row["shuffled"] = packet["shuffled"]
                        total = [a+b for a, b in zip(total, selected, strict=True)]
                        pilot_run.append_row(steps, row)
                        progress["last_committed_step"] = step
                        del packet, raw
                        if arm == "c5":
                            del prepared, canonical
                    summary = {"epoch": epoch, "step": step}
                    if epoch in EVAL_EPOCHS or mode == "smoke":
                        progress["phase"] = "CHECKPOINT"
                        saved = pilot_run.checkpoint(owned, adapter, bindings, epoch, step)
                        summary["checkpoint"] = saved
                    if evaluator is not None and epoch in EVAL_EPOCHS:
                        progress["phase"] = "VAL_BOUNDARY"
                        validate_at = pilot_run.verify_file(owned, saved)
                        jobs = evaluator.run_epoch(adapter, epoch=epoch, checkpoint_path=validate_at,
                                                   role_state_sha256=saved["role_state_sha256"])
                        require(set(jobs) == set(pilot_run.VAL_JOBS), "Incomplete four-mode VAL")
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
                expected_total = [0] * 6 if arm == "j0" else config["frozen_class_exposures"]
                expected_decoder = 0 if arm == "j0" else config["frozen_active_aux_steps"]
                require(step == 4200 and total == expected_total and jobs and set(best) == {"MASTER", "EMA"}
                        and adapter.ema.head_active_updates == expected_decoder, "Phase 3 final counts or clocks differ")
            write_json_exclusive(owned / "DONE.json", {"arm": arm, "stage": mode, "status": "TRAIN_COMPLETE",
                "started_at": started, "finished_at": pilot_run.now(), "seconds": time.perf_counter() - clock,
                "effective_updates": step, "val_passes": 160 if mode == "formal" else 0, "amp_skips": 0, "TEST": 0,
                "steps_sha256": sha256(owned / "steps.jsonl"), "epochs_sha256": sha256(owned / "epochs.jsonl"),
                "frozen_class_exposures": total, "endpoint": {"checkpoint": saved, "val": jobs, "best": best}})
            fsync_directory(owned)
    except BaseException as exc:
        progress.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(), recorded_at=pilot_run.now())
        write_json_exclusive(owned / "HOLD.json", progress)
        raise


def smoke_pass(base, arm, marker):
    owned = base / "smoke" / arm
    result = pilot_run.json_read(owned / "DONE.json")
    rows = jsonl(owned / "steps.jsonl")
    require(result["effective_updates"] == len(rows) == 21 and result["val_passes"] == result["TEST"] == 0
            and result["steps_sha256"] == sha256(owned / "steps.jsonl") and rows[-1]["images"] == 28
            and all(row["adamw_calls"] == 1 and row["amp_skips"] == 0 for row in rows), "Smoke failed integrity")
    if arm == "j0":
        require(all(not r["normal_images"] and not r["active_rois"] and r["loss"] == r["yolo_loss"]
                    for r in rows), "J0 smoke unexpectedly activated auxiliary work")
    else:
        require(any(r["active_rois"] for r in rows) and any(not r["active_rois"] and r["decoder_updates"]
                    for r in rows), "C5 smoke lacked active and post-active empty cases")
    write_json_exclusive(base / "SMOKE_PASS.json", {"arm": arm, "status": "PASS",
        "config_sha256": sha256(base / "CONFIG.json"), "source_sha256": marker["source_sha256"],
        "val_accesses": 0, "test_accesses": 0, "arm_done_sha256": {arm: sha256(owned / "DONE.json")}})


def supervise(base, arm, commit):
    marker = make_config(base, arm, commit)
    require(shutil.disk_usage(base).free >= (41 * 64 + 256 + 8 * 1024) * 2**20,
            "Insufficient storage for one full H200 arm, smoke and replay reserve")
    for mode in ("smoke", "formal"):
        root = base / mode
        root.mkdir(exist_ok=False)
        with (root / f"{arm}.stdout.log").open("xb") as out, (root / f"{arm}.stderr.log").open("xb") as err:
            argv = [sys.executable, "-B", "-u", "-m", "tools.pcss_phase3.run", "worker", str(base), arm, mode]
            process = subprocess.run(argv, cwd=SOURCE, stdout=out, stderr=err, check=False)
        write_json_exclusive(base / (mode.upper() + "_EXIT.json"), {arm: process.returncode})
        require(process.returncode == 0, f"{arm} {mode} held with code {process.returncode}")
        if mode == "smoke":
            smoke_pass(base, arm, marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("supervise", "worker"))
    parser.add_argument("base", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("commit_or_stage")
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    require(args.base.absolute() == base == SOURCE.parent, "Phase 3 source is outside its owned run base")
    if args.command == "supervise":
        supervise(base, args.arm, args.commit_or_stage)
    else:
        require(args.commit_or_stage in ("smoke", "formal"), "Invalid Phase 3 worker stage")
        train_worker(base, args.commit_or_stage, args.arm)
