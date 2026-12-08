"""Four independent Fresh-COCO arms on one sealed Seed142 H200 replay."""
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
from tools.pcss_phase3.native import forward_j0
from tools.pcss_v04 import pilot_run

SOURCE = Path(__file__).resolve().parents[2]
PROFILE = SOURCE / "configs/pcss_phase4/phase4_seed142.json"
ARMS = ("j0", "c0", "c1", "c2")
BASELINE = "0d49856f7dd30bbe40599dd2ee2ae7cf9ebf2917"
CLASSES = (0, 1, 2, 3, 4, 6)
INPUT_KEYS = ("step", "epoch", "batch_index", "images", "native_batch_sha256", "trace_sha256", "lr")
PAIR_KEYS = ("matching_sha256", "roi_target_sha256", "n_replay_sha256",
             "selected_class_exposures", "eligible_class_exposures", "class_exposures",
             "active_rois", "decoder_updates")


def profile():
    phase2 = phase2_profile()
    value = pilot_run.json_read(PROFILE)
    frozen = ("schedule_epochs", "epochs_per_arm", "batches_per_epoch", "effective_updates_per_arm",
              "native_images_per_epoch", "batch_size", "last_batch_size", "imgsz", "val_epochs", "val_jobs",
              "optimizer", "amp_dtype", "amp_initial_scale", "clip_global_norm", "supcon", "roi_expansion",
              "roi_size", "roi_sampling_ratio", "master_proto_cv2", "historical_exp18_checkout",
              "coco_path", "coco_sha256", "class_weights_path", "class_weights_sha256", "best_rule")
    require(value["phase3_gate_commit"] == BASELINE and value["formal_h200_authorized"] is True
            and value["test_authorized"] is False and value["seed"] == value["decoder_seed"] == value["matching_seed"] == 142
            and value["baseline_replay_seed"] == phase2["seed"] == 42 and value["arms_serial"] == list(ARMS)
            and value["arms"]["j0"] == {"name": "Native YOLO11n-seg", "branch": "native", "proto_weight": 0,
                                       "p3_weight": 0, "dynamic": False}
            and all(value["arms"][name] == phase2["arms"][name] for name in ARMS[1:])
            and all(value[key] == phase2[key] for key in frozen), "Phase 4 scientific scope changed")
    return value


def source_sha256():
    files = [PROFILE, runtime.PRECISION_FILE, SOURCE / "configs/pcss_phase2/phase2_seed42.json",
             SOURCE / "tools/pcss_phase3/native.py"]
    files.extend(Path(__file__).parent.glob("*.py"))
    files.extend((SOURCE / "tools/pcss_phase2").glob("*.py"))
    return digest({p.relative_to(SOURCE).as_posix(): sha256(p) for p in sorted(files)})


def verify_inputs(base, replay_sha, initialization_sha):
    from .initialize import verify_preseal
    from .replay_packets import verify_replay

    value = profile()
    replay_source = Path(value["replay_root"])
    require(sha256(base / "REPLAY_PASS.json") == replay_sha == sha256(replay_source / "REPLAY_PASS.json")
            and sha256(base / "INITIALIZATION_RECEIPT.json") == initialization_sha,
            "Phase 4 preseal copy differs")
    replay = verify_replay(replay_source, replay_sha)
    preseal = pilot_run.json_read(base / "INITIALIZATION_RECEIPT.json")
    verify_preseal(preseal, value)
    return value, replay, preseal


def make_config(base, commit, replay_sha, initialization_sha):
    require(all(len(x) == size and all(c in "0123456789abcdef" for c in x)
                for x, size in ((commit, 40), (replay_sha, 64), (initialization_sha, 64))),
            "Expected deployed commit, replay and initialization digests")
    value, _, _ = verify_inputs(base, replay_sha, initialization_sha)
    marker = {"profile": value, "code_commit": commit, "execution_id": uuid4().hex,
              "source_sha256": source_sha256(), "profile_file_sha256": sha256(PROFILE),
              "replay_summary_sha256": replay_sha, "initialization_sha256": initialization_sha}
    write_json_exclusive(base / "CONFIG.json", marker)
    return marker


def read_config(base):
    path = base / "CONFIG.json"
    value = pilot_run.json_read(path)
    require(value["profile"] == profile() and value["source_sha256"] == source_sha256()
            and value["profile_file_sha256"] == sha256(PROFILE), "Phase 4 source or configuration changed")
    _, replay, preseal = verify_inputs(base, value["replay_summary_sha256"], value["initialization_sha256"])
    return path, value, replay, preseal


def update(adapter, packet, arm, config, step, selected, *, progress, smoke):
    if arm in ("c1", "c2"):
        return runtime.train_step(adapter, packet, arm, config, step, selected, progress=progress,
                                  smoke=smoke, previous=None)
    from tools.pcss_v04 import train_model

    # These controls construct no PCSS target or N input. Reuse the original
    # inactive auxiliary branch for optimizer/scaler/EMA and numerical checks.
    require(packet["auxiliary"] is None and selected == [0] * 6, "Native control acquired an auxiliary batch")
    native_update = dict(config, arms={arm: dict(config["arms"][arm], branch="j1")})
    forward = forward_j0 if arm == "j0" else train_model.forward_train
    with (patch.object(train_model, "forward_train", forward),
          patch.object(runtime, "branch_exposures", lambda *_: [0] * 6)):
        row = runtime.train_step(adapter, packet, arm, native_update, step, selected, progress=progress,
                                 smoke=smoke, previous=None)
    require(not row["active_rois"] and not row["normal_images"] and not row["decoder_updates"],
            "Native control activated auxiliary work")
    if arm == "j0":
        require(row["loss"] == row["yolo_loss"], "J0 used a nonnative loss")
        row["supcon_loss"] = None
    return row


def compare_rows(observed, expected, keys):
    require(all(observed[key] == expected[key] for key in keys),
            f"Seed142 shared TRAIN identity differs at update {observed['step']}")


def previous_steps(base, mode, arm):
    prior = base / mode / arm
    done = prior / "DONE.json"
    if not done.is_file():
        return []
    receipt = pilot_run.json_read(done)
    path = prior / "steps.jsonl"
    require(sha256(path) == receipt["steps_sha256"], f"Archived cross-arm step ledger changed: {arm}")
    rows = jsonl(path)
    require(len(rows) == receipt["effective_updates"] == (4200 if mode == "formal" else 21)
            and all(row["step"] == i for i, row in enumerate(rows, 1)), "Prior arm step clock differs")
    return rows


def train_worker(base, mode, arm):
    config_path, marker, replay, preseal = read_config(base)
    config = marker["profile"]
    if mode == "formal":
        smoke = pilot_run.json_read(base / "SMOKE_PASS.json")
        require(smoke["status"] == "PASS" and smoke["config_sha256"] == sha256(config_path)
                and smoke["source_sha256"] == marker["source_sha256"]
                and smoke["replay_summary_sha256"] == marker["replay_summary_sha256"]
                and smoke["initialization_sha256"] == marker["initialization_sha256"],
                "Phase 4 formal requires matching all-arm real TRAIN Smoke")
    owned = base / mode / arm
    owned.mkdir(exist_ok=False)
    scratch = pilot_run.set_scratch(owned)
    os.chdir(scratch / "tmp")
    os.environ["PYTHONPATH"] = str(SOURCE)
    started, clock = pilot_run.now(), time.perf_counter()
    bindings = {"arm_id": arm, "stage": mode, "code_commit": marker["code_commit"],
                "config_sha256": digest(config), "execution_id": marker["execution_id"],
                "source_sha256": marker["source_sha256"], "approval_sha256": sha256(config_path),
                "seed": config["seed"], "replay_summary_sha256": marker["replay_summary_sha256"]}
    progress = {"arm": arm, "stage": mode, "status": "HOLD", "phase": "INITIALIZE",
                "last_committed_step": 0, "attempted_step": None}
    try:
        from ultralytics.utils.tal import TaskAlignedAssigner
        from tools.pcss_v04 import pilot_val
        from tools.pcss_v04.train_packets import _train_index
        from .initialize import initialize
        from .replay_packets import ReplayPackets, prepare_packet

        val, evaluator_identity = approved_val(config)
        guard = pilot_run.PilotIO(owned, val)
        original_tal = TaskAlignedAssigner._forward

        def require_cuda(assigner, scores, *args):
            require(scores.is_cuda, "CUDA OOM: native TAL attempted CPU fallback")
            return original_tal(assigner, scores, *args)

        native_reference = [] if arm == "j0" else previous_steps(base, mode, "j0")
        pair_reference = previous_steps(base, mode, "c1") if arm == "c2" else []
        with (guard.scope(), patch.multiple(pilot_val, ARMS=ARMS, EPOCHS=EVAL_EPOCHS),
              patch.object(TaskAlignedAssigner, "_forward", require_cuda)):
            index = _train_index() if arm != "j0" else None
            adapter, identity = initialize(arm, config, preseal=preseal)
            packets = ReplayPackets(owned, bindings=bindings, replay_root=Path(config["replay_root"]))
            (owned / "checkpoints").mkdir()
            saved = pilot_run.checkpoint(owned, adapter, bindings, 0, 0)
            require(set(saved["role_state_sha256"].values()) == {identity["initial_model_state_sha256"]},
                    "E000 MASTER or EMA differs from the same-arm CPU initialization seal")
            write_json_exclusive(owned / "START.json", {"arm": arm, "stage": mode, "seed": config["seed"],
                "started_at": started, "code_commit": marker["code_commit"], "config_sha256": digest(config),
                "bindings": bindings, "from_fresh_coco": True, **identity, "e0_checkpoint": saved,
                "evaluator_sha256": digest(evaluator_identity)})
            evaluator = (pilot_val.PilotValidation(output=owned / "val", scratch=owned / "val_runtime",
                         frozen=val, guard=guard, bindings=bindings) if mode == "formal" else None)
            best, selected_total, active_total, jobs = {}, [0] * 6, [0] * 6, None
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
                        packet = prepare_packet(raw, index=index)
                        evidence = packet["evidence"]
                        require(raw["native"]["step"] == step
                                and raw["native"]["augmented_tensors_sha256"] == evidence["native_batch_sha256"],
                                "Sealed Seed142 native TRAIN batch differs")
                        selected = [0] * 6
                        if arm in ("c1", "c2"):
                            exposure = raw["frozen_exposure_by_class"]
                            require(exposure["5"] == 0 and raw["matching_sha256"] == evidence["matching_sha256"],
                                    "Seed142 pairing identity or Tip curl eligibility changed")
                            selected = [exposure[str(key)] for key in CLASSES]
                        progress["phase"] = "TRAIN_FORWARD"
                        row = update(adapter, packet, arm, config, step, selected, progress=progress, smoke=mode == "smoke")
                        if native_reference:
                            compare_rows(row, native_reference[step - 1], INPUT_KEYS)
                        if pair_reference:
                            compare_rows(row, pair_reference[step - 1], (*INPUT_KEYS, *PAIR_KEYS))
                        selected_total = [a + b for a, b in zip(selected_total, selected, strict=True)]
                        active_total = [a + b for a, b in zip(active_total, row["class_exposures"], strict=True)]
                        pilot_run.append_row(steps, row)
                        progress["last_committed_step"] = step
                        del packet, raw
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
                        require(set(jobs) == set(pilot_run.VAL_JOBS), "Incomplete four-mode Seed142 VAL")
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
                require(step == 4200 and jobs and set(best) == {"MASTER", "EMA"}, "Seed142 final clock differs")
                if arm in ("c1", "c2"):
                    expected_selected = [int(replay["class_exposures"].get(str(cls), 0)) for cls in CLASSES]
                    expected_active = [int(replay["active_class_exposures"].get(str(cls), 0)) for cls in CLASSES]
                    require(selected_total == expected_selected and active_total == expected_active
                            and adapter.ema.head_active_updates == replay["active_steps"],
                            "Seed142 auxiliary exposures or Decoder clock differ from the sealed replay")
                else:
                    require(active_total == selected_total == [0] * 6 and adapter.ema.head_active_updates == 0,
                            "Native control exposure differs")
            write_json_exclusive(owned / "DONE.json", {"arm": arm, "stage": mode, "status": "TRAIN_COMPLETE",
                "started_at": started, "finished_at": pilot_run.now(), "seconds": time.perf_counter() - clock,
                "effective_updates": step, "val_passes": 160 if mode == "formal" else 0, "amp_skips": 0, "TEST": 0,
                "seed": config["seed"], "steps_sha256": sha256(owned / "steps.jsonl"),
                "epochs_sha256": sha256(owned / "epochs.jsonl"), "frozen_class_exposures": selected_total,
                "actual_class_exposures": active_total, "decoder_updates": adapter.ema.head_active_updates,
                "endpoint": {"checkpoint": saved, "val": jobs, "best": best}})
            fsync_directory(owned)
    except BaseException as exc:
        progress.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(),
                        recorded_at=pilot_run.now())
        write_json_exclusive(owned / "HOLD.json", progress)
        raise


def smoke_pass(base, marker):
    root = base / "smoke"
    starts = {arm: pilot_run.json_read(root / arm / "START.json") for arm in ARMS}
    require(len({start["initial_native_sha256"] for start in starts.values()}) == 1
            and all(start["seed"] == 142 for start in starts.values())
            and len({starts[arm]["initial_projection_sha256"] for arm in ARMS[1:]}) == 1
            and starts["j0"]["initial_projection_sha256"] is None
            and starts["j0"]["initial_decoder_sha256"] is None and starts["c0"]["initial_decoder_sha256"] is None
            and starts["c1"]["initial_decoder_sha256"] == starts["c2"]["initial_decoder_sha256"],
            "Seed142 Smoke initial native/projection/decoder sharing differs")
    rows = {arm: previous_steps(base, "smoke", arm) for arm in ARMS}
    for arm in ARMS:
        require(len(rows[arm]) == 21 and rows[arm][-1]["images"] == 28
                and all(row["adamw_calls"] == 1 and row["amp_skips"] == 0 for row in rows[arm]),
                "Seed142 complete real Smoke update ledger missing")
    for j0, c0, c1, c2 in zip(*(rows[arm] for arm in ARMS), strict=True):
        for row in (c0, c1, c2):
            compare_rows(row, j0, INPUT_KEYS)
        compare_rows(c1, c2, PAIR_KEYS)
        require(all(not row["normal_images"] for row in (j0, c0, c1)), "An A-only route invoked N")
        require(j0["loss"] == j0["yolo_loss"] and j0["supcon_loss"] is None,
                "Native J0 Smoke acquired auxiliary loss")
    require(any(row["active_rois"] and row["normal_images"] and row["n_bn_unchanged"]
                for row in rows["c2"]), "Seed142 real Smoke did not exercise the paired N route")
    write_json_exclusive(base / "SMOKE_PASS.json", {"status": "PASS", "seed": 142,
        "config_sha256": sha256(base / "CONFIG.json"), "source_sha256": marker["source_sha256"],
        "replay_summary_sha256": marker["replay_summary_sha256"], "initialization_sha256": marker["initialization_sha256"],
        "val_accesses": 0, "test_accesses": 0,
        "arm_done_sha256": {arm: sha256(root / arm / "DONE.json") for arm in ARMS}})


def supervise(base, commit, replay_sha, initialization_sha):
    marker = make_config(base, commit, replay_sha, initialization_sha)
    planned = (len(ARMS) * 43 * 64 + 8 * 1024 + 1024) * 2**20
    require(shutil.disk_usage(base).free >= planned, "Insufficient space for four H200 arms and replay reserve")
    fsync_directory(base)
    for mode in ("smoke", "formal"):
        root = base / mode
        root.mkdir(exist_ok=False)
        observed = {}
        for arm in ARMS:
            with (root / f"{arm}.stdout.log").open("xb") as out, (root / f"{arm}.stderr.log").open("xb") as err:
                print(f"{pilot_run.now()} launch {mode} {arm}", flush=True)
                argv = [sys.executable, "-B", "-u", "-m", "tools.pcss_phase4.run",
                        "worker", str(base), mode, arm]
                process = subprocess.run(argv, cwd=SOURCE, stdout=out, stderr=err, check=False)
            observed[arm] = process.returncode
            done = root / arm / "DONE.json"
            hold = root / arm / "HOLD.json"
            terminal = done if process.returncode == 0 and done.is_file() else hold if hold.is_file() else None
            if mode == "formal":
                write_json_exclusive(base / f"FORMAL_EXIT_{arm}.json", {"arm": arm, "returncode": process.returncode,
                    "status": "TRAIN_COMPLETE" if process.returncode == 0 and terminal == done else "HOLD",
                    "terminal_file": terminal.name if terminal else None,
                    "terminal_sha256": sha256(terminal) if terminal else None, "finished_at": pilot_run.now()})
                fsync_directory(base)
            if process.returncode or terminal != done:
                final = pilot_run.json_read(hold) if hold.is_file() else {}
                print(f"{pilot_run.now()} HOLD {mode} {arm}: {final.get('error', process.returncode)}", flush=True)
                if not process.returncode:
                    observed[arm] = 1
                if mode == "smoke" or final.get("phase") in (None, "INITIALIZE", "TRAIN_PACKET_IDENTITY"):
                    break
        write_json_exclusive(base / f"{mode.upper()}_EXIT.json", observed)
        require(set(observed) == set(ARMS) and not any(observed.values()), f"Phase 4 {mode} incomplete: {observed}")
        if mode == "smoke":
            smoke_pass(base, marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    parent = modes.add_parser("supervise")
    parent.add_argument("base", type=Path)
    parent.add_argument("commit")
    parent.add_argument("replay_sha")
    parent.add_argument("initialization_sha")
    child = modes.add_parser("worker")
    child.add_argument("base", type=Path)
    child.add_argument("stage", choices=("smoke", "formal"))
    child.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    require(args.base.absolute() == base == SOURCE.parent, "Phase 4 source is outside the isolated execution root")
    if args.mode == "worker":
        train_worker(base, args.stage, args.arm)
    else:
        supervise(base, args.commit, args.replay_sha, args.initialization_sha)
