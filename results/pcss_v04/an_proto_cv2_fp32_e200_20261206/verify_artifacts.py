"""Verify transferred repair evidence offline using only the standard library."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


FIRST_STEP, LAST_STEP = 3592, 4200
FIRST_EPOCH, LAST_EPOCH = 172, 200
VAL_EPOCHS = tuple(range(175, 201, 5))
JOBS = ("MASTER_STANDARD", "MASTER_FIXED", "EMA_STANDARD", "EMA_FIXED")
ROLES = ("MASTER", "EMA")
CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
APPROVED_E171 = "cd1e111dac75b2494b31f2fe69b770a998a7b89719ef7c490f0f627dd832d7cd"
APPROVED_E171_STATE = "922674917987306a98ebc22a7a98fd8a28e9f214494dfae0ca6ab9ab1e7996bf"
REPAIR_HEAD = "2918b834c9c15371d07384f3e8961f1a08f30ec0"
NATIVE_HEAD = "41e09feb84f53938ef4a15503167272c7c44e05f"
A_EVALUATOR = "7332fdfe473f44ba9cb51e9958fcf5995d613b4d816409d39286548664f8596c"
VAL_FILES = "50e4561534750edc5f1d739c4c8c24591edb6e75a9d70f8d1a640e2bd139c467"
SHA = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_json(path):
    require(path.is_file() and path.resolve() == path, f"Missing or linked evidence file {path}")
    return json.loads(path.read_bytes())


def read_rows(path):
    require(path.is_file() and path.resolve() == path, f"Missing or linked journal {path}")
    with path.open("rb") as stream:
        rows = []
        for line in stream:
            require(line.endswith(b"\n"), f"Uncommitted final line in {path.name}")
            rows.append(json.loads(line))
    return rows


def receipt_file(root, expected, receipt):
    require(receipt["file"] == expected and is_sha(receipt["sha256"]), f"Wrong receipt path or digest for {expected}")
    path = root / expected
    require(path.is_file() and path.resolve() == path and path.stat().st_size == receipt["bytes"]
            and file_sha(path) == receipt["sha256"], f"Local receipt bytes differ for {expected}")
    return path


def read_manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        posix = PurePosixPath(name)
        require(is_sha(sha) and posix.is_absolute() and str(posix) == name and ".." not in posix.parts
                and name not in entries, f"Unexpected manifest entry in {path.name}: {line}")
        entries[name] = sha
    require(entries, f"Empty manifest {path.name}")
    return entries


def success_lines(paths):
    return "".join(f"{name}: OK\n" for name in paths).encode("utf-8")


def verify_launch(folder, source, prefix, expected, required):
    before = (folder / "ORIGINAL_SHA256_BEFORE.txt").read_bytes()
    after = (folder / "ORIGINAL_SHA256_AFTER.txt").read_bytes()
    require(before == after == success_lines(expected), f"{folder.name} original file checks differ")
    deployed = read_manifest(folder / "EXECUTED_SOURCE_SHA256.txt")
    require(required <= {PurePosixPath(path).name for path in deployed}, "Executed source receipt is incomplete")
    for remote, sha in deployed.items():
        path = PurePosixPath(remote)
        local = source / path.name
        require(path.parent == prefix and local.is_file() and local.resolve() == local and file_sha(local) == sha,
                f"Transferred execution source differs from {remote}")
    for name in ("TRAIN_STDOUT.log", "TRAIN_STDERR.log"):
        path = folder / name
        require(path.is_file() and path.resolve() == path, f"Missing supervisor log {name}")
    started, finished = [datetime.fromisoformat((folder / f"TRAIN_{name}.txt").read_text().strip())
                         for name in ("STARTED", "FINISHED")]
    require(started.tzinfo is not None and finished.tzinfo is not None and started <= finished,
            "Supervisor start/finish times missing or out of order")
    summary = {"remote_originals_before_after": len(expected), "source_files": len(deployed),
               "exit_code": int((folder / "TRAIN_EXIT.txt").read_text().strip()),
               "started_at": started.isoformat(), "finished_at": finished.isoformat()}
    return summary, deployed


def verify_supervisor(base, source, staging):
    folder = base / "supervisor"
    expected = read_manifest(folder / "ORIGINAL_SHA256_EXPECTED")
    original = read_manifest(source / "R1_R2_ORIGINAL_SHA256_EXPECTED")
    staged_originals = dict(staging["immutable_readonly"])
    staged_originals.update({row["source"]: row["sha256"] for row in staging["input_copies"].values()})
    require(all(name not in original or original[name] == sha for name, sha in staged_originals.items())
            and expected == {**original, **staged_originals}, "Supervisor original SHA scope differs from staged and prior approved scope")
    work = PurePosixPath(staging["work"])
    require(work.parent.parent == PurePosixPath("/root/autodl-tmp") and work.parent.name.startswith("pcss171r_")
            and work.name == "run", "Unrecognized executed work directory")
    required = {"launch_e200.sh", "observed_update.py", "precision_patch.py", "run_e200_repair.py",
                "run_isolated_e171.py", "stage_e200.py"}
    prefix = work.parent / "src"
    first, first_sources = verify_launch(folder, source, prefix, expected, required)
    result = {"remote_root": str(work.parent), "initial": first}
    recovery = folder / "recovery"
    if recovery.exists():
        require(first["exit_code"] == 1, "Recovery supervisor does not follow the original engineering exit")
        second_required = required | {"run_e200_repair_recovery.py", "launch_e200_recovery.sh"}
        second, second_sources = verify_launch(recovery, source, prefix, expected, second_required)
        require((recovery / "INITIAL_SOURCE_CHECK.txt").read_bytes() == success_lines(first_sources)
                and all(second_sources.get(path) == sha for path, sha in first_sources.items())
                and datetime.fromisoformat(first["finished_at"]) <= datetime.fromisoformat(second["started_at"]),
                "Recovered launch changed initial source bytes or receipt ordering")
        result["recovery"] = second
    return result


def verify_restore(base, bind_path):
    arm = base / "run/pilot_an"
    saved, start = [read_json(arm / name) for name in ("RESTORE.json", "START.json")]
    bindings = start["bindings"]
    require(start["status"] == "E171_VERIFIED" and (start["next_epoch"], start["next_step"], start["last_authorized_step"])
            == (FIRST_EPOCH, FIRST_STEP, LAST_STEP) and start["TEST"] == 0 and start["original_pilot_status"] == "HOLD"
            and tuple(start["val_epochs"]) == VAL_EPOCHS, "E171 start identity, schedule or TEST/HOLD boundary differs")
    require(bindings["arm_id"] == "pilot_an" and bindings["execution_id"] != bindings["parent_execution_id"]
            and bindings["repair_commit"] == REPAIR_HEAD and bindings["repair_precision"] == "Proto.cv2 local FP32 A/N"
            and bindings["source_e171_sha256"] == APPROVED_E171 and bindings["input_bindings_sha256"] == file_sha(bind_path),
            "Continuation binding, historical repair source, or E171 SHA differs")
    required = {"MASTER", "EMA_model", "EMA", "MASTER_BN", "EMA_BN", "AdamW", "LambdaLR", "GradScaler", "RNG", "backend"}
    hashes = saved["restored_state_hashes"]
    require(saved["status"] == "EXACT_E171_RESTORE_PASS" and saved["source_checkpoint_sha256"] == APPROVED_E171
            and saved["checkpoint_payload_sha256"] == APPROVED_E171_STATE and set(hashes) == required
            and all(is_sha(h) for h in hashes.values()) and hashes == saved["state_hashes"]
            and (saved["epoch"], saved["step"], saved["next_epoch"], saved["next_batch_index"], saved["next_step"],
                 saved["ema_updates"], saved["decoder_updates"], saved["current_scheduler_epoch_index"])
            == (171, 3591, 172, 0, FIRST_STEP, 3591, 3340, 170), "E171 restored state or clocks differ")
    environment = start["environment"]
    versions = {"python": "3.12.3", "torch": "2.8.0+cu128", "torchvision": "0.23.0+cu128", "ultralytics": "8.4.117",
                "cuda_build": "12.8", "cudnn": 91002, "gpu": "NVIDIA GeForce RTX 3080 Ti", "gpu_count": 1}
    require(all(environment[k] == v for k, v in versions.items()), "Recorded execution environment differs")
    return start, saved


def schedule_lr(epoch):
    return [0.01 * ((1 - (epoch - 1) / 200) * (1 - 0.01) + 0.01)] * 3


def verify_steps(rows):
    exposures = [0] * 6
    decoder = 3340
    scaler = {"scale": 2.0, "growth_factor": 2.0, "backoff_factor": 0.5,
              "growth_interval": 2000, "_growth_tracker": 1591}
    require(len(rows) <= LAST_STEP - FIRST_STEP + 1, "Training journal exceeds the authorized window")
    identity = ("native_batch_sha256", "matching_sha256", "roi_target_sha256", "n_replay_sha256", "trace_sha256")
    for step, row in enumerate(rows, FIRST_STEP):
        epoch, batch = divmod(step - 1, 21)
        train = row["training"]
        decoder += int(row["decoder_active"])
        require(row["scaler_before"] == scaler, f"GradScaler input state differs at Update{step}")
        scaler["_growth_tracker"] += 1
        if scaler["_growth_tracker"] == scaler["growth_interval"]:
            scaler["scale"] *= scaler["growth_factor"]
            scaler["_growth_tracker"] = 0
        require(row["scaler_after"] == scaler, f"GradScaler output state differs at Update{step}")
        selected, active = train["selected_class_exposures"], train["class_exposures"]
        exposures = [a + b for a, b in zip(exposures, selected, strict=True)]
        require((row["step"], row["epoch"], row["batch_index"], row["cursor_after"]) == (step, epoch + 1, batch, batch + 1)
                and (train["step"], train["epoch"], train["batch_index"], train["images"]) == (step, epoch + 1, batch, 32 if batch < 20 else 28)
                and train["lr"] == schedule_lr(epoch + 1) and train["ema_updates"] == step and train["decoder_updates"] == decoder
                and row["amp_skips"] == train["amp_skips"] == 0 and row["optimizer_calls"] == 1 and row["gradient_observations"] == 2
                and row["decoder_active"] == bool(sum(active)) and all(0 <= a <= s for s, a in zip(selected, active, strict=True))
                and row["N_graph_absent"] is (True if row["decoder_active"] else None)
                and row["N_BN_buffers_bitwise_unchanged"] is (True if row["decoder_active"] else None)
                and is_sha(row["packet_manifest_sha256"]) and all(is_sha(train[k]) for k in identity),
                f"Update{step} clocks, TRAIN identity, LR, AMP, BN or decoder observations differ")
        losses = [train[k] for k in ("loss", "yolo_loss", "supcon_loss", "pcss_loss", "pcss_ce", "pcss_dice")]
        diagnostics = [*losses, *row["native_loss_parts"].values(), *train["preclip"].values(), *train["postclip"].values()]
        require(all(math.isfinite(x) for x in diagnostics), f"Nonfinite accepted loss or gradient at Update{step}")
    return exposures, decoder


def verify_checkpoint_meta(summary, steps, ready):
    epoch = summary["epoch"]
    step = 21 * epoch
    native, full = summary["checkpoint"], summary["checkpoint_full_state"]
    train = steps[step - FIRST_STEP]["training"]
    require(summary["step"] == step and summary["lr"] == train["lr"] == schedule_lr(epoch)
            and summary["replay_manifest_sha256"] == steps[step - FIRST_STEP]["packet_manifest_sha256"],
            f"E{epoch} boundary differs from its accepted final update")
    require((native["epoch"], native["step"], native["file"]) == (epoch, step, f"checkpoints/E{epoch:03d}.pt")
            and is_sha(native["sha256"]) and native["bytes"] > 0 and set(native["role_state_sha256"]) == set(ROLES)
            and all(is_sha(x) for x in native["role_state_sha256"].values()), f"E{epoch} native checkpoint receipt differs")
    required = {"state", "ema", "optimizer", "scheduler", "scaler", "rng", "backend", "model_config", "class_names"}
    domains = full["domains"]
    require(full["cpu_roundtrip"] == "EXACT" and is_sha(full["payload_sha256"]) and set(domains) == required
            and all(is_sha(h) for h in domains.values()) and domains["state"] == native["role_state_sha256"]["MASTER"]
            and domains["backend"] == ready["restored_state_hashes"]["backend"]
            and (full["next_epoch"], full["next_batch_index"], full["next_step"], full["ema_updates"],
                 full["decoder_updates"], full["scheduler_last_epoch"]) == (epoch + 1, 0, step + 1, step, train["decoder_updates"], epoch - 1)
            and full["scaler"] == steps[step - FIRST_STEP]["scaler_after"]
            and {int(k): v for k, v in full["optimizer_clock_counts"].items()}
            == {step: 294, train["decoder_updates"]: 4}, f"E{epoch} full CPU checkpoint state evidence differs")
    return native


def verify_recovery(arm, hold, restore, start, e172):
    require(hold["status"] == "HOLD" and hold["phase"] == "CHECKPOINT" and hold["original_pilot_status"] == "HOLD"
            and hold["error"] == "Current epoch receipt has not been committed to the continuation journal"
            and (hold["attempted"], hold["accepted"], hold["last_accepted"], hold["planned_step"]) == (21, 21, 3612, 3612),
            "Preserved initial HOLD is not the E172 engineering receipt issue")
    native, full = e172["checkpoint"], e172["checkpoint_full_state"]
    domains = {"AdamW": "optimizer", "LambdaLR": "scheduler", "GradScaler": "scaler", "RNG": "rng", "backend": "backend", "EMA": "ema"}
    hashes = restore["restored_state_hashes"]
    require(restore["status"] == "EXACT_E172_ENGINEERING_RESUME_PASS" and restore["bindings"] == start["bindings"]
            and (restore["next_epoch"], restore["next_step"], restore["replayed_updates"], restore["ema_updates"],
                 restore["decoder_updates"], restore["current_scheduler_epoch_index"])
            == (173, 3613, 0, 3612, full["decoder_updates"], 171)
            and restore["source_checkpoint_sha256"] == native["sha256"]
            and restore["checkpoint_payload_sha256"] == full["payload_sha256"]
            and restore["current_lr"] == e172["lr"] and hashes == restore["state_hashes"]
            and hashes["MASTER"] == native["role_state_sha256"]["MASTER"]
            and hashes["EMA_model"] == native["role_state_sha256"]["EMA"]
            and all(hashes[key] == full["domains"][value] for key, value in domains.items())
            and all(is_sha(hashes[name]) for name in ("MASTER_BN", "EMA_BN")), "Recovered E172 roles, clocks or state fingerprints differ")
    require(read_json(arm / "checkpoints/E172.receipt.json") == native, "Preserved E172 checkpoint sidecar differs")
    receipt_file(arm, "checkpoints/E172.pt", native)
    return {"from_epoch": 172, "from_update": 3612, "next_update": 3613, "replayed_updates": 0,
            "checkpoint_sha256": native["sha256"], "classification": "JSON key type mismatch in epoch cache retirement check"}


def verify_pass(arm, epoch, job, ref, native, bindings):
    role, mode = job.split("_")
    suffix = f"{epoch:03d}_{job}.json"
    path = receipt_file(arm, f"val/validation_{suffix}", ref)
    record = read_json(path)
    expected = {**bindings, "split": "VAL", "epoch": epoch, "step": 21 * epoch, "role": role, "mode": mode,
                "checkpoint_sha256": native["sha256"], "evaluation_state_sha256": native["role_state_sha256"][role],
                "evaluator_sha256": A_EVALUATOR, "val_files_sha256": VAL_FILES}
    require(record["binding"] == expected == read_json(arm / f"val/begin_{suffix}"), f"E{epoch} {job} VAL binding differs")
    require(digest(record["evaluator"]) == A_EVALUATOR and record["evaluator"]["native_commit"] == NATIVE_HEAD,
            f"E{epoch} {job} evaluator differs from accepted Pilot-A")
    stats = record["evaluation"]
    require(record["evaluation_sha256"] == digest(stats) and stats["schema"] == "EXP18_VAL_METRICS_V1"
            and (stats["images"], stats["instances"]) == (154, 296), f"E{epoch} {job} VAL payload or scope differs")
    config = stats["configuration"]
    expected_config = {"task": "segment", "split": "val", "precision": "FP32", "compile": False, "workers": 2, "batch": 32,
                       "imgsz": 640, "conf": 0.001 if mode == "STANDARD" else 0.25, "iou": 0.70, "max_det": 300,
                       "fixed_conf": 0.25, "matching_iou": 0.5, "mask_ratio": 4, "overlap_mask": True, "save_json": False, "save_txt": False}
    require(all(config[k] == v for k, v in expected_config.items()), f"E{epoch} {job} locked VAL configuration differs")
    keys = [f"{kind}_{name}" for kind in ("box", "mask") for name in ("map", "map50", "precision", "recall")]
    require(all(math.isfinite(stats[k]) and 0 <= stats[k] <= 1 for k in keys)
            and [(row["id"], row["class"]) for row in stats["per_class"]] == list(enumerate(CLASSES)),
            f"E{epoch} {job} metric or seven-class domain differs")
    return stats


def verify_epoch(arm, summary, steps, ready, bindings):
    epoch = summary["epoch"]
    native = verify_checkpoint_meta(summary, steps, ready)
    require(("val" in summary) == (epoch in VAL_EPOCHS), f"E{epoch} VAL schedule differs")
    if epoch not in VAL_EPOCHS:
        return None
    jobs = summary["val"]
    trail = {"epoch": epoch, "checkpoint_sha256": native["sha256"], "split": "VAL", "jobs": jobs}
    require(set(jobs) == set(JOBS) and read_json(arm / f"val/epoch_{epoch:03d}.json") == trail,
            f"E{epoch} formal VAL commit differs")
    require(read_json(arm / f"checkpoints/E{epoch:03d}.receipt.json") == native, f"E{epoch} checkpoint sidecar differs")
    receipt_file(arm, native["file"], native)
    metrics = {job: verify_pass(arm, epoch, job, jobs[job], native, bindings) for job in JOBS}
    return {"checkpoint": native, "jobs": jobs, "metrics": metrics}


def verify_done(arm, done, start, summaries, verified, exposures, steps):
    require(done["status"] == "PASS_E200" and done["bindings"] == start["bindings"]
            and (done["new_updates"], done["effective_updates"], done["val_passes"], done["amp_skips"], done["TEST"])
            == (609, LAST_STEP, 24, 0, 0) and done["original_pilot_status"] == "HOLD"
            and not done["guards"]["train"]["blocked_TEST"] and not done["guards"]["cpu"]["blocked_TEST"],
            "Driver DONE clocks, AMP, TEST, or original HOLD differ")
    require(len(steps) == 609 and len(summaries) == 29 and tuple(verified) == VAL_EPOCHS
            and done["steps_sha256"] == file_sha(arm / "steps.jsonl") and done["epochs_sha256"] == file_sha(arm / "epochs.jsonl")
            and done["frozen_class_exposures"] == exposures, "Completed ledger identities or frozen evidence differ")
    require(done["scheduled_checkpoints"] == {str(epoch): row["checkpoint"] for epoch, row in verified.items()}
            and done["checkpoint"] == verified[LAST_EPOCH]["checkpoint"]
            and done["checkpoint_full_state"] == summaries[-1]["checkpoint_full_state"]
            and done["last_val"] == verified[LAST_EPOCH]["jobs"], "DONE is not bound to all scheduled checkpoints and E200")
    best = {}
    for role in ROLES:
        job = f"{role}_STANDARD"
        ranked = [(row["metrics"][job]["box_map"] + row["metrics"][job]["mask_map"], epoch) for epoch, row in verified.items()]
        fitness, epoch = max(ranked)
        best[role] = {"epoch": epoch, "fitness": fitness, "checkpoint": verified[epoch]["checkpoint"],
                      "val_receipt": verified[epoch]["jobs"][job]}
    require(best == done["best_repair_window"], "Recorded repair-window BEST differs from bound STANDARD receipts")
    val = arm / "val"
    expected = {f"{prefix}_{epoch:03d}_{job}.json" for epoch in VAL_EPOCHS for job in JOBS
                for prefix in ("begin", "validation")}
    expected.update(f"epoch_{epoch:03d}.json" for epoch in VAL_EPOCHS)
    require({path.name for path in val.glob("*.json")} == expected, "VAL evidence file scope differs from exactly 24 scheduled jobs")
    return {"checkpoint": done["checkpoint"], "best_repair_window": best, "last_val": done["last_val"],
            "new_updates": done["new_updates"], "effective_updates": done["effective_updates"],
            "val_passes": done["val_passes"], "amp_skips": done["amp_skips"], "TEST": done["TEST"],
            "frozen_class_exposures": exposures, "peak_reserved_bytes": done["peak_reserved_bytes"], "seconds": done["seconds"]}


def make_manifests(base, output):
    arm = base / "run/pilot_an"
    groups = [base / "supervisor", base / "supervisor/recovery", base / "src", base / "run/deliverables", arm,
              arm / "checkpoints", arm / "val"]
    excluded = {output / name for name in ("SHA256SUMS", "CHECKPOINT_SHA256SUMS", "ARTIFACT_ACCEPTANCE.json")}
    packet_receipts = arm / "epoch_cache"
    if packet_receipts.is_dir():
        groups.extend(folder for folder in packet_receipts.iterdir() if folder.is_dir())
    files = [p for directory in groups if directory.is_dir() for p in directory.iterdir()
             if p not in excluded and p.is_file() and p.resolve() == p and p.suffix != ".pt"]
    files.extend(base / name for name in (".gitattributes", "verify_artifacts.py", "summarize_e200.py",
                                          "METRICS.json", "RESULTS.md") if (base / name).is_file())
    checkpoints = arm / "checkpoints"
    models = [p for p in checkpoints.glob("*.pt") if p.is_file() and p.resolve() == p]
    specs = [("SHA256SUMS", files), ("CHECKPOINT_SHA256SUMS", models)]
    for name, paths in specs:
        with (output / name).open("x", encoding="utf-8", newline="\n") as stream:
            for path in sorted(paths):
                stream.write(f"{file_sha(path)}  {path.relative_to(base).as_posix()}\n")
    return {"evidence_files": len(files), "checkpoint_payloads": len(models), "checkpoint_bytes": sum(p.stat().st_size for p in models)}


def audit(base, source, output):
    arm = base / "run/pilot_an"
    bindings_path = base / "run/deliverables/ISOLATED_INPUT_BINDINGS.json"
    hold_path = base / "run/deliverables/CONTINUATION_HOLD.json"
    recovery_hold_path = base / "run/deliverables/CONTINUATION_HOLD_AFTER_E172_RECOVERY.json"
    report = {"status": "HOLD", "original_pilot_status": "HOLD", "checks": {}, "failures": [],
              "verification_scope": "Local file bytes, native CPU round-trip evidence, and receipt cross-bindings",
              "tensor_hashes_recomputed_locally": False}

    def checked(name, function):
        try:
            value = function()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            report["failures"].append({"check": name, "reason": str(error)})
            return None
        report["checks"][name] = True
        return value

    def staging_record():
        record = read_json(bindings_path)
        require(record["status"] == "PASS" and record["historical_native_git_head"] == NATIVE_HEAD
                and record["experimental_actions"] == {"model_forwards": 0, "train_updates": 0, "VAL": 0, "TEST": 0}
                and record["input_copies"]["inputs/E171.pt"]["sha256"] == APPROVED_E171,
                "Input staging status, actions, native source, or E171 SHA differs")
        return record

    def read_hold(path):
        record = read_json(path)
        require(record["status"] == "HOLD" and record["original_pilot_status"] == "HOLD" and record["error"],
                f"HOLD receipt identity differs in {path.name}")
        return record

    staging = checked("input_staging", staging_record)
    if staging is not None:
        report["supervisor"] = checked("supervisor_and_original_protection", lambda: verify_supervisor(base, source, staging))
    if hold_path.exists():
        report["driver_hold"] = checked("driver_hold_record", lambda: read_hold(hold_path))
    if recovery_hold_path.exists():
        report["recovery_driver_hold"] = checked("recovery_driver_hold_record", lambda: read_hold(recovery_hold_path))
    done_path = arm / "DONE.json"
    done = checked("driver_done_record", lambda: read_json(done_path)) if done_path.exists() else None
    if (arm / "START.json").exists() or done is not None:
        restored = checked("exact_e171_restore", lambda: verify_restore(base, bindings_path))
        if restored:
            start, ready = restored
            steps = checked("step_journal_read", lambda: read_rows(arm / "steps.jsonl"))
            summaries = checked("epoch_journal_read", lambda: read_rows(arm / "epochs.jsonl"))
            if steps is not None and summaries is not None:
                domains = checked("authorized_update_sequence", lambda: verify_steps(steps))
                report["observed"] = {"accepted_update_rows": len(steps), "committed_epoch_rows": len(summaries),
                                      "last_update_row": steps[-1]["step"] if steps else None}
                verified = {}
                if domains is not None:
                    for epoch, summary in enumerate(summaries, FIRST_EPOCH):
                        if summary.get("epoch") != epoch or epoch > LAST_EPOCH:
                            report["failures"].append({"check": f"E{epoch}", "reason": "Epoch journal is out of order"})
                            break
                        verified_epoch = checked(f"E{epoch}", lambda: verify_epoch(arm, summary, steps, ready, start["bindings"]))
                        if verified_epoch is not None:
                            verified[epoch] = verified_epoch
                    report["observed"].update(verified_val_epochs=list(verified), verified_committed_val_passes=4 * len(verified))
                    recovered = arm / "RESTORE_E172.json"
                    if recovered.exists() or (done is not None and "engineering_restart_after_accepted_step" in done):
                        report["engineering_recovery"] = checked("verified_e172_engineering_recovery", lambda: verify_recovery(
                            arm, read_json(hold_path), read_json(recovered), start, summaries[0]))
                    if done is not None:
                        report["completed_run"] = checked("verified_e200_completion", lambda: verify_done(
                            arm, done, start, summaries, verified, domains[0], steps))
    report["manifests"] = make_manifests(base, output)
    if done is not None and not recovery_hold_path.exists() and not report["failures"] and report.get("completed_run") is not None:
        supervisor = report["supervisor"]
        initial_pass = not hold_path.exists() and "recovery" not in supervisor and supervisor["initial"]["exit_code"] == 0
        recovery_pass = (hold_path.exists() and done.get("engineering_restart_after_accepted_step") == 3612
                         and report.get("engineering_recovery") is not None and "recovery" in supervisor
                         and supervisor["recovery"]["exit_code"] == 0)
        if initial_pass or recovery_pass:
            report["status"] = "PASS_E200"
        else:
            report["failures"].append({"check": "terminal_status", "reason": "No verified successful launch matches DONE"})
    elif done is None and not hold_path.exists():
        report["failures"].append({"check": "terminal_status", "reason": "Neither DONE nor driver HOLD was present"})
    with (output / "ARTIFACT_ACCEPTANCE.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return report["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Transferred evidence directory containing supervisor/ and run/")
    parser.add_argument("--source", type=Path, help="Byte-identical copies of executed src/ and the original SHA baseline")
    parser.add_argument("--output", type=Path, help="Directory for new acceptance and manifests (default: base)")
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    source = (args.source or base / "src").resolve()
    output = (args.output or base).resolve(strict=True)
    status = audit(base, source, output)
    print(status)
    raise SystemExit(0 if status == "PASS_E200" else 1)
