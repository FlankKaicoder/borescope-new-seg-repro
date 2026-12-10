"""Phase 5 controller for frozen Seed42 TRAIN and native YOLO26 H200."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch
from uuid import uuid4

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory
from tools.pcss_phase2.run import EVAL_EPOCHS, approved_val, jsonl, profile as prior_profile
from tools.pcss_phase2.runtime import PRECISION_FILE, PRECISION_SHA
from tools.pcss_phase3.run import C2_FILES, compare_native, read_reference
from tools.pcss_v04 import pilot_packets, pilot_run
from tools.pcss_v04.pilot_packets import FROZEN_ROOT, FROZEN_SUMMARY_SHA256

from .model import FP32_POLICY
from .packets import ARMS, CLASSES, FIXTURE_STEPS, Packets, build_fixtures, load_fixture, prepared_packet, reference

SOURCE = Path(__file__).resolve().parents[2]
PROFILE = SOURCE / "configs/pcss_phase5/phase5_seed42.json"
SEMANTIC_REPAIR_PROOF = PROFILE.with_name("semantic_repair_u2756.json")
CV2_REPAIR_PROOF = PROFILE.with_name("proto_cv2_repair_u1986.json")
OPTIONAL_GATE = PROFILE.with_name("optional_pcss12_seed42.json")
OPTIONAL_BASE = Path("/root/p5h200_y26_seed42_20261210_lambda12")
OPTIONAL_PACKET_RESERVE = 3 * 2**30
BASELINE = "726240577fbf8f23d52b3d1d73b08b5562a0c0ec"
PAIR_KEYS = ("matching_sha256", "roi_target_sha256", "n_replay_sha256", "selected_class_exposures",
             "eligible_class_exposures", "class_exposures", "active_rois", "normal_images", "decoder_updates")


def profile():
    original = prior_profile()
    phase5 = pilot_run.json_read(PROFILE)
    require(phase5["phase4_gate_commit"] == BASELINE and phase5["arms_serial"] == list(ARMS)
            and phase5["seed"] == phase5["decoder_seed"] == 42 and phase5["primary_view"] == "one_to_many"
            and phase5["smoke_epochs"] == 5 and tuple(phase5["preflight_fixed_batches"]) == FIXTURE_STEPS
            and phase5["arms"]["pcss"]["proto_weight"] == 24 and original["supcon"] == 8
            and original["test_authorized"] is False, "Phase 5 approved matrix changed")
    proof = pilot_run.json_read(SEMANTIC_REPAIR_PROOF)
    require(sha256(SEMANTIC_REPAIR_PROOF) == phase5["semantic_repair_proof_sha256"]
            and proof["candidate_model_sha256"] == sha256(SOURCE / "tools/pcss_phase5/model.py")
            and (proof["status"], proof["target"], proof["optimizer_updates_at_target"],
                 proof["ema_updates"], proof["amp_skips"], proof["TEST"]) == ("PASS", 2756, 1, 2756, 0, 0)
            and [row["step"] for row in proof["committed_step_parity"]] == list(range(2731, 2756)),
            "The frozen local semantic precision repair lacks its exact successful U2756 proof")
    cv2 = pilot_run.json_read(CV2_REPAIR_PROOF)
    require(sha256(CV2_REPAIR_PROOF) == phase5["proto_cv2_repair_proof_sha256"]
            and cv2["schema"] == "PCSS_PHASE5_CV2_FORENSIC_V1"
            and cv2["native_semantic_precision_retained"] == phase5["semantic_precision"]
            and cv2["repair"]["precision_wrapper_sha256"] == PRECISION_SHA == sha256(PRECISION_FILE)
            and phase5["proto_fp32"] is True and phase5["master_proto_cv2"] == FP32_POLICY
            and (cv2["status"], cv2["baseline"]["first_nonfinite"], cv2["target"], cv2["native_failure_adamw_calls"],
                 cv2["repair"]["adamw_calls"], cv2["repair"]["ema_updates"],
                 cv2["repair"]["amp_skips"], cv2["TEST"], cv2["VAL"]) == ("PASS", "conv", 1986, 0, 1, 1986, 0, 0, 0)
            and [row["step"] for row in cv2["committed_prefix"]] == list(range(1891, 1986)),
            "The frozen Proto26.cv2 precision policy lacks its exact successful U1986 proof")
    return {**original, **phase5}


def source_sha256():
    frozen = [PROFILE, SEMANTIC_REPAIR_PROOF, CV2_REPAIR_PROOF, SOURCE / "configs/pcss_phase2/phase2_seed42.json"]
    if OPTIONAL_GATE.exists():
        frozen.append(OPTIONAL_GATE)
    for directory in ("pcss_phase5", "pcss_phase2", "pcss_phase3", "pcss_v04", "exp15", "exp18"):
        frozen.extend((SOURCE / "tools" / directory).glob("*.py"))
    return digest({path.relative_to(SOURCE).as_posix(): sha256(path) for path in sorted(frozen)})


def seal_input(base, commit, bundle, *, optional=None):
    value = profile()
    env = Path(value["environment"])
    receipt = pilot_run.json_read(env)
    require(all(re.fullmatch(r"[a-f0-9]{40}" if n == "commit" else r"[a-f0-9]{64}", v)
                for n, v in (("commit", commit), ("bundle", bundle)))
            and receipt["status"] == "PASS" and Path(sys.prefix) == Path(receipt["layout"])
            and sha256(Path(value["coco_path"])) == value["coco_sha256"]
            and sha256(FROZEN_ROOT / "summary.json") == FROZEN_SUMMARY_SHA256, "Pinned environment or inputs differ")
    # Verify all 200 immutable input blocks before any CUDA initialization.
    require(sum(len(reference(i)) for i in range(200)) == 4200, "Seed42 complete replay unavailable")
    _, c2 = read_reference()
    write_json_exclusive(base / "REPLAY_PASS.json", {
        "status": "PASS", "seed": 42, "steps": len(c2), "epochs": 200,
        "source_summary_sha256": FROZEN_SUMMARY_SHA256, "c2_reference": C2_FILES,
        "TRAIN": {"images": 668, "instances": 1266}, "TEST": 0,
    })
    marker = {"profile": value, "code_commit": commit, "source_sha256": source_sha256(),
              "profile_file_sha256": sha256(PROFILE), "source_bundle_sha256": bundle,
              "execution_id": uuid4().hex, "environment_sha256": sha256(env),
              "replay_sha256": sha256(base / "REPLAY_PASS.json"), "optional": optional}
    write_json_exclusive(base / "CONFIG.json", marker)
    return marker


def read_config(base, *, formal):
    marker_path = base / "CONFIG.json"
    marker = pilot_run.json_read(marker_path)
    require(marker["profile"] == profile() and marker["source_sha256"] == source_sha256()
            and marker["profile_file_sha256"] == sha256(PROFILE)
            and marker["environment_sha256"] == sha256(Path(marker["profile"]["environment"]))
            and marker["replay_sha256"] == sha256(base / "REPLAY_PASS.json"), "Phase 5 configuration identities differ")
    value = marker["profile"]
    optional = marker["optional"]
    if optional is not None:
        require(base == OPTIONAL_BASE and optional == pilot_run.json_read(OPTIONAL_GATE)
                and sha256(base / "OPTIONAL_GATE.json") == sha256(OPTIONAL_GATE),
                "Optional run is not bound to the frozen single-weight experiment")
        value = {**value, "arms": {**value["arms"], "pcss": {**value["arms"]["pcss"], "proto_weight": 12}}}
    if formal:
        gate = pilot_run.json_read(base / "SMOKE_PASS.json")
        decision = pilot_run.json_read(base / "TRAINING_PROFILE.json")
        require(gate["status"] == "PASS" and gate["config_sha256"] == sha256(marker_path)
                and gate["source_sha256"] == marker["source_sha256"]
                and decision["smoke_pass_sha256"] == sha256(base / "SMOKE_PASS.json")
                and decision["supcon"] in (4, 8) and decision["pcss"] in (12, 24)
                and (optional is None or (decision["supcon"], decision["pcss"], decision["changed_factor"]) == (8, 12, "pcss"))
                and type(decision["proto_fp32"]) is bool and decision["proto_fp32"] == value["proto_fp32"]
                and decision.get("semantic_precision") == value.get("semantic_precision"),
                "Formal run lacks a same-source frozen trial decision")
        arms = {**value["arms"], "pcss": {**value["arms"]["pcss"], "proto_weight": decision["pcss"]}}
        value = {**value, "arms": arms, "supcon": decision["supcon"], "proto_fp32": decision["proto_fp32"]}
    return marker, value


def binding(base, marker, config, stage, arm):
    capacity = {"packet_free_reserve_bytes": OPTIONAL_PACKET_RESERVE} if marker["optional"] else {}
    return {**capacity, "arm_id": arm, "stage": stage, "seed": 42, "code_commit": marker["code_commit"],
            "source_sha256": marker["source_sha256"], "execution_id": marker["execution_id"],
            "config_sha256": digest(config), "approval_sha256": sha256(base / "CONFIG.json"),
            "prediction_view": "one_to_many", "replay_summary_sha256": marker["replay_sha256"]}


def diag_batches(base, adapter, arm, config, index):
    from .runtime import diagnose
    records = []
    for step in FIXTURE_STEPS:
        raw = load_fixture(base, step)
        packet, _ = prepared_packet(raw, arm, index)
        result = diagnose(adapter, packet, arm, config)
        records.append({"reference_step": step, **result})
        del raw, packet
    return records


def e2e_endpoints(evaluator, owned, endpoint, bindings, arm, config):
    import torch
    from .eval import endpoint_selection
    from .model import initialize
    from .runtime import restore
    out = {}
    for role in ("MASTER", "EMA"):
        out[role] = {}
        for choice in ("BEST", "LAST"):
            check, _ = endpoint_selection(endpoint, role, choice)
            private, _ = initialize(arm, config)
            restore(owned, private, bindings, check)
            out[role][choice] = evaluator.run_endpoint_view(private, endpoint=endpoint, role=role, choice=choice)
            del private
            torch.cuda.empty_cache()
    return out


def worker(base, stage, arm):
    marker, config = read_config(base, formal=stage == "formal")
    require(marker["optional"] is None or (arm == "pcss" and stage in ("smoke", "formal")),
            "Only PCSS Smoke and formal jobs are authorized in the optional run")
    if stage == "recheck":
        decision = pilot_run.json_read(base / "RECHECK_PROFILE.json")
        require(arm in decision["arms"] and decision["smoke_pass_sha256"] == sha256(base / "SMOKE_PASS.json"),
                "Unbound fixed-weight recheck")
        config = {**config, "supcon": decision["supcon"],
                  "arms": {**config["arms"], "pcss": {**config["arms"]["pcss"], "proto_weight": decision["pcss"]}}}
    owned = base / stage / arm
    owned.mkdir(exist_ok=False)
    scratch = pilot_run.set_scratch(owned)
    os.chdir(scratch / "tmp")
    os.environ["PYTHONPATH"] = str(SOURCE)
    started, clock = pilot_run.now(), time.perf_counter()
    sealed = binding(base, marker, config, stage, arm)
    progress = {"arm": arm, "stage": stage, "status": "HOLD", "phase": "INITIALIZE",
                "last_committed_step": 0, "attempted_step": None}
    try:
        import torch
        from ultralytics.utils.tal import TaskAlignedAssigner
        from tools.pcss_v04.train_packets import _train_index
        from .eval import Phase5Validation, frozen_evaluator
        from .model import initialize
        from .runtime import checkpoint, close_epoch, enter_epoch, update

        _, historical = read_reference()
        val, val_identity = approved_val(config)
        require(frozen_evaluator(val) == val_identity, "Phase 5 native evaluation does not match historical definitions")
        guard = pilot_run.PilotIO(owned, val)
        original_tal = TaskAlignedAssigner._forward

        def require_cuda(assigner, scores, *args):
            require(scores.is_cuda, "CUDA OOM: native TAL attempted CPU fallback")
            return original_tal(assigner, scores, *args)

        with guard.scope(), patch.object(TaskAlignedAssigner, "_forward", require_cuda):
            index = None if arm == "j0" else _train_index()
            adapter, identity = initialize(arm, config)
            packets = Packets(owned, bindings=sealed)
            (owned / "checkpoints").mkdir()
            initial = checkpoint(owned, adapter, sealed, 0, 0)
            write_json_exclusive(owned / "START.json", {"arm": arm, "stage": stage, "seed": 42,
                "started_at": started, "code_commit": marker["code_commit"], "config_sha256": digest(config),
                "bindings": sealed, "from_fresh_coco": True, **identity, "e0_checkpoint": initial,
                "evaluator_sha256": digest(val_identity)})
            evaluator = Phase5Validation(output=owned / "val", scratch=owned / "val_runtime",
                                         frozen=val, guard=guard, bindings=sealed)
            if stage in ("smoke", "recheck") and arm != "j0":
                progress["phase"] = "TRAIN_GRADIENT_E000"
                write_json_exclusive(owned / "GRADIENT_E000.json", diag_batches(base, adapter, arm, config, index))
            best, total, actual, jobs = {}, [0] * 6, [0] * 6, None
            horizon = {"formal": 200, "smoke": config["smoke_epochs"], "recheck": 1}[stage]
            with ((owned / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as steps,
                  (owned / "epochs.jsonl").open("x", encoding="utf-8", newline="\n") as epochs):
                for epoch in range(1, horizon + 1):
                    epoch_clock = time.perf_counter()
                    progress["phase"] = "TRAIN_PACKET_IDENTITY"
                    enter_epoch(adapter, epoch)
                    cursor = packets.open_epoch(epoch - 1)
                    for batch_index in range(21):
                        step = (epoch - 1) * 21 + batch_index + 1
                        progress.update(phase="TRAIN_PACKET_IDENTITY", attempted_step=step, adamw_calls=0, proto_cv2=None)
                        raw = cursor.next_batch()
                        packet, selected = prepared_packet(raw, arm, index)
                        ref, evidence = historical[step - 1], packet["evidence"]
                        require(raw["native"]["step"] == step and evidence["native_batch_sha256"] == ref["native_batch_sha256"]
                                and evidence["replay_trace_sha256"] == ref["trace_sha256"],
                                "Phase 5 A batch does not match closed C2 SHA or original trace")
                        if arm == "pcss":
                            require(evidence["matching_sha256"] == ref["matching_sha256"]
                                    and evidence["target_bytes_sha256"] == ref["roi_target_sha256"]
                                    and evidence["normal_replay_sha256"] == ref["n_replay_sha256"], "PCSS target or true N differs")
                        progress["phase"] = "TRAIN_FORWARD"
                        row = update(adapter, packet, arm, config, step, selected, progress=progress, smoke=stage == "smoke")
                        compare_native(row, ref)
                        if arm == "pcss":
                            require(all(row[k] == ref[k] for k in PAIR_KEYS), "Phase 5 effective PCSS exposure differs")
                        total = [a + b for a, b in zip(total, selected, strict=True)]
                        actual = [a + b for a, b in zip(actual, row["class_exposures"], strict=True)]
                        pilot_run.append_row(steps, row)
                        progress["last_committed_step"] = step
                        del raw, packet
                    close_epoch(adapter, epoch)
                    summary = {"epoch": epoch, "step": step}
                    if epoch in EVAL_EPOCHS or (stage != "formal" and epoch == 1):
                        progress["phase"] = "CHECKPOINT"
                        saved = checkpoint(owned, adapter, sealed, epoch, step)
                        summary["checkpoint"] = saved
                    if epoch in EVAL_EPOCHS:
                        progress["phase"] = "VAL_BOUNDARY"
                        jobs = evaluator.run_epoch(adapter, epoch=epoch, checkpoint_path=pilot_run.verify_file(owned, saved),
                                                   role_state_sha256=saved["role_state_sha256"])
                        require(set(jobs) == set(pilot_run.VAL_JOBS), "Incomplete four-view VAL epoch")
                        summary["val"] = jobs
                        pilot_run.read_candidate_eval(owned, jobs, saved, epoch, best)
                    summary["seconds"] = time.perf_counter() - epoch_clock
                    pilot_run.append_row(epochs, summary)
                    progress["phase"] = "RELEASE_TEMP_PACKETS"
                    packets.release_committed(cursor, summary)
                    if (stage == "smoke" and arm != "j0" and epoch == 5) or (
                            stage == "formal" and arm == "pcss" and epoch in (175, 200)):
                        progress["phase"] = f"TRAIN_GRADIENT_E{epoch:03d}"
                        write_json_exclusive(owned / f"GRADIENT_E{epoch:03d}.json",
                                             diag_batches(base, adapter, arm, config, index))
                    print(f"{stage} {arm} E{epoch:03d} update={step} sec={summary['seconds']:.2f}", flush=True)
            require(guard.cpu.events["blocked_TEST"] == guard.train.events["blocked_TEST"] == 0,
                    "A guarded TEST access was attempted")
            require(step == horizon * 21 and (stage == "recheck" or jobs and set(best) == {"MASTER", "EMA"}),
                    "Phase 5 closure is incomplete")
            if stage == "formal" and arm == "pcss":
                require(total == actual == config["frozen_class_exposures"]
                        and adapter.ema.head_active_updates == config["frozen_active_aux_steps"],
                        "Formal true-pair coverage or Decoder clock differs")
            elif arm != "pcss":
                require(total == actual == [0] * 6 and adapter.ema.head_active_updates == 0,
                        "Unpaired arm executed a PCSS update")
            endpoint = {"checkpoint": saved, "val": jobs, "best": best}
            e2e = {}
            if stage == "formal":
                progress["phase"] = "ENDPOINT_E2E_VAL"
                del adapter
                torch.cuda.empty_cache()
                e2e = e2e_endpoints(evaluator, owned, endpoint, sealed, arm, config)
            write_json_exclusive(owned / "DONE.json", {"status": "TRAIN_COMPLETE", "arm": arm, "stage": stage,
                "seed": 42, "started_at": started, "finished_at": pilot_run.now(), "seconds": time.perf_counter() - clock,
                "effective_updates": step, "val_passes": {"formal": 160, "smoke": 4, "recheck": 0}[stage], "TEST": 0, "amp_skips": 0,
                "steps_sha256": sha256(owned / "steps.jsonl"), "epochs_sha256": sha256(owned / "epochs.jsonl"),
                "frozen_class_exposures": total, "actual_class_exposures": actual, "endpoint": endpoint,
                "e2e_endpoints": e2e})
            fsync_directory(owned)
    except BaseException as exc:
        progress.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(), recorded_at=pilot_run.now())
        write_json_exclusive(owned / "HOLD.json", progress)
        raise


def ratio_support(records, branch, weight):
    """Count real finite gradients on the branch's direct shared feature domain."""
    key = {"supcon": "p3", "pcss": "proto_cv2"}[branch]
    observations = []
    for item in records:
        row = item["gradient_diagnostic"]["domains"][key]
        yolo = row["components"]["yolo"]["l2"]
        aux = row["components"][branch]["l2"]
        if yolo is not None and aux is not None and yolo > 0 and aux > 0:
            observations.append((weight * aux / yolo, row["cosines"][f"yolo_{branch}"]))
    return {"finite_with_path": len(observations),
            "above_two": sum(r > 2 for r, _ in observations),
            "negative": sum(c < 0 for _, c in observations if c is not None),
            "raw": observations}


def trials(base, marker):
    root = base / "smoke"
    starts = {a: pilot_run.json_read(root / a / "START.json") for a in ARMS}
    require(len({r["initial_native_sha256"] for r in starts.values()}) == 1
            and starts["j1"]["initial_projection_sha256"] == starts["pcss"]["initial_projection_sha256"]
            and starts["j0"]["initial_projection_sha256"] is None
            and starts["j0"]["initial_decoder_sha256"] is None and starts["j1"]["initial_decoder_sha256"] is None,
            "Phase 5 three-arm native or auxiliary initialization differs")
    raws = {a: jsonl(root / a / "steps.jsonl") for a in ARMS}
    rows = raws["pcss"]
    require(all(len(v) == 105 and v[20]["images"] == 28 and all(x["amp_skips"] == 0 and x["adamw_calls"] == 1
                                                              for x in v) for v in raws.values())
            and rows[0]["normal_images"] == 0 and rows[12]["normal_images"] > 0 and rows[20]["normal_images"] > 0
            and all(r["n_bn_unchanged"] is True for r in rows if r["normal_images"])
            and any(row["normal_images"] == 0 and row["decoder_updates"] > 0 for row in rows),
            "Trial lacks real empty, active, tail, post-active-empty or finite one-update evidence")
    used = {a: {"checkpoint_bytes": (root / a / "checkpoints/E005.pt").stat().st_size,
                "allocated_bytes": max(r["peak_allocated_bytes"] for r in values),
                "reserved_bytes": max(r["peak_reserved_bytes"] for r in values)} for a, values in raws.items()}
    checkpoints = sum(41 * (math.ceil(x["checkpoint_bytes"] / 2**20) + 2) * 2**20 for x in used.values())
    packet_floor = pilot_packets.MAX_EPOCH_BYTES + pilot_packets.MIN_FREE_BYTES
    # The archived attempts measured about 8 MiB of J0 logs and VAL by E94. This leaves room for all arms and reporting.
    evidence_allowance = 512 * 2**20
    estimate = checkpoints + packet_floor + evidence_allowance
    actual = shutil.disk_usage(base).free
    require(actual >= estimate, "Fresh formal capacity is below three-arm measured budget")
    write_json_exclusive(base / "SMOKE_PASS.json", {"status": "PASS", "seed": 42, "test_accesses": 0,
        "config_sha256": sha256(base / "CONFIG.json"), "source_sha256": marker["source_sha256"],
        "arm_done_sha256": {a: sha256(root / a / "DONE.json") for a in ARMS},
        "trial_resources": used, "projected_formal_required_bytes": estimate, "available_bytes": actual,
        "capacity_components": {"checkpoints": checkpoints, "packet_generation_floor": packet_floor,
                                "logs_val_and_report_reserve": evidence_allowance}})
    candidates = {}
    for a, branch, start in (("j1", "supcon", 8), ("pcss", "pcss", 24)):
        initial, later = [ratio_support(pilot_run.json_read(root / a / f"GRADIENT_E{e:03d}.json"), branch, start)
                          for e in (0, 5)]
        adjusted = initial["above_two"] >= 3 and later["above_two"] >= 3 and later["negative"] >= 2
        candidates[branch] = {"e0": initial, "e5": later, "initial": start, "selected": start // 2 if adjusted else start}
    return candidates


def flag(base, stage, arm, code):
    root = base / stage
    done, hold = (root / arm / f"{k}.json" for k in ("DONE", "HOLD"))
    path = done if code == 0 and done.is_file() else hold if hold.is_file() else None
    if stage == "formal":
        write_json_exclusive(base / f"FORMAL_EXIT_{arm}.json", {"arm": arm, "returncode": code,
            "status": "TRAIN_COMPLETE" if code == 0 and path == done else "HOLD",
            "terminal_file": path.name if path else None, "terminal_sha256": sha256(path) if path else None,
            "finished_at": pilot_run.now()})
    return code == 0 and path == done


def sequential(base, mode, arms=ARMS):
    root = base / mode
    root.mkdir(exist_ok=False)
    status = {}
    for arm in arms:
        print(f"{pilot_run.now()} launch {mode} {arm}", flush=True)
        with (root / f"{arm}.stdout.log").open("xb") as out, (root / f"{arm}.stderr.log").open("xb") as err:
            process = subprocess.run([sys.executable, "-B", "-u", "-m", "tools.pcss_phase5.run", "worker",
                                      str(base), mode, arm], cwd=SOURCE, stdout=out, stderr=err, check=False)
        status[arm] = process.returncode
        if not flag(base, mode, arm, process.returncode):
            status[arm] = process.returncode or 1
            break
    write_json_exclusive(base / f"{mode.upper()}_EXIT.json", status)
    require(set(status) == set(arms) and not any(status.values()), f"Phase 5 {mode} incomplete: {status}")


def recovery_probe(base):
    from tools.pcss_v04.train_packets import _train_index
    from .model import initialize
    from .runtime import enter_epoch, restore, update
    import torch

    marker, config = read_config(base, formal=False)
    closed = base / "smoke" / "pcss"
    arm_binding = binding(base, marker, config, "smoke", "pcss")
    saved = pilot_run.json_read(closed / "checkpoints/E005.receipt.json")
    scratch_owner = base / "resume_probe"
    scratch_owner.mkdir(exist_ok=False)
    scratch = pilot_run.set_scratch(scratch_owner)
    os.chdir(scratch / "tmp")
    vals, _ = approved_val(config)
    guard = pilot_run.PilotIO(scratch_owner, vals)
    with guard.scope():
        idx = _train_index()
        proof = []
        for _ in range(2):
            adapter, _ = initialize("pcss", config)
            state = restore(closed, adapter, arm_binding, saved)
            require(state["step"] == 105 and state["epoch"] == 5, "Wrong trial recovery point")
            enter_epoch(adapter, 6)
            packet, selected = prepared_packet(load_fixture(base, 106), "pcss", idx)
            row = update(adapter, packet, "pcss", config, 106, selected, progress={}, smoke=True)
            from tools.exp18.checkpoint import _tree, state_hash
            proof.append({"source_state": state, "native_batch_sha256": row["native_batch_sha256"],
                          "step": row["step"], "adamw_calls": row["adamw_calls"], "amp_skips": row["amp_skips"],
                          "weighted_loss": row["loss"],
                          "master_sha256": state_hash(_tree(adapter.model.state_dict(), native=True)),
                          "ema_sha256": state_hash(_tree(adapter.ema.ema.state_dict(), native=True))})
            del adapter, packet
            torch.cuda.empty_cache()
        require(proof[0] == proof[1] and proof[0]["step"] == 106 and proof[0]["adamw_calls"] == 1
                and proof[0]["amp_skips"] == 0, "Independent E5 reloads did not reproduce the next real update")
        write_json_exclusive(scratch_owner / "RESUME_PROOF.json", {"status": "PASS", "reloaded_twice": proof, "TEST": 0})


def supervise(base, commit, bundle):
    marker = seal_input(base, commit, bundle)
    build_fixtures(base, marker)
    sequential(base, "smoke")
    with (base / "RESUME_PROBE.log").open("xb") as log:
        subprocess.run([sys.executable, "-B", "-u", "-m", "tools.pcss_phase5.run", "recovery-probe", str(base)],
                       cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT, check=True)
    candidates = trials(base, marker)
    triggers = [name for name, row in candidates.items() if row["initial"] != row["selected"]]
    change = next((name for name in ("pcss", "supcon") if name in triggers), None)
    edits = {name: entry["selected"] if change == name else entry["initial"] for name, entry in candidates.items()}
    recheck = {}
    if change:
        root = base / "recheck"
        root.mkdir(exist_ok=False)
        affected = ("pcss",) if change == "pcss" else ("j1", "pcss")
        write_json_exclusive(base / "RECHECK_PROFILE.json", {**edits, "arms": list(affected), "change": change,
            "smoke_pass_sha256": sha256(base / "SMOKE_PASS.json")})
        for arm in affected:
            with (root / f"{arm}.stdout.log").open("xb") as stdout, (root / f"{arm}.stderr.log").open("xb") as stderr:
                subprocess.run([sys.executable, "-B", "-u", "-m", "tools.pcss_phase5.run", "worker",
                                str(base), "recheck", arm], cwd=SOURCE, stdout=stdout, stderr=stderr, check=True)
            done = root / arm / "DONE.json"
            require(pilot_run.json_read(done)["effective_updates"] == 21, "Fixed half-weight recheck is incomplete")
            recheck[arm] = sha256(done)
        chosen_arm = "pcss" if change == "pcss" else "j1"
        latest = ratio_support(pilot_run.json_read(root / chosen_arm / "GRADIENT_E000.json"), change, edits[change])
        require(latest["above_two"] <= 2, "Authorized half-weight still dominates in the isolated recheck")
    write_json_exclusive(base / "TRAINING_PROFILE.json", {"status": "FROZEN",
        "smoke_pass_sha256": sha256(base / "SMOKE_PASS.json"), **edits, "proto_fp32": marker["profile"]["proto_fp32"],
        "semantic_precision": marker["profile"].get("semantic_precision"),
        "decision": candidates, "changed_factor": change, "recheck": recheck})
    sequential(base, "formal")


def optional_comparison(base, commit, bundle):
    require(base == OPTIONAL_BASE, "Only one fresh λ12 run directory is authorized")
    gate = pilot_run.json_read(OPTIONAL_GATE)
    require((gate["status"], gate["arm"], gate["factor"], gate["from_weight"], gate["to_weight"],
             gate["seed"], gate["test_accesses"]) == ("APPROVED", "pcss", "pcss", 24, 12, 42, 0),
            "Optional comparison must change only PCSS 24 to 12")
    core, report = (Path(gate[key]).resolve(strict=True) for key in ("core_run", "core_report"))
    require((core / "admission_recovery/EXIT_CODE").read_text().strip() == "0"
            and sha256(core / "CONFIG.json") == gate["core_config_sha256"]
            and sha256(core / "TRAINING_PROFILE.json") == gate["core_training_profile_sha256"]
            and sha256(report / "summary.json") == gate["core_report_summary_sha256"]
            and sha256(report / "SHA256SUMS") == gate["core_report_manifest_sha256"]
            and pilot_run.json_read(report / "summary.json")["status"] == "COMPLETE"
            and set(gate["core_done_sha256"]) == set(ARMS),
            "Optional comparison requires the same explicitly verified complete three-arm core")
    for name, expected in gate["core_done_sha256"].items():
        done = core / "formal" / name / "DONE.json"
        contents = pilot_run.json_read(done)
        require(sha256(done) == expected and contents["status"] == "TRAIN_COMPLETE"
                and (contents["effective_updates"], contents["val_passes"], contents["amp_skips"],
                     contents["TEST"]) == (4200, 160, 0, 0), f"Core {name} was not closed")
    fixed = pilot_run.json_read(core / "TRAINING_PROFILE.json")
    reference = pilot_run.json_read(core / "CONFIG.json")["profile"]
    require((fixed["supcon"], fixed["pcss"]) == (8, 24) and reference == profile()
            and all(fixed[key] == value for key, value in gate["shared_precision"].items()),
            "Core training inputs, precision or weight differ")
    with (base / "OPTIONAL_GATE.json").open("xb") as stream:
        stream.write(OPTIONAL_GATE.read_bytes())
    marker = seal_input(base, commit, bundle, optional=gate)
    build_fixtures(base, marker)
    sequential(base, "smoke", ("pcss",))
    owned = base / "smoke" / "pcss"
    closed = pilot_run.json_read(owned / "DONE.json")
    start = pilot_run.json_read(owned / "START.json")
    native = pilot_run.json_read(core / "formal" / "pcss" / "START.json")
    keys = ("initial_native_state_sha256", "initial_projection_sha256", "initial_decoder_sha256",
            "evaluator_sha256", "semantic_precision", "proto_fp32", "supcon_weight")
    rows = jsonl(owned / "steps.jsonl")
    require(all(start[k] == native[k] for k in keys) and start["pcss_weight"] == 12
            and closed["status"] == "TRAIN_COMPLETE"
            and (closed["effective_updates"], closed["val_passes"], closed["amp_skips"], closed["TEST"]) == (105, 4, 0, 0)
            and len(rows) == 105 and all(row["adamw_calls"] == 1 and row["amp_skips"] == 0
                                        and (not row["normal_images"] or row["n_bn_unchanged"] is True) for row in rows)
            and (owned / "checkpoints/E001.receipt.json").is_file(),
            "Optional λ12 Smoke initialization, numerical or auxiliary identity differs")
    checkpoint_bytes = (owned / "checkpoints/E005.pt").stat().st_size
    checkpoint_allowance = 41 * (math.ceil(checkpoint_bytes / 2**20) + 2) * 2**20
    packet_floor = pilot_packets.MAX_EPOCH_BYTES + OPTIONAL_PACKET_RESERVE
    report_allowance = 512 * 2**20
    estimate = checkpoint_allowance + packet_floor + report_allowance
    available = shutil.disk_usage(base).free
    require(available >= estimate, "Insufficient space for the independently archived λ12 arm")
    write_json_exclusive(base / "SMOKE_PASS.json", {"status": "PASS", "seed": 42, "test_accesses": 0,
        "config_sha256": sha256(base / "CONFIG.json"), "source_sha256": marker["source_sha256"],
        "arm_done_sha256": {"pcss": sha256(owned / "DONE.json")}, "projected_formal_required_bytes": estimate,
        "available_bytes": available, "capacity_components": {"checkpoints": checkpoint_allowance,
            "packet_generation_floor": packet_floor, "logs_val_and_report_reserve": report_allowance},
        "trial_resources": {"pcss": {"checkpoint_bytes": checkpoint_bytes,
            "allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
            "reserved_bytes": max(row["peak_reserved_bytes"] for row in rows)}}})
    write_json_exclusive(base / "TRAINING_PROFILE.json", {"status": "FROZEN", "supcon": 8, "pcss": 12,
        "smoke_pass_sha256": sha256(base / "SMOKE_PASS.json"), **gate["shared_precision"],
        "changed_factor": "pcss", "gate_sha256": sha256(base / "OPTIONAL_GATE.json")})
    sequential(base, "formal", ("pcss",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    parent = modes.add_parser("supervise")
    parent.add_argument("base", type=Path)
    parent.add_argument("commit")
    parent.add_argument("bundle")
    option = modes.add_parser("optional")
    option.add_argument("base", type=Path)
    option.add_argument("commit")
    option.add_argument("bundle")
    child = modes.add_parser("worker")
    child.add_argument("base", type=Path)
    child.add_argument("stage", choices=("smoke", "formal", "recheck"))
    child.add_argument("arm", choices=ARMS)
    recovery = modes.add_parser("recovery-probe")
    recovery.add_argument("base", type=Path)
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    require(args.base == base == SOURCE.parent and re.fullmatch(r"/root/p5h200_[a-z0-9_]+", str(base)),
            "Phase 5 execution is outside the independent owned source")
    if args.command == "worker":
        worker(base, args.stage, args.arm)
    elif args.command == "recovery-probe":
        recovery_probe(base)
    elif args.command == "optional":
        optional_comparison(base, args.commit, args.bundle)
    else:
        supervise(base, args.commit, args.bundle)
