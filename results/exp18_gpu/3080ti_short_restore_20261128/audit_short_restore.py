"""Offline verify and seal the single retained AMP short recovery run."""

import base64
from collections import Counter
import json
import math
from pathlib import Path
import sys

from tools.exp18.amp_gate import case_profile, memory_evidence, read_bound_json
from tools.exp18.amp_packets import SealedPackets
from tools.exp18.amp_short_restore import ARMS, CONTENT, PACKETS, STATUS, short_profile
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.engineering3080 import checked_commit
from tools.exp18.storage_v2 import verify_receipt


base = Path("/root/autodl-tmp/exp18_gpu_engineering_v2")
out, control = base / "short_restore01", base / "short_restore01_control"
evidence = {}


def retain(path, label=None):
    root = control if path.is_relative_to(control) else out
    name = label or path.relative_to(root).as_posix()
    require(path.resolve(strict=True) == path and path.is_file() and name not in evidence,
            "Evidence path escaped or repeated")
    evidence[name] = path.read_bytes()
    return evidence[name]


def read(path):
    return json.loads(retain(path))


def jsonl(path):
    raw = retain(path)
    require(raw.endswith(b"\n"), "Truncated run ledger")
    return [json.loads(line) for line in raw.splitlines()]


repo = Path.cwd()
profile = short_profile(repo)
commit = checked_commit(repo)
approval = read(control / "short_restore_approval.json")
approval_sha = sha256(control / "short_restore_approval.json")
g0 = retain(control / "G0_R_SHORT_RESTORE_RECEIPT.json")
pre = read(control / "PREFLIGHT_RECEIPT.json")
claim = read(control / "RUN_CLAIM.json")
exit_row = read(control / "PROCESS_EXIT.json")
retain(control / "short_restore.log")
result = read(out / "short_result.json")
require(exit_row["returncode"] == 0 and not exit_row["hold_exists"] and not (out / "hold.json").exists()
        and exit_row["candidate_exists"] and result["status"] == STATUS
        and exit_row["cgroup_memory_events_before"] == exit_row["cgroup_memory_events_after"]
        and claim["output"] == approval["output"] == str(out)
        and claim["stage"] == approval["stage"] == "short_restore"
        and claim["approval_sha256"] == exit_row["approval_sha256"] == result["approval_sha256"] == approval_sha
        and claim["code_commit"] == approval["code_commit"] == result["code_commit"] == commit
        and claim["g0_sha256"] == approval["g0_revision"]["sha256"] == sha256(control / "G0_R_SHORT_RESTORE_RECEIPT.json")
        and claim["preflight_sha256"] == approval["preflight_sha256"] == sha256(control / "PREFLIGHT_RECEIPT.json")
        and result["profile_sha256"] == approval["profile_sha256"] == digest(profile)
        and result["candidate_lambda"] == approval["candidate_lambda"] == profile["candidate_lambda"]
        and result["lambda_state"] is approval["lambda_state"] is None
        and result["formal_training_authorized"] is approval["formal_training_authorized"] is False,
        "Process exit or result identity differs")
for name in ("amp_feasibility", "amp_smoke_reference", "lambda_result", "lambda_audit", "linux_filesystem"):
    binding = approval[name]
    read_bound_json(binding["path"], binding["sha256"])
require(verify_receipt(Path(pre["weight"]["path"]).parent,
                       {**pre["weight"], "file": Path(pre["weight"]["path"]).name}) == Path(pre["weight"]["path"]),
        "COCO source identity differs")
manifest = approval["train_packets"]
packets = SealedPackets(manifest["path"], manifest["sha256"], case_profile(repo), steps=PACKETS)
require([packets.receipts[step] for step in PACKETS] == pre["packets"], "TRAIN packet receipt changed")
require(claim["read_only_prelaunch"]["device"] == pre["device"], "GPU quote differs from sealed preflight")

attempts = jsonl(out / "attempts.jsonl")
counts = Counter()
by_step = {}
for row in attempts:
    op = row["operation"]
    counts[op] += 1
    require(op in profile["limits"] and row["ordinal"] == counts[op] and row["approval_sha256"] == approval_sha,
            "Invocation ordinal or authorization differs")
    by_step.setdefault((row["arm"], row["pass"], row["logical_step"]), []).append(op)
require({name: counts[name] for name in profile["limits"]} == approval["limits"] == result["counts"] == profile["limits"],
        "Invocation counts differ")
require(by_step[None, "setup", 0] == ["prepared_packet_load"] * 3 + ["cuda_init"],
        "Packet or CUDA reservation sequence differs")

telemetry = jsonl(out / "memory.jsonl")
require(telemetry and all(row["free_before"] == pre["device"]["free"] and row["total"] == pre["device"]["total"]
        and row["margin"] == profile["memory_margin_bytes"] and row["passes"]
        and all(row[k] == v for k, v in memory_evidence(**{
            k: row[k] for k in ("total", "free_before", "sampled_minimum_free", "peak_allocated", "peak_reserved", "margin")
        }).items()) for row in telemetry), "Memory telemetry or threshold differs")


def memory_rows(rows):
    return {"peak_allocated": max(r["peak_allocated"] for r in rows),
            "peak_reserved": max(r["peak_reserved"] for r in rows),
            "min_sampled_free": min(r["sampled_minimum_free"] for r in rows),
            "min_allocator_headroom": min(r["allocator_headroom"] for r in rows)}


def valid_fingerprints(row):
    return set(row) == {*CONTENT, "bn", "full"} and all(
        len(val) == 64 and all(c in "0123456789abcdef" for c in val) for val in row.values())


arm_summary = {}
artifact_paths = set()
anchors = {}
for arm in ARMS:
    folder = out / arm
    arm_result = result["arms"][arm]
    active_arm = arm != "j1"
    require(Counter(by_step[arm, "setup", 0]) == Counter({"COCO_load": 1, "model": 1, "stride_forward": 1, "EMA_clone": 1})
            and by_step[arm, "continuous", 0] == ["checkpoint_save", "checkpoint_readback"]
            and by_step[arm, "restore", 2] == ["checkpoint_restore"]
            and arm_result["restored_at"] == 2 and arm_result["compared_at"] == 3,
            "Arm setup or restore sequence differs")
    restoration = read(folder / "restore.json")
    comparison = read(folder / "comparison.json")
    clean = {"match": True, "different_state_domains": [], "different_update_fields": []}
    require(restoration["comparison"] == comparison["restore"] == comparison["comparison"] == clean
            and arm_result["restore"] == arm_result["replay"] == clean
            and valid_fingerprints(restoration["expected"]) and valid_fingerprints(comparison["expected"])
            and restoration["expected"] == restoration["observed"]
            and comparison["expected"] == comparison["observed"] == arm_result["final_fingerprint"],
            "Restore or replay fingerprint differs")

    rows = []
    for segment, step in (("continuous", 1), ("continuous", 2), ("continuous", 3), ("replayed", 3)):
        row = read(folder / f"{segment}_{step}.json")
        spec = profile["steps"][step - 1]
        is_active = active_arm and step != 2
        expected = ["A"] + (["N"] if is_active else []) + [
            "joint_backward", "optimizer_update", "EMA_update", "checkpoint_save", "checkpoint_readback"]
        require(by_step[arm, segment, step] == expected
                and row["source_step"] == spec["step"] and row["input_record_sha256"] == spec["record_sha256"]
                and row["matching_sha256"] == spec["matching_sha256"] and row["global_update"] == step
                and row["head_active"] is is_active and row["head_active_updates"] == (int(step == 3) + 1 if active_arm else 0)
                and row["scale_before"] == row["scale_after"] == profile["precision"]["scale"]
                and all(math.isfinite(row[k]) for k in ("loss", "state_loss", "yolo_loss", "supcon_loss", "gradient_norm"))
                and row["gradient_norm"] > 0 and 0 < row["clip_coefficient"] <= 1,
                "Step identity, source, operation order, loss or scaler differs")
        for clipping in ("gradient_before_clip", "gradient_after_clip"):
            gradients = row[clipping]
            require(gradients["main"]["norm"] > 0
                    and gradients["state_head"]["present_tensors"] == int(is_active)
                    and all(gradients[domain]["nonfinite_elements"] == 0 for domain in ("main", "state_head")),
                    "Gradient domain, head activity or finiteness differs")
        require(row["gradient_after_clip"]["joint_norm"] <= 10.001
                and (row["head_before"] != row["head_after"]) is is_active,
                "Clip10 or empty-head freeze differs")
        phase_rows = [r for r in telemetry if (r["arm"], r["pass"], r["logical_step"]) == (arm, segment, step)]
        phases = ["A"] + (["N"] if is_active else []) + ["backward_unscale", "optimizer_ema", "capture", "end"]
        require([r["phase"] for r in phase_rows] == phases, "Step memory sampling phases differ")
        rows.append(row)
    require(rows[2] == rows[3] and arm_result["head_updates"] == (2 if active_arm else 0),
            "Replayed update measurements or EMA head clock differs")
    anchors[arm] = rows[0]

    checkpoints = arm_result["continuous"] + [arm_result["replayed"]]
    require(len(checkpoints) == 5 and restoration["anchor"] == checkpoints[2]
            and checkpoints[2]["state_sha256"] == restoration["expected"]["full"]
            and checkpoints[3]["state_sha256"] == checkpoints[4]["state_sha256"] == comparison["expected"]["full"],
            "Checkpoint anchor or replay state SHA differs")
    for index, receipt in enumerate(checkpoints):
        segment, update = ("continuous", index) if index < 4 else ("replayed", 3)
        checkpoint_dir = folder / segment
        require((out / receipt["directory"]) == checkpoint_dir and checkpoint_dir.resolve(strict=True) == checkpoint_dir
                and receipt["artifact_kind"] == "native_short_probe" and receipt["global_update"] == update
                and receipt["file"] == f"update_{update:06d}_r0.pt" and receipt["revision"] == 0,
                "Checkpoint ownership or position differs")
        path = verify_receipt(checkpoint_dir, receipt)
        raw = read(path.with_suffix(".commit.json"))
        require(path not in artifact_paths and raw == {k: v for k, v in receipt.items() if k != "directory"},
                "Checkpoint member count or commit receipt differs")
        artifact_paths.add(path)
    arm_summary[arm] = {"memory": memory_rows([r for r in telemetry if r["arm"] == arm]),
                        "head_updates": arm_result["head_updates"], "checkpoint_count": 5,
                        "checkpoint_bytes": sum(r["bytes"] for r in checkpoints),
                        "largest_checkpoint_bytes": max(r["bytes"] for r in checkpoints),
                        "losses": [r["loss"] for r in rows[:3]],
                        "gradient_norms": [r["gradient_norm"] for r in rows[:3]],
                        "empty_head_freeze": rows[1]["head_before"] == rows[1]["head_after"],
                        "restore_fingerprint": restoration["observed"]["full"],
                        "replay_fingerprint": comparison["observed"]["full"]}
    require(len({r["state_sha256"] for r in checkpoints[:4]}) == 4, "Continuous snapshots did not progress")
    if active_arm:
        require(rows[1]["head_before"] == rows[0]["head_after"] == rows[2]["head_before"],
                "State head did not remain frozen across the empty batch")

require(anchors["a1_true"]["head_before"] == anchors["a1_shuffled"]["head_before"]
        and all(anchors["a1_true"][channel] == anchors["a1_shuffled"][channel] == anchors["j1"][channel]
                for channel in ("yolo_loss", "supcon_loss", "input_record_sha256", "matching_sha256")),
        "First-batch native losses or auxiliary initialization differ across arms")
require(len(artifact_paths) == len(set(out.rglob("*.pt"))) == 15 and "torch" not in sys.modules,
        "Unexpected native payload or tensor import in audit")
total_bytes = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
require(total_bytes < profile["max_output_bytes"], "Output disk budget exceeded")
verification = {"status": STATUS, "code_commit": commit, "approval_sha256": approval_sha, "counts": result["counts"],
                "candidate_lambda": profile["candidate_lambda"], "lambda_state": None, "formal_training_authorized": False,
                "profile_sha256": digest(profile), "train_manifest": manifest, "output": str(out),
                "evidence": {name: __import__("hashlib").sha256(raw).hexdigest() for name, raw in evidence.items()},
                "memory": memory_rows(telemetry), "arms": arm_summary, "checkpoint_payloads": len(artifact_paths),
                "checkpoint_payload_bytes": sum(path.stat().st_size for path in artifact_paths), "output_bytes": total_bytes,
                "elapsed_seconds": exit_row["wall_seconds"], "verified_in_stdlib_only_process": True,
                "same_process_replay_scope": True}
receipt = control / "SHORT_RESTORE_VERIFICATION.json"
write_json_exclusive(receipt, verification)
retain(receipt)
print(json.dumps({name: base64.b64encode(raw).decode("ascii") for name, raw in evidence.items()}))
