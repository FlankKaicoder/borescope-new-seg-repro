"""Preregistered RTX 3080 Ti engineering scope. No framework imports here."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

from .common import digest, require, sha256
from .protocol import ARMS

STEP_INDEX = "results/exp18_cpu/full_replay_20261128/full_audit/steps.csv"
ACTIVITY = "results/exp18_cpu/full_replay_20261128/cohort_profile/activity.csv"
STEP_SHA = "3283f8b0c61945fe76080dc899ca467d0af5dd796ee64a6516d8942df0d3438d"
ACTIVITY_SHA = "6990019e328aa3834be68818cdfa9bbc84c6393427d4dfb586db27f8e7e6f78a"
ARCHIVE_SHA = "2b37f87c1972689b6d59bbbf41269d386b0cba4bfde2f87b05550f52ce5aacab"
PREFIX = "root/autodl-tmp/exp17_j2_repaired_seed42/epoch_cache/epoch_098/"
BASE_V2 = "7b72c2570e2b7d04e927d69b31d40be444341d5e"
ROOT = Path("/root/autodl-tmp/exp18_gpu_engineering_v2")
GIB = 1024**3
MEMORY_MARGIN = GIB
ENGINEERING_BYTES = 24 * GIB
DISK_RESERVE = 8 * GIB
PACKET_LIMIT = 128 * 1024**2
PACKET_SCHEMA = "EXP18_3080TI_FROZEN_TRAIN_PACKET_V1"
CASES = ((2071, 32, 44, 0, 0, ARMS), (2079, 28, 54, 6, 6, ARMS),
         (2064, 32, 63, 9, 12, ARMS[1:]), (984, 32, 112, 0, 0, ARMS),
         (932, 32, 88, 13, 15, ARMS[1:]), (355, 32, 46, 16, 18, ARMS[1:]),
         (2129, 32, 79, 14, 25, ARMS[1:]))
CACHED = {
    2064: ("batch_005.pt", 45120725, "689911cd19fb15ada97ba478f7d278003bf73d8eb275e1b067ffe9a55fb43ec0"),
    2071: ("batch_012.pt", 44920021, "825d0a538edd27fe1b0f33f2be248f18784ef1952dc493097e2b05daeb8521fe"),
    2079: ("batch_020.pt", 39460181, "ebe34bc39805f29c1e6c4c3e276e1822f118f26ebc7e84e33e8d3bc57d32b2b2"),
}
LIMITS = {
    "A": 17, "N": 10, "joint_backward": 17, "model": 3, "COCO_load": 3,
    "stride_forward": 3, "prepared_packet_load": 7, "cuda_init": 1, "component_autograd": 0,
    "optimizer_update": 0, "VAL": 0, "TEST": 0,
}
FP32_LIMITS = {**LIMITS, "A": 20, "N": 10, "joint_backward": 18,
               "component_autograd": 32, "prepared_packet_load": 3}
FP32_STEPS = (2071, 2064, 2079)
FP32_J1_LIMITS = {**FP32_LIMITS, "A": 2, "N": 0, "component_autograd": 6, "joint_backward": 0,
                   "model": 1, "COCO_load": 1, "stride_forward": 1, "prepared_packet_load": 1}
FIXED_TAL_LIMITS = {**FP32_J1_LIMITS, "component_autograd": 3, "yolo_loss": 3, "TAL": 4}
FIXED_TARGETS_LIMITS = {**FIXED_TAL_LIMITS, "component_autograd": 2, "yolo_loss": 2,
                        "TAL": 1, "frozen_assigner_replay": 1}
LAMBDA_PREP_LIMITS = {"historical_A_packet_load": 4, "epoch_rebuild": 0, "prepared_packet_save": 4,
                      "CUDA": 0, "model": 0, "VAL": 0, "TEST": 0}
LAMBDA_LIMITS = {**FP32_J1_LIMITS, "A": 24, "N": 24, "component_autograd": 72,
                 "prepared_packet_load": 6, "J1_load": 3, "snapshot_restore": 24, "EMA_clone": 1,
                 "EMA_update": 0, "train": 0}
SHORT_RESTORE_LIMITS = {**LIMITS, "A": 12, "N": 6, "joint_backward": 12, "optimizer_update": 12,
                        "prepared_packet_load": 3, "EMA_clone": 3, "EMA_update": 12,
                        "checkpoint_save": 15, "checkpoint_readback": 15, "checkpoint_restore": 3,
                        "train": 0}
COLD_RESTORE_LIMITS = {**SHORT_RESTORE_LIMITS, "A": 4, "N": 3, "joint_backward": 4, "optimizer_update": 4,
                       "EMA_update": 4, "cuda_init": 3, "prepared_packet_load": 4, "checkpoint_save": 4,
                       "checkpoint_readback": 4, "checkpoint_restore": 2, "interrupt": 2, "retire": 1}
STAGES = ("prepare_train", "amp_smoke", "fp32_numerical", "fp32_j1_diagnostic", "fp32_fixed_tal",
          "fp32_fixed_targets", "prepare_lambda_train", "calibrate_amp", "short_restore", "v2_cold_restore")


def case_schedule():
    """Keep one model resident; use the frozen case order within each arm."""
    return [(step, arm) for arm in ARMS for step, _, _, _, _, arms in CASES if arm in arms]


def frozen_case_rows(repository, cases, cached):
    repository = Path(repository)
    require(sha256(repository / STEP_INDEX) == STEP_SHA and sha256(repository / ACTIVITY) == ACTIVITY_SHA,
            "Frozen step or activity index SHA changed")
    with (repository / STEP_INDEX).open(encoding="utf-8", newline="") as f:
        index = list(csv.DictReader(f))
    with (repository / ACTIVITY).open(encoding="utf-8", newline="") as f:
        activity = list(csv.DictReader(f))
    require(len(index) == len(activity) == 4200, "Incomplete frozen ledgers")
    for pos, (native, match) in enumerate(zip(index, activity, strict=True), 1):
        require(int(native["step"]) == int(match["step"]) == pos
                and native["matching_sha256"] == match["matching_sha256"]
                and native["record_sha256"] == match["record_sha256"], "Ledgers differ")
    output = []
    for step, images, targets, n, selected, arms in cases:
        native, match = index[step-1], activity[step-1]
        require(int(native["images"]) == images and int(native["augmented_targets"]) == targets
                and int(match["N_replays"]) == n and int(match["S"]) == selected, "Stress-case identity differs")
        packet = cached.get(step)
        source = ({"kind": "R5_CACHE", "member": PREFIX + packet[0], "bytes": packet[1], "sha256": packet[2]}
                  if packet else {"kind": "REBUILD_EPOCH"})
        row = {**native, "step": step, "epoch": int(native["epoch"])-1, "batch_index": int(native["batch_index"]),
               "images": images, "augmented_targets": targets, "N_images": n, "S": selected,
               "arms": list(arms), "source": source}
        output.append(row)
    require(max(int(r["N_replays"]) for r in activity) == 16 and max(int(r["S"]) for r in activity) == 25
            and max(int(r["augmented_targets"]) for r in index) == 112, "Ledger extrema differ")
    require(max(int(r["augmented_targets"]) for r, a in zip(index, activity, strict=True)
                if int(a["N_replays"]) >= 12) == 88, "Combined stress case differs")
    return output


def case_profile(repository):
    output = frozen_case_rows(repository, CASES, CACHED)
    require(sum(len(c["arms"]) for c in output) == LIMITS["A"]
            and sum(sum(a != "j1" and c["S"] > 0 for a in c["arms"]) for c in output) == LIMITS["N"],
            "Smoke call matrix exceeds limits")
    return {"schema": "EXP18_3080TI_AMP_DRAFT_V1", "authorization": "NOT_GRANTED", "base_v2": BASE_V2,
            "scientific_profile": "H200", "seed": 42, "lambda_state": None, "diagnostic_lambda": 1.,
            "formal_training_authorized": False, "ledgers": {"steps_sha256": STEP_SHA,
            "activity_sha256": sha256(repository / ACTIVITY)}, "r5_archive_sha256": ARCHIVE_SHA,
            "memory_margin_bytes": MEMORY_MARGIN, "packet_limit_bytes": PACKET_LIMIT,
            "limits": LIMITS.copy(), "cases": output}


def require_digest(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Expected a lowercase SHA-256")
    return value


def fp32_profile(amp_profile):
    """Bind the numerical matrix before acquiring a CUDA context."""
    return {"schema": "EXP18_FP32_NUMERICAL_V1", "amp_profile_sha256": digest(amp_profile),
            "steps": list(FP32_STEPS), "arms": list(ARMS), "precisions": ["fp32", "amp"],
            "aa": {"step": 2064, "arm": "a1_true", "N": "original_A_in_frozen_N_slots"},
            "bn_vjp_modules": ["model.0.bn", "model.16.cv2.bn"], "bn_vjp_input_slice": [2, 4, 4],
            "diagnostic_lambda": 1., "lambda_state": None, "formal_training_authorized": False,
            "limits": FP32_LIMITS.copy(), "allocated_cap_bytes": 18 * GIB,
            "reserved_and_device_cap_bytes": 20 * GIB, "memory_margin_bytes": GIB,
            "max_output_bytes": 2 * GIB,
            "tolerance": {"fp32_joint_relative_l2": 1e-4, "loss_relative": .01,
                          "gradient_relative_l2": .05, "gradient_cosine": .99}}


def fp32_j1_profile(amp_profile):
    original = fp32_profile(amp_profile)
    return {"schema": "EXP18_FP32_J1_DIAGNOSTIC_V1", "step": 2071, "arm": "j1", "precisions": ["fp32", "amp"],
            "components": ["yolo", "supcon8", "joint"], "amp_profile_sha256": digest(amp_profile),
            "numerical_profile_sha256": digest(original), "limits": FP32_J1_LIMITS.copy(),
            "max_output_bytes": original["max_output_bytes"], "memory_margin_bytes": original["memory_margin_bytes"],
            "tolerance": original["tolerance"], "lambda_state": None, "formal_training_authorized": False}


def fixed_tal_profile(amp_profile):
    j1 = fp32_j1_profile(amp_profile)
    return {"schema": "EXP18_FP32_FIXED_TAL_V1", "step": 2071, "arm": "j1", "precisions": ["fp32", "amp"],
            "amp_profile_sha256": digest(amp_profile), "j1_profile_sha256": digest(j1),
            "fixed_fields": ["foreground_mask", "target_gt_index"], "target_scores": "native_per_precision_on_fixed_edges",
            "limits": FIXED_TAL_LIMITS.copy(), "tolerance": j1["tolerance"], "memory_margin_bytes": j1["memory_margin_bytes"],
            "max_output_bytes": j1["max_output_bytes"], "lambda_state": None, "formal_training_authorized": False}


def fixed_targets_profile(amp_profile):
    prior = fixed_tal_profile(amp_profile)
    profile = {k: prior[k] for k in ("step", "arm", "precisions", "amp_profile_sha256", "tolerance",
                                     "memory_margin_bytes", "max_output_bytes", "lambda_state", "formal_training_authorized")}
    return {**profile, "schema": "EXP18_FP32_FIXED_TARGETS_V1", "fixed_tal_profile_sha256": digest(prior),
            "limits": FIXED_TARGETS_LIMITS.copy(),
            "target_scores": "shared_fp32_at_bce_and_box_loss",
            "regression": "shared_fp32_boxes_and_verified_grid_and_dfl_targets"}


def read_bound_json(path, expected):
    path = Path(path)
    heldout = {"val", "validation", "val_restored", "val_split", "test", "test_split", "testing_split"}
    names = {part.casefold() for candidate in (path, path.resolve()) for part in candidate.parts}
    require(not names & heldout, "Bound TRAIN input intersects a held-out path")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == require_digest(expected), "Bound file SHA changed")
    return json.loads(raw)


class Permit:
    """A verified in-process capability, separate from the frozen CPU protocol."""

    def __init__(self, approval, approval_sha, *, stage, profile, code, output):
        require(stage in STAGES, "Unknown engineering stage")
        require(approval is not None and approval_sha is not None, "Independent engineering approval is required")
        self.document = read_bound_json(approval, approval_sha)
        self.sha256 = approval_sha
        self.stage = stage
        self.output = Path(output).resolve()
        d = self.document
        require(d.get("schema") == "EXP18_ENGINEERING_APPROVAL_V1" and d.get("stage") == stage
                and d.get("decision") == "APPROVED_ENGINEERING_ONLY" and d.get("formal_training_authorized") is False
                and "lambda_state" in d and d["lambda_state"] is None and d.get("profile_sha256") == digest(profile)
                and d.get("code_commit") == code and d.get("output") == str(self.output),
                "Approval does not bind this stage/code/cases/output")
        require(Path(output).absolute() == self.output and self.output.is_relative_to(ROOT)
                and self.output != ROOT and not ROOT.is_symlink(), "Engineering output escaped its isolated root")
        expected = {"amp_smoke": LIMITS, "fp32_numerical": FP32_LIMITS, "fp32_j1_diagnostic": FP32_J1_LIMITS,
                    "fp32_fixed_tal": FIXED_TAL_LIMITS, "fp32_fixed_targets": FIXED_TARGETS_LIMITS,
                    "prepare_lambda_train": LAMBDA_PREP_LIMITS, "calibrate_amp": LAMBDA_LIMITS,
                    "short_restore": SHORT_RESTORE_LIMITS, "v2_cold_restore": COLD_RESTORE_LIMITS,
                    "prepare_train": {"historical_A_packet_load": 3, "epoch_rebuild": 4,
                    "prepared_packet_save": 7, "CUDA": 0, "model": 0, "VAL": 0, "TEST": 0}}
        require(d.get("limits") == expected[stage], "Engineering limits differ")
        g0 = self._receipt("g0_revision", "G0_R_ENGINEERING_PASS")
        fs = self._receipt("linux_filesystem", "LINUX_STORAGE_PROBE_PASS")
        require(g0.get("code_commit") == code and g0.get("gpu_uuid") == d.get("gpu_uuid")
                and g0.get("output_mount") == fs.get("output_mount")
                and type(g0.get("project_free_bytes")) is int
                and g0["project_free_bytes"] >= ENGINEERING_BYTES + DISK_RESERVE
                and type(g0.get("output_inode_bound")) is int and g0["output_inode_bound"] > 0
                and type(g0.get("project_free_inodes")) is int and g0["project_free_inodes"] >= g0["output_inode_bound"],
                "G0-R checkout, quota or mount evidence differs")
        mount = Path(g0["output_mount"]).resolve(strict=True)
        require(self.output.is_relative_to(mount), "Permit changes the audited filesystem")
        parent = next(p for p in self.output.parents if p.exists())
        require(parent.stat().st_dev == mount.stat().st_dev, "Permit crosses the audited filesystem")
        import shutil
        require(shutil.disk_usage(parent).free >= ENGINEERING_BYTES + DISK_RESERVE,
                "Engineering filesystem has insufficient current headroom")
        if stage != "prepare_train":
            spec = d.get("train_packets", {})
            require(spec.get("path") and require_digest(spec.get("sha256")), "Unbound TRAIN packet manifest")
        if stage in ("fp32_numerical", "calibrate_amp", "short_restore", "v2_cold_restore"):
            prior = self._receipt("amp_feasibility", "AMP_FEASIBILITY_PASS")
            reference = self._receipt("amp_smoke_reference", "AMP_FEASIBILITY_PASS")
            require(prior.get("train_manifest_sha256") == spec["sha256"]
                    and prior.get("profile_sha256") == profile["amp_profile_sha256"]
                    and prior.get("completed_case_files") == prior.get("fixed_case_count") == len(reference.get("cases", ())) == 17
                    and prior.get("evidence", {}).get("smoke.json") == d["amp_smoke_reference"]["sha256"]
                    and prior.get("approval_sha256") == reference.get("approval_sha256"),
                    "AMP feasibility does not cover the bound TRAIN identity")
        if stage in ("prepare_lambda_train", "calibrate_amp"):
            require(spec["sha256"] == profile["smoke_train_manifest_sha256"], "Original TRAIN seal differs")
        if stage == "calibrate_amp":
            receipt = self._receipt("lambda_packets", "PREPARED_LAMBDA_TRAIN_PASS")
            require(receipt.get("profile_sha256") == digest(profile)
                    and receipt.get("smoke_train") == spec, "Prepared lambda TRAIN seal differs")
        if stage == "short_restore":
            prior = self._receipt("lambda_audit", "AMP_LAMBDA_CANDIDATE_PENDING_REVIEW")
            candidate = self._receipt("lambda_result", "AMP_LAMBDA_CANDIDATE_PENDING_REVIEW")
            require(spec["sha256"] == profile["train_manifest_sha256"]
                    and prior.get("profile_sha256") == candidate.get("profile_sha256") == profile["lambda_profile_sha256"]
                    and prior.get("case_count") == 24 and prior.get("cpu_only_candidate_recheck") is True
                    and prior.get("evidence", {}).get("lambda_result.json") == d["lambda_result"]["sha256"]
                    and prior.get("candidate") == candidate.get("candidate")
                    and candidate["candidate"]["candidate_lambda"] == d.get("candidate_lambda") == profile["candidate_lambda"]
                    and candidate.get("lambda_state") is None and prior.get("lambda_state") is None,
                    "Approved temporary coefficient differs from sealed calibration")
        if stage == "v2_cold_restore":
            previous = self._receipt("short_verification", "AMP_SHORT_RESTORE_PASS_PENDING_REVIEW")
            require(d["short_verification"]["sha256"] == profile["short_verification_sha256"]
                    and previous["train_manifest"] == spec
                    and previous["candidate_lambda"] == d.get("candidate_lambda") == profile["candidate_lambda"]
                    and previous["lambda_state"] is None and previous["formal_training_authorized"] is False
                    and previous["same_process_replay_scope"] is True,
                    "Cold probe must bind the sealed short-run evidence and candidate")
        if stage == "fp32_j1_diagnostic":
            hold = self._receipt("numerical_hold", "FP32_NUMERICAL_HOLD")
            require(hold.get("profile_sha256") == profile["numerical_profile_sha256"]
                    and hold.get("train_manifest_sha256") == spec["sha256"], "Bound numerical HOLD differs")
            for name, filename in (("historical_pair", "pair_2071_j1.json"), ("historical_fp32", "case_2071_j1_fp32.json"),
                                   ("historical_amp", "case_2071_j1_amp.json")):
                binding = d.get(name, {})
                require(binding.get("path") and hold.get("evidence", {}).get(filename) == binding.get("sha256"),
                        "Historical diagnostic identity differs: " + name)
                previous = read_bound_json(binding["path"], binding["sha256"])
                require(previous.get("step") == 2071 and previous.get("arm") == "j1", "Historical diagnostic selected another case")
        if stage == "fp32_fixed_tal":
            prior = self._receipt("j1_audit", "FP32_NUMERICAL_HOLD")
            previous = self._receipt("j1_result", "FP32_NUMERICAL_HOLD")
            require(prior.get("diagnostic_complete") is True and previous.get("diagnostic_complete") is True
                    and prior.get("profile_sha256") == previous.get("profile_sha256") == profile["j1_profile_sha256"]
                    and prior.get("packet_manifest_sha256") == spec["sha256"]
                    and prior.get("evidence", {}).get("diagnostic.json") == d["j1_result"]["sha256"]
                    and previous.get("step") == 2071 and previous.get("arm") == "j1",
                    "Fixed TAL did not bind the completed 2071 diagnostic")
        if stage == "fp32_fixed_targets":
            prior = self._receipt("fixed_tal_audit", "FP32_NUMERICAL_HOLD")
            previous = self._receipt("fixed_tal_result", "FP32_NUMERICAL_HOLD")
            require(prior.get("diagnostic_complete") is True and previous.get("diagnostic_complete") is True
                    and prior.get("frozen_FP32_assignment_contents_verified") is True
                    and prior.get("profile_sha256") == previous.get("profile_sha256") == profile["fixed_tal_profile_sha256"]
                    and prior.get("packet_manifest_sha256") == spec["sha256"]
                    and prior.get("evidence", {}).get("fixed_tal.json") == d["fixed_tal_result"]["sha256"]
                    and previous.get("step") == 2071 and previous.get("arm") == "j1",
                    "Fixed targets did not bind the completed fixed TAL diagnostic")

    def _receipt(self, name, status):
        row = self.document.get(name, {})
        require(isinstance(row.get("path"), str), "Missing gate evidence: " + name)
        result = read_bound_json(row["path"], row.get("sha256"))
        require(result.get("status") == status, "Prerequisite has not passed: " + name)
        return result


class Budget:
    def __init__(self, limits=LIMITS, *, reserve=None):
        self.limits, self.counts = dict(limits), Counter()
        self.reserve = reserve

    def take(self, name):
        require(name in self.limits and self.counts[name] < self.limits[name], "Operation budget exhausted: " + name)
        self.counts[name] += 1
        if self.reserve is not None:
            self.reserve(name, self.counts[name])


def memory_evidence(*, total, free_before, sampled_minimum_free, peak_allocated, peak_reserved,
                    margin=MEMORY_MARGIN):
    numbers = (total, free_before, sampled_minimum_free, peak_allocated, peak_reserved, margin)
    require(all(type(n) is int and n >= 0 for n in numbers)
            and 0 < margin <= total and free_before <= total and sampled_minimum_free <= total
            and peak_allocated <= peak_reserved, "Invalid GPU memory telemetry")
    return {"total": total, "free_before": free_before, "sampled_minimum_free": sampled_minimum_free,
            "peak_allocated": peak_allocated, "peak_reserved": peak_reserved, "margin": margin,
            "allocator_headroom": free_before - peak_reserved,
            "passes": sampled_minimum_free >= margin and free_before - peak_reserved >= margin}
