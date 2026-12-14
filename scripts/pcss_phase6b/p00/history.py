"""Check approved V1 history metadata in pinned Git trees. No dataset or evaluator I/O."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
SUMMARY = ROOT / "results/pcss_phase6b/p00_history/summary.json"
FREEZE = "9991fcfcb9cf6c0ab8920ad7deadeed579ce5585"
RETRY = "4fd982f49fc949fd99f4dd121b77791d3060c649"
CLOSE = "4cc5383cdb61d9b2a05388a2664218361c014403"
BASE = "55fa004f96b95c25aab7ec5eb4fbd3b51a807ba8"
V1 = "35d577c18eee0a697c4eae9119b9950197f949e8c6c737b57f2018f7f9c9634d"
VAL = "50e4561534750edc5f1d739c4c8c24591edb6e75a9d70f8d1a640e2bd139c467"
WEIGHTS = "2dbec80d31d978bdadcd436cf243921be81903284e00b08c5beb75d9808948e9"
EVAL = "tools/evaluation/exp11_final_test.py"
EVAL_BLOB = "282384ad2d5720822bbde2a0e89beb1acc2532aa"
V1_DIR = "borescope-new-seg-data/v1/"
BEST = "seed44/baseline100/formal/ultralytics/baseline/weights/best.pt"
NO_ACCESS = "test_accessed=false"
CHECKS = {
    FREEZE: {
        "docs/exp00_4_unpaired_image_review.md": {3: ["24 张全部", "不进入 split"]},
        "docs/exp00_5_near_duplicate_conflict_review.md": {
            3: ["22 个组不改标签", "连通组整体用于 leakage-safe split"]},
        "docs/exp01_1_group_aware_split.md": {15: ["| test | 147 | 15.17% | 285 |"], 30: [V1]},
        "docs/exp01_2_dataset_freeze.md": {
            7: [V1_DIR, "668/154/147"], 9: ["split_manifest.csv", "真实 acquisition ID 不可用"],
            15: ["cross-split group leakage：0", "cross-split SHA256 leakage：0"],
            16: ["20/15/15"], 18: ["668/154/147", "每个 split 实际读取一条"]},
        "docs/exp02_0_smoke_batch_probe.md": {8: [V1], 10: ["train/val"]},
        "docs/exp02_1_yolo11n_seg_640_baseline.md": {8: [V1]},
        "docs/handoffs/EXP02_BASELINE_REVIEW.md": {5: [V1], 10: ["val-only"]},
        "docs/exp02_2_baseline_size_error_audit.md": {5: ["test 未访问"]},
        "docs/exp02_2a_early_val_nan_root_cause.md": {7: [NO_ACCESS]},
        "docs/exp03_low_conf_fast_repro.md": {3: [NO_ACCESS]},
        "docs/exp04_crack_oneclass_fast_repro.md": {3: [NO_ACCESS]},
        "docs/exp05_hard_mining_fast_repro.md": {3: [NO_ACCESS]},
        "docs/exp06_roi_resnet_fast_repro.md": {3: [NO_ACCESS]},
        "docs/exp06_supcon_fast_repro.md": {3: [NO_ACCESS]},
        "docs/exp07_stage2_fast_repro.md": {3: [NO_ACCESS]},
        "docs/exp08_kd_fast_repro.md": {3: [NO_ACCESS]},
        "docs/exp09_simsiam_fast_repro.md": {3: [NO_ACCESS]},
        "docs/exp09_transfer_verification_repair.md": {3: [NO_ACCESS]},
        "docs/exp10_1a_seed43_treatment_nan_root_cause.md": {5: [NO_ACCESS]},
        "docs/exp10_1b_true_fp32_verification.md": {109: [NO_ACCESS]},
        "docs/exp10_controlled_restart.md": {3: [NO_ACCESS], 26: [V1]},
        "docs/exp10_three_seed_final_verify.md": {5: [NO_ACCESS], 23: [NO_ACCESS]},
        "docs/final_candidate_freeze.md": {5: [NO_ACCESS], 9: ["YOLO11n-seg"], 16: [WEIGHTS]},
        "scripts/exp11_final_test.sh": {5: [BEST], 7: [V1_DIR + "split_manifest.csv"],
                                      18: ['--manifest "$MANIFEST"']},
        EVAL: {26: [WEIGHTS], 139: ["sha256(weights) != EXPECTED_SHA"], 169: ['split="test"'],
               183: ["len(manifest_rows) != 147", "for row in manifest_rows) != 285"]},
    },
    RETRY: {
        "docs/handoffs/EXP11_EVALUATION_INVALIDATING_GATE.md": {
            5: [FREEZE], 17: ["POSSIBLY_ACCESSED_BY_INTERRUPTED_ATTEMPT"],
            23: ["明确批准一次重试", "相同参数", "不允许第二次自动重试"]},
        "scripts/exp11_authorized_retry.sh": {5: [BEST], 7: [V1_DIR + "split_manifest.csv"],
                                            24: ['--manifest "$MANIFEST"']},
    },
    CLOSE: {
        "docs/PROJECT_STATE.md": {15: ["TEST access | " + chr(96) + "true", "ONE_FINAL_FROZEN_EVALUATION"],
                                  17: ["Model selection closed | " + chr(96) + "true"]},
        "docs/handoffs/EXP11_FINAL_PROJECT_REVIEW.md": {
            5: ["正式 TEST 指标生成前完成"], 8: ["seed44"], 10: [WEIGHTS], 11: [NO_ACCESS],
            15: ["147 images / 285 instances"], 73: ["随后只有一次", "用户明确授权的同参重试"]},
    },
    BASE: {
        "tools/exp13_cloud/g3/verify_train_export.py": {15: [V1]},
        "tools/exp14/audit_admission.py": {14: ["from tools.exp13_cloud.g3.verify_train_export import"],
                                         15: ["EXPECTED_MANIFEST_SHA256"]},
        "tools/exp15/jd.py": {16: ["from tools.exp14.audit_admission import EXPECTED_MANIFEST_SHA256"],
                              23: [VAL], 156: ['sha256_file(out / "val_files.json") == VAL_FILES_SHA'],
                              157: ['sha256_file(args.val / "split_manifest.csv") == EXPECTED_MANIFEST_SHA256']},
        "configs/exp18/formal_h200/protocol.json": {103: [VAL]},
        "scripts/pcss_phase6/collect.py": {11: [VAL]},
    },
}


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT, encoding="utf-8")


def verify_tokens(rev, files):
    # Git returns only literal allowlisted fragments and their positions, never surrounding text.
    expected = {(path, line, token) for path, checks in files.items()
                for line, tokens in checks.items() for token in tokens}
    patterns = [arg for token in sorted({item[2] for item in expected}) for arg in ("-e", token)]
    matches = git("grep", "--no-textconv", "--no-color", "-n", "-o", "-F", *patterns, rev, "--", *files)
    seen = defaultdict(set)
    for match in matches.splitlines():
        ref, path, line, token = match.split(":", 3)
        if ref == rev:
            seen[path, int(line)].add(token)
    for path, line, token in sorted(expected):
        if token not in seen[path, line]:
            raise ValueError(f"Missing pinned metadata at {rev[:8]}:{path}:{line}")
    return {path: sorted(checks) for path, checks in files.items()}


def audit():
    for older, newer in zip(CHECKS, (RETRY, CLOSE, BASE, "HEAD"), strict=True):
        git("merge-base", "--is-ancestor", older, newer)
    for rev in (FREEZE, RETRY, CLOSE):
        if git("rev-parse", f"{rev}:{EVAL}").strip() != EVAL_BLOB:
            raise ValueError("Evaluator source changed")
    evidence = {rev: verify_tokens(rev, files) for rev, files in CHECKS.items()}
    return {
        "audit": "P00_HISTORY", "status": "PASS_METADATA_ONLY", "test_gate": "FROZEN",
        "identity": {"split": "V1", "declared_split_manifest_sha256": V1, "val_files_sha256": VAL,
                     "split_sizes": [668, 154, 147], "historical_test_instances": 285,
                     "same_protocol_presumed_used": True, "exp11_runtime_manifest_digest_proven": False,
                     "sample_identity_rechecked": False, "acquisition_independence_proven": False},
        "history": {"exp00": "PRE_SPLIT_POLICY", "exp01": "INCLUDES_TEST_QA",
                    "exp02_to_exp10": "TRAIN_VAL_SCOPE_OR_DECLARED_NO_TEST_ACCESS",
                    "exp11": {"frozen_candidate": "YOLO11n-seg baseline seed44", "checkpoint_sha256": WEIGHTS,
                              "evaluator_git_blob": EVAL_BLOB, "interrupted_attempt": "POSSIBLY_ACCESSED",
                              "authorized_same_parameter_retries": 1, "completed_frozen_evaluations": 1,
                              "test_access_recorded": True}},
        "fresh_blind_test_claim_allowed": False, "test_reuse_authorized": False,
        "scope": "GIT_METADATA_FIXED_TOKENS_ONLY", "test_scores_or_samples_loaded": False,
        "source_lines_by_revision": evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-new", action="store_true", help="Create the public receipt exclusively")
    args = parser.parse_args()
    result = audit()
    if args.write_new:
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        with SUMMARY.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
            out.write("\n")
    if json.loads(SUMMARY.read_bytes()) != result:
        raise ValueError("P00 receipt mismatch")
    print(result["audit"], result["status"], result["test_gate"])


if __name__ == "__main__":
    main()
