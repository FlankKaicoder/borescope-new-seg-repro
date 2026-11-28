"""Frozen identity and budgets for the independent AMP candidate stage."""

from .amp_gate import (ACTIVITY_SHA, ARCHIVE_SHA, CACHED, GIB, LAMBDA_LIMITS, LAMBDA_PREP_LIMITS,
                       MEMORY_MARGIN, STEP_SHA, case_profile, frozen_case_rows)
from .common import digest

REUSED = (2064, 2079)
ARMS = ("a1_true", "a1_shuffled")
CASES = ((2060, 32, 54, 12, 12, ARMS), (2059, 32, 66, 2, 2, ARMS), (2064, 32, 63, 9, 12, ARMS),
         (2068, 32, 78, 2, 4, ARMS), (2076, 32, 59, 11, 14, ARMS), (2079, 28, 54, 6, 6, ARMS))
CACHE_MEMBERS = {
    2059: ("batch_000.pt", 45110485, "1202adce43349eef3ce12861f8e60019b875232cc076215bed85c7acfc51b6dd"),
    2060: ("batch_001.pt", 44981333, "201393922f64d399f86729e053372bd639b94b6e80975a5fd1ad74d164ad7459"),
    2068: ("batch_009.pt", 45271765, "00bf8329ed94b5c5678e58b0cd086d8551f1ae806e651deea6477a034e9b2436"),
    2076: ("batch_017.pt", 45054165, "23e466cfba973614759e16616d4446b78e54e626573af6be248833701d3b7be4"),
}
J1_ROOT = "/root/autodl-tmp/exp15_jc_formal_seed42_20261115/j1"
STATES = (
    ("fresh", 0, None, "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152",
     "ceaab09795e0f8442aa61449efc387f5c297f9987feb3b52e3028d1222f24f4d"),
    ("e5", 105, "step_0105.pt", "09c9b216ba24c73c14629057dae4078fc029c9404ed5f9be83db880604cbb1ea",
     "352db6b6d009cd5f0ba7861c8da1db7f5fde55eaa6e84216f3187b7433b5e465"),
    ("e50", 1050, "step_1050.pt", "48d7231546d9030edb9d15eeb5af9a475591a3d15f29058eda18c21d318afab0",
     "7cff67bc31fd1204a7890f894bd149a3ffbc44672efe5b4c4dc30bb3c0da325c"),
    ("e100", 2100, "last.pt", "902fbc1efa4693e2601c162c76fb3736b38036d7eb0473438fe84317bb7895f5",
     "0767484c5cb95afab803f3d655489a88dd7bf8fbcfb48e7de7984c4f3f63c41c"),
)
SMOKE_MANIFEST_SHA = "e03252b36fc1beff41d9d573a78d9c699f7c60bf08697465893a0aa95a7a7190"
COMPONENTS = ("main", "a1_true", "a1_shuffled")


def calibration_profile(repository):
    smoke = case_profile(repository)
    cases = frozen_case_rows(repository, CASES, {**CACHED, **CACHE_MEMBERS})
    return {
        "schema": "EXP18_TRAIN_ONLY_AMP_LAMBDA_V1", "authorization": "NOT_GRANTED",
        "scientific_profile": "H200", "seed": 42, "head_namespace": "exp18:state-head:v1:42",
        "lambda_state": None, "formal_training_authorized": False,
        "cases": cases, "reused_steps": list(REUSED), "components": list(COMPONENTS),
        "states": [{"state": name, "position": step, "file": file, "sha256": sha, "master_sha256": master}
                   for name, step, file, sha, master in STATES],
        "ledgers": {"steps_sha256": STEP_SHA, "activity_sha256": ACTIVITY_SHA},
        "r5_archive_sha256": ARCHIVE_SHA, "amp_profile_sha256": digest(smoke),
        "smoke_train_manifest_sha256": SMOKE_MANIFEST_SHA,
        "amp": {"dtype": "float16", "scale": 1., "matmul_tf32": False, "cudnn_tf32": True},
        "memory_margin_bytes": MEMORY_MARGIN, "max_output_bytes": 4 * GIB,
        "limits": LAMBDA_LIMITS.copy(), "prepare_limits": LAMBDA_PREP_LIMITS.copy(),
        "ratio_targets": {"historical_median_min": "0.01", "historical_median_max": "0.03",
                          "pointwise_max": "0.10", "nominal": "0.02"},
    }


def recovery_packet_profile(profile):
    return {"schema": "EXP18_LAMBDA_RECOVERED_PACKETS_V1", "calibration_profile_sha256": digest(profile),
            "cases": [case for case in profile["cases"] if case["step"] in CACHE_MEMBERS]}
