"""Verify the single Phase 5 PCSS λ12 study against sealed λ24 and YOLO11 C2."""
import argparse
import csv
from pathlib import Path
import re

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.pcss_phase2 import report as previous
from tools.pcss_phase4 import report_seed42
from tools.pcss_v04 import pilot_report as pilot
from . import report
from .run import PAIR_KEYS


ARM = "pcss"
CANDIDATE = ("yolo26", "pcss12")
CORE = ("yolo26", "pcss24")
HISTORICAL = ("yolo11", "c2")
VARIANTS = (CANDIDATE, CORE, HISTORICAL)
PAIRS = (
    ("lambda12_minus_lambda24", CANDIDATE, CORE),
    ("lambda12_minus_yolo11_c2", CANDIDATE, HISTORICAL),
    ("lambda24_minus_yolo11_c2", CORE, HISTORICAL),
)
INITIAL_FIELDS = ("coco_sha256", "initial_native_sha256", "initial_native_state_sha256",
                  "initial_projection_sha256", "initial_decoder_sha256")
STEP_KEYS = ("step", "epoch", "batch_index", "images", "native_batch_sha256", "trace_sha256", "lr", "criterion",
             "adamw_calls", "ema_updates", "amp_scale", "amp_skips", *PAIR_KEYS)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_core_report(folder, config_sha, control, accepted):
    manifest_path = folder / "SHA256SUMS"
    manifest = {}
    for row in manifest_path.read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", 1)
        require(re.fullmatch(r"[a-f0-9]{64}", expected) and re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9]+", name)
                and name not in manifest, "Unsafe or duplicate core report checksum member")
        item = folder / name
        require(item.resolve(strict=True) == item and item.is_file() and sha256(item) == expected,
                f"Official r3 report member differs: {name}")
        manifest[name] = expected
    require(set(manifest) == {p.name for p in folder.iterdir() if p.is_file() and p != manifest_path},
            "Core report is not its exact manifest member set")
    seal = pilot.read_json(folder / "summary.json")
    require("summary.json" in manifest and "val_overall_by_epoch.csv" in manifest and "val_best_and_last.csv" in manifest
            and seal["schema"] == "PCSS_PHASE5_ARCHITECTURE_COMPARISON_V1"
            and seal["status"] == "COMPLETE" and seal["seed"] == 42 and seal["checkpoint_binaries_rehashed"] is True
            and seal["config_sha256"] == config_sha and seal["evaluator_sha256"] == report.EVALUATOR_SHA256
            and seal["val_files_sha256"] == accepted["val_files_sha256"] and seal["arms"][ARM] == report.describe(control)
            and seal["formal_training_decision"]["pcss"] == 24,
            "Official core report does not correspond to the validated λ24 run")
    official = [row for row in csv_rows(folder / "val_overall_by_epoch.csv")
                if (row["architecture"], row["arm"]) == ("yolo26", ARM)]
    observed = {(row["epoch"], row["job"]): row for row in previous.measured_rows([control], "overall")}
    def identity(row):
        return (row["val_receipt_sha256"], row["checkpoint_sha256"], row["state_sha256"],
                row["evaluator_sha256"], row["val_files_sha256"])

    matches = {(int(row["epoch"]), row["job"]): identity(row) for row in official}
    require(len(official) == len(matches) == len(observed) == previous.EVAL_COUNT
            and matches == {key: identity(row) for key, row in observed.items()},
            "Official λ24 per-evaluation role/checkpoint/VAL fingerprints differ")
    endpoints = [row for row in csv_rows(folder / "val_best_and_last.csv")
                 if (row["architecture"], row["arm"]) == ("yolo26", ARM)]
    expected = {(row["endpoint"], row["job"]): identity(row) for row in previous.endpoints([control])}
    require(len(endpoints) == len(expected) == 8
            and {(row["endpoint"], row["job"]): identity(row) for row in endpoints} == expected,
            "Official λ24 Best or Last fingerprints differ")
    return {"manifest_sha256": sha256(manifest_path), "summary_sha256": manifest["summary.json"],
            "by_epoch_sha256": manifest["val_overall_by_epoch.csv"], "endpoints_sha256": manifest["val_best_and_last.csv"]}


def bind_steps(core, candidate, core_profile, candidate_profile, accepted, historical):
    report.verify_parity([core], accepted, historical)
    if candidate.start is not None:
        report.verify_parity([candidate], accepted, historical)
        require(all(pilot.is_sha(core.start[key]) and core.start[key] == candidate.start[key] for key in INITIAL_FIELDS)
                and core.start["e0_checkpoint"]["role_state_sha256"] == candidate.start["e0_checkpoint"]["role_state_sha256"],
                "λ12 and λ24 did not start from the same native, SupCon and Decoder state")
    for old, new in zip(core.steps, candidate.steps):
        require(all(old[key] == new[key] for key in STEP_KEYS), f"λ12 changed frozen identity at U{new['step']}")
        require(old["loss_weights"] == {"yolo": 1., "supcon": core_profile["supcon"], "pcss": 24}
                and new["loss_weights"] == {"yolo": 1., "supcon": candidate_profile["supcon"], "pcss": 12},
                f"Actual optimizer objective weights differ at U{new['step']}")
        for row in (old, new):
            calls = row["proto_cv2"]["cv2_calls"]
            branches = ["A", "N"] if row["active_rois"] else ["A"]
            require([item["branch"] for item in calls] == branches
                    and all(item["conv_fp32"]["dtype"] == item["bn_fp32"]["dtype"] == item["silu_fp32"]["dtype"] == "torch.float32"
                            and item["recast"]["dtype"] == "torch.float16" for item in calls),
                    f"Local Proto26.cv2 precision receipt differs at U{row['step']}")
    if candidate.status == "COMPLETE":
        require(len(core.steps) == len(candidate.steps) == previous.UPDATES
                and core.done["actual_class_exposures"] == candidate.done["actual_class_exposures"],
                "Total PCSS exposures differ from the official λ24 arm")
    return {"matched_steps": len(candidate.steps), "paired_roi_exposures": sum(row["active_rois"] for row in candidate.steps),
            "by_class": [sum(row["class_exposures"][index] for row in candidate.steps) for index in range(6)],
            "normal_image_exposures": sum(row["normal_images"] for row in candidate.steps),
            "decoder_updates": candidate.steps[-1]["decoder_updates"] if candidate.steps else 0,
            "initial_state_sha256": ({key: candidate.start[key] for key in INITIAL_FIELDS}
                                     if candidate.start else None)}


def tagged(variant, rows):
    architecture, arm = variant
    weight = {CORE: 24, CANDIDATE: 12, HISTORICAL: 24}[variant]
    return [{**row, "architecture": architecture, "arm": arm, "pcss_weight": weight,
             "source_arm": row["arm"], "prediction_view": row.get("prediction_view", report.DENSE)} for row in rows]


def emit_tables(output, optional_base, core_base, candidate, control, historical):
    complete = candidate.status == "COMPLETE"
    candidate_arms = [candidate] if complete else []
    endpoints = (tagged(CANDIDATE, previous.endpoints(candidate_arms))
                 + tagged(CORE, previous.endpoints([control]))
                 + tagged(HISTORICAL, [row for row in historical["endpoints"] if row["arm"] == "c2"]))
    best_epochs = {(row["architecture"], row["arm"], row["job"]): row["epoch"]
                   for row in endpoints if row["endpoint"] == report.BEST}
    last_epochs = {(row["architecture"], row["arm"], row["job"]): row["epoch"]
                   for row in endpoints if row["endpoint"] == report.E200}
    expected_variants = VARIANTS if complete else (CORE, HISTORICAL)
    require(len(endpoints) == 8 * len(expected_variants)
            and all(epoch == previous.EPOCHS for epoch in last_epochs.values())
            and set(last_epochs) == set(best_epochs), "Best/Last receipts are missing one selected role or VAL view")
    baseline = next(row for row in endpoints if (row["architecture"], row["arm"]) == HISTORICAL
                    and row["endpoint"] == report.BEST and row["job"] == report.PRIMARY)
    require((baseline["epoch"], round(100 * baseline["native_box_ap50_95"], 2),
             round(100 * baseline["native_mask_ap50_95"], 2)) == (185, 37.95, 33.42),
            "Accepted YOLO11 C2 MASTER Best benchmark differs")

    all_tables = {}
    for kind, keys in report.GROUPS.items():
        rows = (tagged(CANDIDATE, previous.measured_rows(candidate_arms, kind))
                + tagged(CORE, previous.measured_rows([control], kind))
                + tagged(HISTORICAL, [row for row in historical[kind] if row["arm"] == "c2"]))
        fields = report.metric_fields(rows) if kind != "sizes" else ("gt", "mask_tp", "mask_fn", "mask_recall")
        window = previous.windows(rows, ("architecture", "prediction_view", "pcss_weight", *keys), fields)
        spans = (
            [{"span": report.BEST, **row} for row in rows
             if row["epoch"] == best_epochs[row["architecture"], row["arm"], row["job"]]]
            + [{"span": report.E200, **row} for row in rows if row["epoch"] == previous.EPOCHS]
            + [{"span": report.LATE, **row} for row in window]
        )
        previous.csv_rows(output / f"val_{kind}_by_epoch.csv", rows)
        previous.csv_rows(output / f"val_{kind}_by_span.csv", spans)
        if not complete:
            previous.csv_rows(output / f"partial_val_{kind}.csv", tagged(CANDIDATE, previous.measured_rows([candidate], kind)))
        if kind != "sizes":
            increments = list(report.differences(spans, PAIRS, classwise=kind == "classes"))
            epoch_slices = ({"span": f"E{row['epoch']:03d}", **row} for row in rows)
            by_epoch = list(report.differences(list(epoch_slices), PAIRS, classwise=kind == "classes"))
            previous.csv_rows(output / f"val_{kind}_increments.csv", increments)
            previous.csv_rows(output / f"val_{kind}_increments_by_epoch.csv", by_epoch)
            all_tables[kind] = {"rows": rows, "spans": spans, "increments": increments}

    e2e = (tagged(CANDIDATE, report.e2e_endpoints(optional_base, candidate_arms))
           + tagged(CORE, report.e2e_endpoints(core_base, [control])))
    require(len(e2e) == 8 * (1 + int(complete)), "YOLO26 E2E Best/Last coverage is incomplete")
    previous.csv_rows(output / "val_best_and_last.csv", endpoints)
    previous.csv_rows(output / "val_e2e_best_and_last.csv", e2e)
    previous.csv_rows(output / "val_e2e_minus_dense.csv", list(report.supplement_differences(endpoints, e2e)))
    training = (tagged(CANDIDATE, previous.training_tables([candidate])[0])
                + tagged(CORE, previous.training_tables([control])[0])
                + tagged(HISTORICAL, [row for row in historical["training"] if row["arm"] == "c2"]))
    previous.csv_rows(output / "train_by_epoch.csv", training)
    previous.csv_rows(output / "phase5_training_steps.csv",
                      tagged(CANDIDATE, report.training_steps([candidate])) + tagged(CORE, report.training_steps([control])))
    return endpoints, e2e, all_tables["overall"]


def read_optional(base, core, core_report, core_config, core_config_sha, core_decision, official):
    path = base / "CONFIG.json"
    config = pilot.read_json(path)
    config_sha = sha256(path)
    gate_path = base / "OPTIONAL_GATE.json"
    gate = pilot.read_json(gate_path)
    smoke_file, decision_file = (base / leaf for leaf in ("SMOKE_PASS.json", "TRAINING_PROFILE.json"))
    smoke, decision = pilot.read_json(smoke_file), pilot.read_json(decision_file)
    profile = config["profile"]
    expected_precision = {"proto_fp32": True, "semantic_precision": core_decision["semantic_precision"]}
    expected_gate = {
        "status": "APPROVED", "arm": ARM, "factor": "pcss", "from_weight": 24, "to_weight": 12, "seed": 42,
        "test_accesses": 0, "core_config_sha256": core_config_sha,
        "core_training_profile_sha256": core_decision["sha256"], "core_report_summary_sha256": official["summary_sha256"],
        "core_run": core.as_posix(), "core_report": core_report.as_posix(),
        "core_report_manifest_sha256": official["manifest_sha256"],
        "core_done_sha256": {arm: sha256(core / "formal" / arm / "DONE.json") for arm in report.ARMS},
        "shared_precision": expected_precision,
    }
    require(config["optional"] == gate and all(gate.get(key) == expected for key, expected in expected_gate.items()),
            "The optional one-factor gate does not bind the verified core report and execution")
    require(profile == core_config["profile"] and core_config.get("optional") is None
            and config["environment_sha256"] == core_config["environment_sha256"]
            and config["execution_id"] != core_config["execution_id"]
            and profile["test_authorized"] is False and profile["supcon"] == core_decision["supcon"] == 8
            and profile["arms"][ARM]["proto_weight"] == core_decision["pcss"] == 24
            and all(profile.get(key) == expected for key, expected in expected_precision.items()),
            "Optional baseline profile changed a factor besides the registered PCSS weight")
    replay_file = base / "REPLAY_PASS.json"
    require(config["replay_sha256"] == core_config["replay_sha256"] == sha256(replay_file)
            and pilot.read_json(replay_file) == pilot.read_json(core / "REPLAY_PASS.json"),
            "Optional TRAIN replay identity differs")
    smoke_done_path = base / "smoke" / ARM / "DONE.json"
    smoke_done = pilot.read_json(smoke_done_path)
    require(smoke["status"] == "PASS" and smoke["seed"] == 42 and smoke["test_accesses"] == 0
            and smoke["config_sha256"] == config_sha and smoke["source_sha256"] == config["source_sha256"]
            and smoke["arm_done_sha256"] == {ARM: sha256(smoke_done_path)}
            and (smoke_done["status"], smoke_done["arm"], smoke_done["stage"], smoke_done["seed"],
                 smoke_done["TEST"], smoke_done["amp_skips"]) == ("TRAIN_COMPLETE", ARM, "smoke", 42, 0, 0)
            and decision["status"] == "FROZEN" and decision["smoke_pass_sha256"] == sha256(smoke_file)
            and (decision["supcon"], decision["pcss"], decision["changed_factor"]) == (8, 12, "pcss")
            and all(decision.get(key) == expected for key, expected in expected_precision.items()),
            "Optional formal arm lacks its own passing Smoke and frozen λ12 profile")
    arms = {**profile["arms"], ARM: {**profile["arms"][ARM], "proto_weight": 12}}
    resolved = {**config, "profile": {**profile, "arms": arms}}
    verification = {"approval_sha256": sha256(gate_path), "smoke_sha256": sha256(smoke_file),
                    "training_profile_sha256": sha256(decision_file), "decision": decision}
    return resolved, config_sha, verification


def run_report(optional, core, core_report, phase2, phase3, output):
    require(optional != core and not output.exists() and not output.is_symlink()
            and not any(output.is_relative_to(path) for path in (optional, core, core_report, phase2, phase3)),
            "Use independent optional, control, and new report directories")
    accepted, _, historical = report_seed42.read(phase2, phase3)
    core_config, core_config_sha, core_decision = report.read_run(core)
    require(core_decision is not None, "Core r3 control must have an official formal result")
    control = report.read_arm(core, ARM, core_config, core_config_sha, True)
    require(control.status == "COMPLETE", "Core λ24 must be a complete official control")
    official = verify_core_report(core_report, core_config_sha, control, accepted)
    config, config_sha, checks = read_optional(optional, core, core_report, core_config, core_config_sha, core_decision, official)
    candidate = report.read_arm(optional, ARM, config, config_sha, True)
    require(candidate.status in ("COMPLETE", "HOLD"), "Optional formal run has no committed terminal receipt")
    if candidate.start:
        require(candidate.start["bindings"]["packet_free_reserve_bytes"] == 3 * 2**30,
                "Optional storage-only packet reserve differs")
    parity = bind_steps(control, candidate, core_config["profile"], config["profile"], accepted, historical)

    output.mkdir(parents=True, exist_ok=False)
    endpoints, e2e, values = emit_tables(output, optional, core, candidate, control, historical)
    selected = [row for row in endpoints if row["job"] == report.PRIMARY]
    summary = {"schema": "PCSS_PHASE5_OPTIONAL_LAMBDA12_V1", "status": candidate.status,
               "seed": 42, "factor": {"name": "pcss", "control": 24, "candidate": 12},
               "prediction_view": report.DENSE, "test_accesses": 0,
               "config_sha256": config_sha, "core_config_sha256": core_config_sha, "official_core_report": official,
               "sealed_controls": checks, "checkpoint_binaries_rehashed": True,
               "phase2_acceptance_sha256": report.phase3.P2_ACCEPTANCE_SHA,
               "phase3_acceptance_sha256": report_seed42.PHASE3_ACCEPTANCE,
               "evaluator_sha256": report.EVALUATOR_SHA256, "val_files_sha256": accepted["val_files_sha256"],
               "candidate": report.describe(candidate), "control": report.describe(control),
               "train_identity": parity, "end_to_end_endpoint_rows": len(e2e),
               "primary_endpoints": selected, "primary_spans": [row for row in values["spans"] if row["job"] == report.PRIMARY],
               "primary_contrasts": [row for row in values["increments"] if row["job"] == report.PRIMARY]}
    write_json_exclusive(output / "summary.json", summary)
    with (output / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        for path in sorted(item for item in output.iterdir() if item.is_file() and item.name != "SHA256SUMS"):
            stream.write(f"{sha256(path)}  {path.name}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optional-run", type=Path, required=True)
    parser.add_argument("--core-run", type=Path, required=True)
    parser.add_argument("--core-report", type=Path, required=True, help="Verified r3 report results folder")
    parser.add_argument("--phase2-results", type=Path, required=True)
    parser.add_argument("--phase3-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_report(*(getattr(args, name).resolve(strict=True)
                 for name in ("optional_run", "core_run", "core_report", "phase2_results", "phase3_results")),
               args.output.absolute())


if __name__ == "__main__":
    main()
