"""Verify the published Windows archive of the single optional Phase 5 PCSS λ12 run."""
import argparse
import csv
import json
from pathlib import Path

from tools.exp18.common import digest, require, sha256
from .archive_arm import OPTIONAL_BASE, OPTIONAL_OUTPUT, OPTIONAL_SCOPE, check_scope
from .closeout import (ARMS, BEST, LAST, PRIMARY, PUBLIC_TABLES, SHA, archived_terminal, arm_archive,
                       csv_rows, document, package, report_files, safe_leaf, scored)
from .eval import DENSE, END_TO_END, EVALUATOR_SHA256
from .optional_report import CANDIDATE, CORE, HISTORICAL, INITIAL_FIELDS
from .run import OPTIONAL_GATE, OPTIONAL_PACKET_RESERVE


ARM = "pcss"
JOBS = ("MASTER_STANDARD", "MASTER_FIXED", "EMA_STANDARD", "EMA_FIXED")
TABLES = (*PUBLIC_TABLES, "val_classes_by_epoch.csv", "val_sizes_by_epoch.csv", "val_overall_increments_by_epoch.csv",
          "val_classes_increments_by_epoch.csv")
COMMON = ("CONFIG.json", "REPLAY_PASS.json", "DEPLOYMENT.json", "FIXTURES.json", "OPTIONAL_GATE.json")


def control(archive, name):
    path = archive["controls"] / name
    require(archive["receipt"]["run_control_sha256"].get(name) == sha256(path), f"Unbound archived control {name}")
    return document(path)


def member(archive, path, expected_sha, size=None):
    item = archive["members"][f"{ARM}/{path}"]
    require(SHA.fullmatch(expected_sha) and item["sha256"] == expected_sha
            and (size is None or item["bytes"] == size), f"Archived {ARM}/{path} differs")
    return item


def start_record(archive, config, stage, weight):
    marker = archive["members"].get(f"{ARM}/START.json")
    if marker is None and not archive["complete"]:
        return None
    start = archived_terminal(archive["folder"], archive["receipt"], marker)
    binding = start["bindings"]
    raw, expected = config["profile"], {key: config[key] for key in ("code_commit", "execution_id", "source_sha256")}
    profile = {**raw, "arms": {**raw["arms"], ARM: {**raw["arms"][ARM], "proto_weight": weight}}}
    expected.update(arm_id=ARM, stage=stage, seed=42, approval_sha256=sha256(archive["controls"] / "CONFIG.json"),
                    replay_summary_sha256=config["replay_sha256"], config_sha256=digest(profile), prediction_view=DENSE)
    if weight == 12:
        expected["packet_free_reserve_bytes"] = OPTIONAL_PACKET_RESERVE
    require(all(binding.get(key) == value for key, value in expected.items())
            and (start["seed"], start["arm"], start["stage"], start["from_fresh_coco"], start["supcon_weight"], start["pcss_weight"])
            == (42, ARM, stage, True, 8, weight) and start["evaluator_sha256"] == EVALUATOR_SHA256
            and all(start[key] == raw[key] for key in ("proto_fp32", "semantic_precision"))
            and all(SHA.fullmatch(start[key]) for key in INITIAL_FIELDS), "Archived start has a different arm or factor")
    cp = start["e0_checkpoint"]
    require((cp["epoch"], cp["step"], cp["file"]) == (0, 0, "checkpoints/E000.pt")
            and set(cp["role_state_sha256"]) == {"MASTER", "EMA"},
            "Archive startup does not identify the untouched E000 state")
    member(archive, cp["file"], cp["sha256"], cp["bytes"])
    return start


def core_anchor(root, gate):
    core = root.parent / "run-03"
    watches = [document(path) for path in core.glob("watch*/WATCH_CONCLUSION.json")]
    found = [item for item in watches if item.get("server_base") == gate["core_run"] and item.get("launch_exit") == 0
             and {key: row["terminal_sha256"] for key, row in item["terminal"].items() if row} == gate["core_done_sha256"]]
    require(len(found) == 1 and set(found[0]["archives"]["formal"]) == set(ARMS), "Approved core has no unique Windows terminal")
    reports = [folder for folder in core.glob("report*")
               if (folder / "extracted/results/summary.json").is_file()
               and sha256(folder / "extracted/results/summary.json") == gate["core_report_summary_sha256"]]
    require(len(reports) == 1, "Approved official core report is missing or ambiguous")
    core_results, _, core_manifest = report_files(reports[0], gate["core_run"])
    require(sha256(core_results / "SHA256SUMS") == gate["core_report_manifest_sha256"],
            "The approved core report manifest differs")
    official = document(core_results / "summary.json")
    require(official["status"] == "COMPLETE" and official["config_sha256"] == gate["core_config_sha256"]
            and official["formal_training_decision"]["sha256"] == gate["core_training_profile_sha256"]
            and official["formal_training_decision"]["pcss"] == 24, "Approved core result identity differs")
    folder = core / safe_leaf(found[0]["archives"]["formal"][ARM])
    # The core packages already completed full closeout. Bind the exact source hashes used by this comparison.
    receipt = document(folder / "VERIFIED.json")
    inventory = folder / "REMOTE_INVENTORY.json"
    require(receipt["status"] == "VERIFIED" and receipt["server_base"] == gate["core_run"]
            and sha256(inventory) == receipt["remote_inventory_sha256"], "Verified core λ24 member index differs")
    archived = {"folder": folder, "receipt": receipt, "controls": folder / "run-controls",
                "members": {row["member"]: row for row in document(inventory)["members"]}, "complete": True}
    member(archived, "DONE.json", gate["core_done_sha256"][ARM])
    config = control(archived, "CONFIG.json")
    require(sha256(archived["controls"] / "CONFIG.json") == gate["core_config_sha256"]
            and sha256(archived["controls"] / "TRAINING_PROFILE.json") == gate["core_training_profile_sha256"],
            "The archived core training controls differ")
    return config, start_record(archived, config, "formal", 24), official, core_manifest


def windows_indexes(root, packages):
    index = next((parent for parent in root.parents if (parent / "files.csv").is_file() and (parent / "index.csv").is_file()), None)
    require(index is not None, "Windows archive indexes are unavailable")
    names = {}
    members = {}
    for archive in packages.values():
        receipt, claim, folder = (archive[key] for key in ("receipt", "index", "folder"))
        name = (folder / receipt["archive"]).relative_to(index).as_posix()
        require(name == claim["archive"] and name not in names, "Published package path differs")
        names[name] = receipt
        members[name] = archive["members"]
    with (index / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["package"] in names]
    require(len(rows) == len(names) and {row["package"] for row in rows} == set(names), "Missing or duplicate package index rows")
    for row in rows:
        expected = names[row["package"]]
        require((row["sha256"], int(row["archive_bytes"]), int(row["files"])) ==
                (expected["sha256"], expected["archive_bytes"], expected["member_count"])
                and row["verified"].lower() == "true", "Current Windows package index disagrees")
    expected = {(name, leaf): item for name, entries in members.items() for leaf, item in entries.items()}
    with (index / "files.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["archive"] not in members or not members[row["archive"]]:
                continue
            item = expected.pop((row["archive"], row["member"]), None)
            require(item is not None and (row["server_path"], row["sha256"], int(row["bytes"]), row["kind"]) ==
                    (item["server_path"], item["sha256"], item["bytes"], "file"), "Current Windows member index disagrees")
    require(not expected, "Current Windows member index omitted verified files")


def verify_controls(archives, root):
    smoke = archives["smoke"]
    formal = archives.get("formal")
    config = control(smoke, "CONFIG.json")
    gate = control(smoke, "OPTIONAL_GATE.json")
    require(gate == config["optional"] == document(OPTIONAL_GATE)
            and (gate["status"], gate["arm"], gate["factor"], gate["from_weight"], gate["to_weight"], gate["seed"],
                 gate["test_accesses"]) == ("APPROVED", ARM, "pcss", 24, 12, 42, 0), "Approved λ12 gate differs")
    core, core_start, official, core_manifest = core_anchor(root, gate)
    require(config["profile"] == core["profile"] and config["environment_sha256"] == core["environment_sha256"]
            and config["execution_id"] != core["execution_id"] and config["profile"]["test_authorized"] is False
            and config["profile"]["supcon"] == 8 and config["profile"]["arms"][ARM]["proto_weight"] == 24
            and all(gate["shared_precision"][key] == config["profile"][key] for key in ("proto_fp32", "semantic_precision")),
            "Optional run changed its sealed core profile")
    replay = control(smoke, "REPLAY_PASS.json")
    hashes = {name: smoke["receipt"]["run_control_sha256"][name] for name in COMMON}
    require(config["replay_sha256"] == core["replay_sha256"] == hashes["REPLAY_PASS.json"]
            and (replay["status"], replay["seed"], replay["steps"], replay["epochs"], replay["TEST"]) == ("PASS", 42, 4200, 200, 0)
            and replay["TRAIN"] == {"images": 668, "instances": 1266}, "Replay changed from the core")

    start = start_record(smoke, config, "smoke", 12)
    formal_start = None
    if formal:
        require(smoke["complete"] and all(formal["receipt"]["run_control_sha256"].get(key) == expected for key, expected in hashes.items()),
                "Optional Smoke and formal controls disagree")
        smoke_pass, decision = (control(formal, name) for name in ("SMOKE_PASS.json", "TRAINING_PROFILE.json"))
        hashes.update({name: formal["receipt"]["run_control_sha256"][name]
                       for name in ("SMOKE_PASS.json", "TRAINING_PROFILE.json")})
        require((smoke_pass["status"], smoke_pass["seed"], smoke_pass["test_accesses"]) == ("PASS", 42, 0)
                and smoke_pass["config_sha256"] == hashes["CONFIG.json"] and smoke_pass["source_sha256"] == config["source_sha256"]
                and smoke_pass["arm_done_sha256"] == {ARM: smoke["members"][f"{ARM}/DONE.json"]["sha256"]}
                and (decision["status"], decision["supcon"], decision["pcss"], decision["changed_factor"]) == ("FROZEN", 8, 12, "pcss")
                and all(decision[key] == val for key, val in gate["shared_precision"].items())
                and decision["smoke_pass_sha256"] == hashes["SMOKE_PASS.json"] and decision["gate_sha256"] == hashes["OPTIONAL_GATE.json"],
                "Formal λ12 profile is not bound to the singleton passing trial")
        formal_start = start_record(formal, config, "formal", 12)
    for recorded in (start, formal_start):
        if recorded:
            require(all(recorded[key] == core_start[key] for key in INITIAL_FIELDS)
                    and recorded["e0_checkpoint"]["role_state_sha256"] == core_start["e0_checkpoint"]["role_state_sha256"],
                    "λ12 initialization differs from core λ24")
    return config, formal_start, gate, hashes, official, core_manifest


def verify_val(report, archive, summary, official):
    candidate = summary["candidate"]
    complete = archive["complete"]
    require(candidate["status"] == ("COMPLETE" if complete else "HOLD")
            and (not complete or (candidate["steps"], candidate["epochs"], candidate["val_receipts"]) == (4200, 200, 160)),
            "Optional result and terminal counts differ")
    for leaf, expected in candidate["input_sha256"].items():
        controls = archive["receipt"]["run_control_sha256"]
        if leaf in controls:
            require(controls[leaf] == expected, f"Optional report input {leaf} differs")
        else:
            member(archive, leaf, expected)
    val_file = "val_overall_by_epoch.csv" if complete else "partial_val_overall.csv"
    by_epoch = {}
    for row in csv_rows(report / val_file):
        if (row["architecture"], row["arm"]) != CANDIDATE:
            continue
        epoch, job = int(row["epoch"]), row["job"]
        path = f"val/validation_{epoch:03d}_{job}.json"
        member(archive, path, row["val_receipt_sha256"])
        member(archive, f"checkpoints/E{epoch:03d}.pt", row["checkpoint_sha256"])
        require(epoch in range(5, 201, 5) and job in JOBS and (epoch, job) not in by_epoch
                and row["evaluator_sha256"] == EVALUATOR_SHA256 and row["val_files_sha256"] == official["val_files_sha256"]
                and row["prediction_view"] == DENSE and (int(row["images"]), int(row["instances"])) == (154, 296),
                "Optional VAL population, evaluation mode or clock differs")
        by_epoch[epoch, job] = row
    require(len(by_epoch) == candidate["val_receipts"] and (not complete or
            set(by_epoch) == {(epoch, job) for epoch in range(5, 201, 5) for job in JOBS}), "Missing optional VAL receipt rows")
    dense, e2e = (csv_rows(report / leaf) for leaf in ("val_best_and_last.csv", "val_e2e_best_and_last.csv"))
    selected = {}
    for view, rows in ((DENSE, dense), (END_TO_END, e2e)):
        for row in rows:
            if (row["architecture"], row["arm"]) != CANDIDATE:
                continue
            label, job, epoch = row["endpoint"], row["job"], int(row["epoch"])
            role, _ = job.split("_", 1)
            key = (view, label, job)
            require(complete and job in JOBS and label in (BEST, LAST) and key not in selected and row["prediction_view"] == view,
                    "Unexpected optional selection")
            endpoint = archive["terminal"]["endpoint"]
            entry = endpoint["best"][role] if label == BEST else endpoint
            cp = entry["checkpoint"]
            require((epoch, row["checkpoint_file"], row["checkpoint_sha256"], row["state_sha256"]) ==
                    (cp["epoch"], cp["file"], cp["sha256"], cp["role_state_sha256"][role]),
                    "Endpoint CSV changed the selected role or checkpoint")
            member(archive, cp["file"], cp["sha256"], cp["bytes"])
            val_file = f"{'val' if view == DENSE else 'val_e2e'}/validation_{epoch:03d}_{job}.json"
            require(row["val_receipt_file"] == val_file, "Endpoint references a different VAL job")
            member(archive, val_file, row["val_receipt_sha256"])
            if view == DENSE:
                require(all(row[name] == by_epoch[epoch, job][name] for name in
                            ("checkpoint_sha256", "state_sha256", "val_receipt_sha256")), "Dense endpoint differs from its committed pass")
                if label == LAST or job.endswith("_STANDARD"):
                    val = endpoint["val"].get("jobs", endpoint["val"])[job] if label == LAST else entry["val_receipt"]
                    require((val_file, row["val_receipt_sha256"]) == (val["file"], val["sha256"]), "Dense DONE reference differs")
            else:
                val = archive["terminal"]["e2e_endpoints"][role]["BEST" if label == BEST else "LAST"][job]
                require((val_file, row["val_receipt_sha256"]) == (val["file"], val["sha256"]), "E2E DONE reference differs")
            if job == PRIMARY:
                scored(row)
            selected[key] = row
    want = {(view, slot, job) for view in (DENSE, END_TO_END) for slot in (BEST, LAST) for job in JOBS} if complete else set()
    require(set(selected) == want, "Missing exact optional Best/Last coverage")
    complete_variants = {CORE, HISTORICAL, CANDIDATE} if complete else {CORE, HISTORICAL}
    require(len(dense) == len(complete_variants) * 8 and len(e2e) == summary["end_to_end_endpoint_rows"] == 8 * (1 + int(complete))
            and {(row["architecture"], row["arm"]) for row in dense} == complete_variants, "Combined control or E2E endpoints differ")
    return dense, e2e, by_epoch


def verify(report_folder, watch_path):
    watch_path = Path(watch_path).resolve(strict=True)
    root = watch_path.parent.parent
    report_folder = Path(report_folder).absolute()
    require(root.name == OPTIONAL_OUTPUT and report_folder.parent.resolve(strict=True) == root, "Use the independent PCSS12 archive root")
    watch = document(watch_path)
    require(check_scope(watch["server_base"], root, True) == (ARM,)
            and watch["server_base"] == OPTIONAL_BASE and watch["run_scope"] == OPTIONAL_SCOPE
            and watch["supervisor"] == "launch" and type(watch["launch_exit"]) is int and set(watch["terminal"]) == {ARM}
            and set(watch["archives"]) == {"smoke", "formal"}
            and set(watch["archives"]["smoke"]) == {ARM}
            and set(watch["archives"]["formal"]) == ({ARM} if watch["terminal"][ARM] is not None else set()),
            "Only a closed singleton PCSS12 watcher is accepted")
    archives = {stage: arm_archive(root / safe_leaf(names[ARM]), OPTIONAL_BASE, stage, ARM, watch["terminal"][ARM])
                for stage, names in watch["archives"].items() if names}
    require(all(archive["receipt"]["run_scope"] == OPTIONAL_SCOPE for archive in archives.values()),
            "A verified archive belongs to a different execution scope")
    formal = archives.get("formal")
    complete = bool(formal and formal["complete"])
    require((watch["launch_exit"] == 0) == complete, "Optional watcher closure conflicts with the arm receipts")
    config, start, gate, controls, official, core_manifest = verify_controls(archives, root)
    source_dir = root / "execution"
    source_receipt, source_index, _ = package(source_dir, "source", OPTIONAL_BASE)
    deployment = control(archives["smoke"], "DEPLOYMENT.json")
    require(deployment["commit"] == config["code_commit"] and deployment["base"] == OPTIONAL_BASE
            and deployment["source_bundle_sha256"] == config["source_bundle_sha256"] == source_receipt["sha256"]
            and deployment["source_bundle_bytes"] == source_receipt["archive_bytes"]
            and document(source_dir / "DEPLOYMENT.json") == deployment, "Indexed optional deployment differs")
    packages = {**archives, "execution": {"folder": source_dir, "receipt": source_receipt, "index": source_index, "members": {}}}
    summary, tables, dense, e2e, report_path, val_rows = None, {}, [], [], None, {}
    report_proof = None
    if report_folder.is_dir():
        require(formal is not None, "A completed optional report requires a verified formal arm terminal")
        report_folder = report_folder.resolve(strict=True)
        report_path, report_index, manifest = report_files(report_folder, OPTIONAL_BASE)
        summary = document(report_path / "summary.json")
        require(summary["schema"] == "PCSS_PHASE5_OPTIONAL_LAMBDA12_V1" and summary["seed"] == 42
                and summary["status"] == ("COMPLETE" if complete else "HOLD") and summary["test_accesses"] == 0
                and summary["factor"] == {"name": "pcss", "control": 24, "candidate": 12}
                and summary["prediction_view"] == DENSE and summary["checkpoint_binaries_rehashed"] is True
                and summary["config_sha256"] == controls["CONFIG.json"] and summary["core_config_sha256"] == gate["core_config_sha256"]
                and summary["evaluator_sha256"] == EVALUATOR_SHA256 and summary["val_files_sha256"] == official["val_files_sha256"],
                "Optional report identity differs from its exact archive controls")
        core_report = summary["official_core_report"]
        require(core_report == {"summary_sha256": gate["core_report_summary_sha256"], "manifest_sha256": gate["core_report_manifest_sha256"],
                                "endpoints_sha256": core_manifest["val_best_and_last.csv"],
                                "by_epoch_sha256": core_manifest["val_overall_by_epoch.csv"]},
                "Optional report did not use the approved core report")
        proofs = summary["sealed_controls"]
        require(proofs["approval_sha256"] == controls["OPTIONAL_GATE.json"] and proofs["smoke_sha256"] == controls["SMOKE_PASS.json"]
                and proofs["training_profile_sha256"] == controls["TRAINING_PROFILE.json"]
                and proofs["decision"] == control(formal, "TRAINING_PROFILE.json"),
                "Optional report cites different Smoke or factor controls")
        dense, e2e, val_rows = verify_val(report_path, formal, summary, official)
        parity = summary["train_identity"]
        require(parity["matched_steps"] == summary["candidate"]["steps"]
                and parity["paired_roi_exposures"] == sum(parity["by_class"])
                and parity["initial_state_sha256"] == ({key: start[key] for key in INITIAL_FIELDS} if start else None),
                "Report did not bind exact initialization or replay")
        if complete:
            expected = config["profile"]["frozen_class_exposures"]
            terminal = formal["terminal"]
            require(parity["by_class"] == terminal["actual_class_exposures"] == terminal["frozen_class_exposures"] == expected
                    and parity["matched_steps"] == 4200 and parity["decoder_updates"] == config["profile"]["frozen_active_aux_steps"],
                    "Optional completed pair-exposure identity differs")
        require(set(TABLES) <= set(manifest), "Optional report omitted a requested public table")
        names = set(TABLES) | {name for name in manifest if name.startswith("partial_val_") and name.endswith(".csv")}
        tables = {name: {"path": (report_path / name).as_posix(), "sha256": manifest[name]} for name in sorted(names)}
        report_proof = {"manifest_sha256": sha256(report_path / "SHA256SUMS"), "summary_sha256": manifest["summary.json"]}
        report_inventory = document(report_folder / "REMOTE_INVENTORY.json")
        packages["report"] = {"folder": report_folder, "receipt": document(report_folder / "VERIFIED.json"),
                              "index": report_index, "members": {row["member"]: row for row in report_inventory["members"]}}
    else:
        require(not complete, "Completed optional arm requires its verified report package")
    windows_indexes(root, packages)
    last = formal or archives["smoke"]
    terminal = last["terminal"]
    hold = {key: terminal.get(key) for key in ("phase", "attempted_step", "last_committed_step")} if not complete else None
    return {"status": "COMPLETE" if complete else "HOLD", "results_path": report_path.as_posix() if report_path else None,
            "public_tables": tables, "summary": summary, "endpoints": {"dense": dense, "end_to_end": e2e},
            "evidence": {"server_base": OPTIONAL_BASE, "windows_root": root.as_posix(), "seed": 42, "TEST": 0,
                         "code_commit": config["code_commit"], "archive_controls_sha256": controls,
                         "formal_best_primary": next((row for row in dense if (row["architecture"], row["arm"]) == CANDIDATE
                            and row["endpoint"] == BEST and row["job"] == PRIMARY), None),
                         "optional_gate_sha256": controls["OPTIONAL_GATE.json"], "watch_sha256": sha256(watch_path),
                         "candidate_val_rows": len(val_rows), "candidate_val_rows_verified": report_path is not None,
                         "hold": hold, "report": report_proof,
                         "packages": {name: {"archive": item["index"]["archive"], "sha256": item["index"]["sha256"],
                                             "members": item["index"]["indexed_source_files"]}
                                      for name, item in packages.items()}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True, help="Windows run-04-pcss12 report package")
    parser.add_argument("--watch", type=Path, required=True, help="Windows optional WATCH_CONCLUSION.json")
    args = parser.parse_args()
    print(json.dumps(verify(args.report, args.watch), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
