"""Verify Windows Phase 5 evidence and publish aggregate results to the worktree."""
import argparse
import csv
from io import StringIO
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tarfile
from uuid import uuid4

from tools.exp18.common import require, sha256


REPO = Path(__file__).resolve().parents[2]
RESULTS = "results/pcss_phase5/seed42_h200_20261210"
DOCS = "docs/pcss_phase5"
EXPERIMENT = "PCSS-V04-PHASE5-YOLO26-SEED42-H200-20261210"
ARMS = ("j0", "j1", "pcss")
LABELS = {"j0": "J0", "j1": "J1", "pcss": "PCSS"}
SHA = re.compile(r"[a-f0-9]{64}")
PRIMARY = "MASTER_STANDARD"
BEST = "BEST_STANDARD_FITNESS"
LAST = "E200_LAST"
LATE = "E175_E200_MEAN"
METRICS = ("native_box_ap50_95", "native_mask_ap50_95",
           "macro6_without_tip_curl_mask_ap50_95", "burn_mask_ap50_95", "corrosion_mask_ap50_95",
           "tip_curl_mask_ap50_95")
PUBLIC_TABLES = ("val_best_and_last.csv", "val_e2e_best_and_last.csv", "val_e2e_minus_dense.csv",
                 "val_overall_by_epoch.csv", "val_overall_by_span.csv", "val_overall_increments.csv",
                 "val_classes_by_span.csv", "val_classes_increments.csv", "val_sizes_by_span.csv",
                 "train_by_epoch.csv")
FIGURES = ("one_to_many_val_trajectory", "class_mask_architecture_delta", "phase5_training_resources")
TRAINING_FIGURES = ("phase5_native_loss_components", "phase5_joint_and_aux_losses", "phase5_native_weights_and_lr")
PAPER_ASSETS = ("PAPER_VAL.json", "val_curves.csv", "val_pr_f1.png", "val_pr_f1.pdf", "val_box_confusion.csv",
                "val_box_confusion.png", "val_box_confusion.pdf")


def document(path):
    return json.loads(path.read_bytes())


def safe_leaf(name):
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in (".", ".."), "Unsafe evidence name")
    return name


def verified_file(path, metadata):
    require(path.is_file() and path.resolve(strict=True) == path
            and path.stat().st_size == metadata["bytes"] and sha256(path) == metadata["sha256"],
            f"Evidence size or SHA256 differs: {path}")


def package(folder, stage, base=None, *, check_manifest=False):
    receipt = document(folder / "VERIFIED.json")
    index = document(folder / "INDEX_UPDATE.json")
    inventory_path = folder / "REMOTE_INVENTORY.json" if check_manifest or stage == "results" else None
    require(receipt["status"] == "VERIFIED" and receipt["stage"] == stage
            and (base is None or receipt["server_base"] == base)
            and index["status"] == "PUBLISHED" and index["sha256"] == receipt["sha256"]
            and index["indexed_source_files"] == receipt["member_count"]
            and index["archive"].endswith(f"/{folder.name}/{receipt['archive']}"),
            f"Archive and global index receipts disagree: {folder}")
    blob = folder / safe_leaf(receipt["archive"])
    verified_file(blob, {"bytes": receipt["archive_bytes"], "sha256": receipt["sha256"]})
    if inventory_path is None:
        return receipt, index, {}
    require(sha256(inventory_path) == receipt["remote_inventory_sha256"],
            f"Archive inventory SHA256 differs: {folder}")
    inventory = document(inventory_path)
    members = {row["member"]: row for row in inventory["members"]}
    require(inventory["base"] == receipt["server_base"] and inventory["stage"] == stage
            and len(members) == len(inventory["members"]) == receipt["member_count"]
            and sum(row["bytes"] for row in members.values()) == receipt["uncompressed_bytes"],
            f"Archive inventory scope, count or size differs: {folder}")
    if check_manifest:
        text = folder / "REMOTE_SHA256SUMS"
        require(sha256(text) == receipt["remote_member_manifest_sha256"]
                and sorted(text.read_text(encoding="utf-8").splitlines())
                == sorted(f"{r['sha256']}  {name}" for name, r in members.items()),
                f"Archive member manifest differs: {folder}")
    return receipt, index, members


def archived_terminal(folder, receipt, metadata):
    with tarfile.open(folder / receipt["archive"], "r|gz") as stream:
        for entry in stream:
            if entry.name == metadata["member"]:
                require(entry.isfile() and entry.size == metadata["bytes"], "Terminal archive member differs")
                with stream.extractfile(entry) as contents:
                    raw = contents.read()
                require(hashlib.sha256(raw).hexdigest() == metadata["sha256"],
                        "Terminal archive member SHA256 differs")
                return json.loads(raw)
    raise ValueError("Archive omitted its declared terminal member")


def arm_archive(folder, base, stage, arm, wrapper):
    receipt, index, members = package(folder, stage, base, check_manifest=True)
    require(receipt["arm"] == arm and receipt["seed"] == 42,
            f"Archive arm or seed differs: {folder}")
    controls = folder / "run-controls"
    for name, expected in receipt["run_control_sha256"].items():
        require(sha256(controls / safe_leaf(name)) == expected, f"Archive control bytes differ: {name}")
    outcome = receipt["run_status"]
    terminal_meta = members.get(f"{arm}/{outcome}")
    complete = outcome == "DONE.json"
    if stage == "formal":
        file_name = f"FORMAL_EXIT_{arm}.json"
        require(wrapper == document(controls / file_name)
                and wrapper["status"] == ("TRAIN_COMPLETE" if complete else "HOLD")
                and wrapper["terminal_sha256"] == (terminal_meta["sha256"] if terminal_meta else None),
                "Watcher, formal wrapper and terminal archive disagree")
    require((outcome in ("DONE.json", "HOLD.json")) == (terminal_meta is not None)
            and outcome in ("DONE.json", "HOLD.json", "WRAPPER_HOLD"), "Archive terminal state is invalid")
    terminal = archived_terminal(folder, receipt, terminal_meta) if terminal_meta else {}
    if complete:
        updates, evaluations = (4200, 160) if stage == "formal" else (105, 4)
        require((terminal["arm"], terminal["stage"], terminal["status"], terminal["seed"],
                 terminal["effective_updates"], terminal["val_passes"], terminal["TEST"], terminal["amp_skips"])
                == (arm, stage, "TRAIN_COMPLETE", 42, updates, evaluations, 0, 0),
                f"Archive DONE contradicts its accepted run clocks: {folder}")
        for ledger in ("steps", "epochs"):
            require(members[f"{arm}/{ledger}.jsonl"]["sha256"] == terminal[f"{ledger}_sha256"],
                    f"Archive ledger differs from sealed DONE: {folder}")
    return {"controls": controls, "terminal": terminal, "complete": complete, "members": members,
            "index": index, "receipt": receipt, "folder": folder}


def report_files(folder, base):
    receipt, index, members = package(folder, "results")
    extracted = folder / "extracted"
    require({str(path.relative_to(extracted).as_posix()) for path in extracted.rglob("*") if path.is_file()}
            == set(members), "Extracted report differs from the complete archived member set")
    for name, metadata in members.items():
        parts = name.split("/")
        require(len(parts) in (1, 2) and (len(parts) == 1 or parts[0] == "results")
                and metadata["server_path"] == receipt["server_base"] + "/" + name, "Unsafe report member")
        verified_file(extracted.joinpath(*(safe_leaf(part) for part in parts)), metadata)
    require((extracted / "EXIT_CODE").read_text().strip() == "0"
            and document(extracted / "DEPLOYMENT.json")["training_base"] == base,
            "Report was not produced by a successful job for this watcher run")
    root = extracted / "results"
    manifest = {}
    for row in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", 1)
        require(name not in manifest and SHA.fullmatch(expected)
                and expected == members[f"results/{safe_leaf(name)}"]["sha256"],
                f"Report checksum manifest differs: {name}")
        manifest[name] = expected
    require(set(manifest) == {p.name for p in root.iterdir()} - {"SHA256SUMS"}
            and {*PUBLIC_TABLES, "summary.json"}.issubset(manifest),
            "Report manifest omitted requested tables or other extracted files")
    return root, index, manifest


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as body:
        return list(csv.DictReader(body))


def endpoint_rows(path, formal, view):
    result = {}
    for row in csv_rows(path):
        architecture, arm, endpoint, job = (row[k] for k in ("architecture", "arm", "endpoint", "job"))
        key = (architecture, arm, endpoint, job)
        require(arm in ARMS and architecture in ("yolo11", "yolo26") and endpoint in (BEST, LAST)
                and row["prediction_view"] == view and key not in result, "Unexpected or duplicate report endpoint")
        if architecture == "yolo26":
            archive = formal[arm]
            require(archive["complete"], "An incomplete arm supplied a scored endpoint")
            for file_key, sha_key in (("checkpoint_file", "checkpoint_sha256"), ("val_receipt_file", "val_receipt_sha256")):
                metadata = archive["members"][f"{arm}/{row[file_key]}"]
                require(metadata["sha256"] == row[sha_key], f"Endpoint file SHA256 differs from archive: {key}")
        result[key] = row
    return result


def scored(row):
    metrics = tuple(float(row[key]) for key in METRICS)
    require(all(math.isfinite(value) and 0 <= value <= 1 for value in metrics), "VAL rate outside [0, 1]")
    return metrics


def archived_experiments(watch_path):
    watch = document(watch_path)
    root = watch_path.parent.parent
    base = watch["server_base"]
    require(type(watch["launch_exit"]) is int and set(watch["terminal"]) == set(ARMS)
            and set(watch["archives"]) == {"smoke", "formal"}, "Watcher has no terminal run scope")
    results = {}
    for stage, mapping in watch["archives"].items():
        require(set(mapping).issubset(ARMS), "Watcher listed an unexpected arm")
        results[stage] = {
            arm: arm_archive(root / safe_leaf(folder), base, stage, arm, watch["terminal"][arm])
            for arm, folder in mapping.items()
        }
    require({arm for arm, wrapper in watch["terminal"].items() if wrapper is not None} == set(results["formal"]),
            "An attempted formal arm lacks its terminal archive")
    return watch, root, results


def training_controls(watch, root, archives, environment, resume_path):
    common = ("CONFIG.json", "DEPLOYMENT.json", "FIXTURES.json", "REPLAY_PASS.json")
    all_arms = [item for stage in ("formal", "smoke") for item in archives[stage].values()]
    require(all_arms, "A terminal evidence package is required")
    controls = all_arms[0]["controls"]
    hashes = {leaf: sha256(controls / leaf) for leaf in common}
    require(all(item["receipt"]["run_control_sha256"].get(leaf) == hashes[leaf]
                for leaf in common for item in all_arms), "Arm archives identify different run inputs")
    config, deploy, fixtures, replay = (document(controls / leaf) for leaf in common)
    require(deploy["base"] == watch["server_base"] and deploy["commit"] == config["code_commit"]
            and deploy["source_bundle_sha256"] == config["source_bundle_sha256"]
            and config["environment_sha256"] == sha256(environment)
            and document(environment)["status"] == "PASS", "Execution, environment or source deployment differs")
    source, _, _ = package(root / "execution", "source", watch["server_base"])
    require(source["sha256"] == deploy["source_bundle_sha256"]
            and source["archive_bytes"] == deploy["source_bundle_bytes"],
            "Indexed execution bundle differs from archived train inputs")
    require(replay["status"] == fixtures["status"] == "PASS" and replay["seed"] == 42
            and (replay["steps"], replay["epochs"]) == (4200, 200)
            and replay["TRAIN"] == {"images": 668, "instances": 1266}
            and replay["TEST"] == fixtures["TEST"] == fixtures["updates"] == 0
            and set(fixtures["steps"]) == {"13", "21", "106", "355", "2060"}
            and hashes["REPLAY_PASS.json"] == config["replay_sha256"], "Seed42 replay or fixture seal differs")
    decision, resume = None, None
    if archives["formal"]:
        require(set(archives["smoke"]) == set(ARMS)
                and all(item["complete"] for item in archives["smoke"].values()),
                "Formal work lacks three completed and verified Smoke archives")
        for leaf in ("SMOKE_PASS.json", "TRAINING_PROFILE.json"):
            hashes[leaf] = sha256(controls / leaf)
            require(all(item["receipt"]["run_control_sha256"].get(leaf) == hashes[leaf]
                        for item in archives["formal"].values()), "Formal run controls disagree")
        smoke, decision = (document(controls / leaf) for leaf in ("SMOKE_PASS.json", "TRAINING_PROFILE.json"))
        smoke_dones = {arm: item["members"][f"{arm}/DONE.json"]["sha256"] for arm, item in archives["smoke"].items()}
        require(smoke["status"] == "PASS" and smoke["test_accesses"] == 0
                and smoke["config_sha256"] == hashes["CONFIG.json"] and smoke["arm_done_sha256"] == smoke_dones
                and smoke["source_sha256"] == config["source_sha256"]
                and decision["status"] == "FROZEN" and decision["smoke_pass_sha256"] == hashes["SMOKE_PASS.json"],
                "Formal weight decision does not bind the completed trials")
        require(resume_path is not None, "Formal closeout requires the archived E5 recovery proof")
        resume = document(resume_path)
        attempts = resume["reloaded_twice"]
        trial = archives["smoke"]["pcss"]
        e5 = trial["members"]["pcss/checkpoints/E005.pt"]["sha256"]
        require(resume["status"] == "PASS" and resume["TEST"] == 0 and len(attempts) == 2 and attempts[0] == attempts[1],
                "E5 independent reload parity is missing")
        row = attempts[0]
        require((row["source_state"]["checkpoint_sha256"], row["source_state"]["epoch"], row["source_state"]["step"])
                == (e5, 5, 105)
                and row["native_batch_sha256"] == fixtures["steps"]["106"]["native_batch_sha256"]
                and (row["step"], row["adamw_calls"], row["amp_skips"]) == (106, 1, 0)
                and all(SHA.fullmatch(row[field]) for field in ("master_sha256", "ema_sha256"))
                and math.isfinite(row["weighted_loss"]), "Recovery proof used a different Smoke checkpoint or U106")
        hashes["RESUME_PROOF.json"] = sha256(resume_path)
        if watch.get("supervisor") == "recovery":
            recovery_path = root / "preflight" / "CONTINUE.json"
            recovery = document(recovery_path)
            previous = recovery["original_controls_sha256"]
            require(recovery["execution_id"] == config["execution_id"]
                    and recovery["source_sha256"] == config["source_sha256"]
                    and recovery["worker_commit"] == config["code_commit"]
                    and recovery["completed_smoke_sha256"] == smoke_dones
                    and recovery["resume_proof_sha256"] == hashes["RESUME_PROOF.json"]
                    and previous["CONFIG.json"] == hashes["CONFIG.json"]
                    and recovery["pending_step"] == "trials(base, marker)" and recovery["TEST"] == 0,
                    "Admission continuation is not bound to the original successful Smoke")
            require(all(sha256(root / "preflight" / leaf) == previous[leaf] for leaf in ("LAUNCH_EXIT.txt", "SUPERVISOR.log"))
                    and (root / "preflight" / "LAUNCH_EXIT.txt").read_text().strip() == "1",
                    "Original controller failure was not preserved through admission recovery")
            hashes["CONTINUE.json"] = sha256(recovery_path)
    return config, decision, hashes


def verify_onnx(folder, selected, view):
    if folder is None:
        return None
    path = folder / "ONNX_PARITY.json"
    receipt = document(path)
    model = receipt["onnx"]
    verified_file(folder / safe_leaf(model["file"]), model)
    require(receipt["schema"] == "PCSS_PHASE5_ONNX_PARITY_V1"
            and receipt["status"] in ("PASS", "HOLD")
            and receipt["comparison"]["tensor_parity"] is (receipt["status"] == "PASS"),
            "ONNX parity receipt and tensor result disagree")
    checkpoint = receipt["checkpoint"]["sha256"]
    require(selected and checkpoint == selected["checkpoint_sha256"]
            and receipt["role"] == selected["role"] and receipt["view"] == view
            and receipt["checkpoint"]["role_state_sha256"][receipt["role"]] == selected["state_sha256"],
            "ONNX was exported from a different candidate or role")
    return {"status": receipt["status"], "view": receipt["view"], "role": receipt["role"],
            "epoch": receipt["epoch"], "checkpoint_sha256": checkpoint, "onnx_sha256": model["sha256"],
            "receipt_sha256": sha256(path), "onnx_bytes": model["bytes"],
            "max_abs_errors": {tensor["name"]: tensor["max_abs_error"] for tensor in receipt["comparison"]["tensors"]}}


def select_candidate(endpoints, optional):
    eligible = [row for key, row in endpoints.items() if key[0] == "yolo26" and key[2:] == (BEST, PRIMARY)]
    if optional and optional["status"] == "COMPLETE":
        eligible.append(optional["evidence"]["formal_best_primary"])
    if not eligible:
        return None
    require(all(row["architecture"] == "yolo26" and row["role"] == "MASTER" for row in eligible),
            "Candidate comparison requires the same native MASTER role")
    return max(eligible, key=lambda row: (scored(row)[1], scored(row)[0]))


def verify_paper(directory, selected):
    if directory is None:
        return None
    require(selected is not None, "Paper VAL requires an accepted Best candidate")
    receipt = document(directory / "PAPER_VAL.json")
    rows = dict(line.split("  ", 1)[::-1] for line in (directory / "SHA256SUMS").read_text().splitlines())
    require(set(rows) == set(PAPER_ASSETS) and all(sha256(directory / name) == expected
                                                   for name, expected in rows.items()), "Paper figures differ from their seal")
    require((receipt["status"], receipt["role"], receipt["prediction_view"], receipt["split"], receipt["images"],
             receipt["instances"], receipt["val_passes"], receipt["TEST"], receipt["train_accesses"])
            == ("PASS", "MASTER", "one_to_many", "VAL", 154, 296, 1, 0, 0)
            and receipt["checkpoint_sha256"] == selected["checkpoint_sha256"]
            and receipt["role_state_sha256"] == selected["state_sha256"]
            and receipt["formal_standard_val_receipt_sha256"] == selected["val_receipt_sha256"],
            "Paper assets use a different VAL receipt, prediction view or role state")
    return {**receipt, "asset_sha256": rows}


def verify(args):
    watch, root, archives = archived_experiments(args.watch)
    config, decision, controls = training_controls(watch, root, archives, args.environment, args.resume_proof)
    report, report_index, report_hashes = report_files(args.report, watch["server_base"])
    summary = document(report / "summary.json")
    formal = archives["formal"]
    completed = {arm for arm, item in formal.items() if item["complete"]}
    status = "COMPLETE" if completed == set(ARMS) else "PARTIAL"
    expected_decision = {**decision, "sha256": controls["TRAINING_PROFILE.json"]} if decision else None
    require((watch["launch_exit"] == 0) == (status == "COMPLETE")
            and summary["schema"] == "PCSS_PHASE5_ARCHITECTURE_COMPARISON_V1"
            and summary["status"] == status and summary["seed"] == 42 and summary["prediction_view"] == "one_to_many"
            and summary["config_sha256"] == controls["CONFIG.json"] and summary["checkpoint_binaries_rehashed"] is True
            and summary["formal_training_decision"] == expected_decision,
            "Report status, config, binary verification or training decision differs")
    jobs = {"MASTER_STANDARD", "MASTER_FIXED", "EMA_STANDARD", "EMA_FIXED"}
    for arm, row in summary["arms"].items():
        expected = "COMPLETE" if arm in completed else "HOLD" if arm in formal else "NOT_STARTED"
        require(row["status"] == expected, f"Report and watcher arm status differs: {arm}")
        if arm in completed:
            require((row["steps"], row["epochs"], row["val_receipts"]) == (4200, 200, 160)
                    and row["uncommitted_val"] == [],
                    f"Report does not contain 4200 updates and 160 committed evaluations: {arm}")
        if arm in formal:
            item = formal[arm]
            for file, digest in row["input_sha256"].items():
                expected_digest = (item["receipt"]["run_control_sha256"].get(file) or
                                   item["members"][f"{arm}/{file}"]["sha256"])
                require(expected_digest == digest, f"Summary input SHA256 differs from archived member: {arm}/{file}")
    endpoints = endpoint_rows(report / "val_best_and_last.csv", formal, "one_to_many")
    e2e = endpoint_rows(report / "val_e2e_best_and_last.csv", formal, "one_to_one")
    dense_keys = {(arch, arm, endpoint, job) for arch, names in (("yolo11", ARMS), ("yolo26", completed))
                  for arm in names for endpoint in (BEST, LAST) for job in jobs}
    require(set(summary["arms"]) == set(ARMS) and set(endpoints) == dense_keys
            and set(e2e) == {key for key in dense_keys if key[0] == "yolo26"}
            and summary["end_to_end_endpoint_rows"] == len(e2e),
            "Report lacks exact MASTER/EMA Standard/Fixed Best/Last coverage")
    for key, row in e2e.items():
        require((row["checkpoint_sha256"], row["state_sha256"]) ==
                (endpoints[key]["checkpoint_sha256"], endpoints[key]["state_sha256"]),
                f"E2E supplement changed selected role state: {key}")
    c2 = endpoints["yolo11", "pcss", BEST, PRIMARY]
    require(int(c2["epoch"]) == 185 and tuple(round(value * 100, 2) for value in scored(c2)[:2]) == (37.95, 33.42),
            "Accepted YOLO11 C2 MASTER Best benchmark differs")
    spans = {(row["architecture"], row["arm"], row["span"]): row for row in summary["primary_val"]}
    require(len(spans) == len(summary["primary_val"])
            and set(spans) == {(arch, arm, span) for arch, names in (("yolo11", ARMS), ("yolo26", completed))
                               for arm in names for span in (LAST, LATE)},
            "Summary lacks the accepted E200 and E175–E200 primary spans")
    for row in spans.values():
        scored(row)
    for key, row in endpoints.items():
        if key[-1] == PRIMARY:
            scored(row)
    optional = None
    if args.optional_report or args.optional_watch:
        from .optional_closeout import verify as verify_optional
        require(args.optional_report and args.optional_watch, "Optional report and watcher are a single evidence pair")
        optional = verify_optional(args.optional_report, args.optional_watch)
    selected = select_candidate(endpoints, optional)
    onnx = verify_onnx(args.onnx, selected, "one_to_many")
    onnx_e2e = verify_onnx(args.onnx_e2e, selected, "one_to_one")
    onnx_train_probe = document(args.onnx_train_probe) if args.onnx_train_probe else None
    if onnx_train_probe:
        views = onnx_train_probe["prediction_views"]
        require(onnx and onnx_e2e and onnx_train_probe["checkpoint_sha256"] == selected["checkpoint_sha256"]
                and onnx_train_probe["role"] == selected["role"] and onnx_train_probe["TEST"] == onnx_train_probe["VAL"] == 0
                and onnx_train_probe["training_updates"] == 0 and set(views) == {"one_to_many", "one_to_one"}
                and views["one_to_many"]["onnx_sha256"] == onnx["onnx_sha256"]
                and views["one_to_one"]["onnx_sha256"] == onnx_e2e["onnx_sha256"],
                "ONNX TRAIN input parity evidence is from a different exported checkpoint")
    paper = verify_paper(args.paper, selected)
    topology = document(args.complexity) if args.complexity else None
    if topology:
        require(topology["status"] == "PASS" and topology["dataset_reads"] == 0 and topology["imgsz"] == 640
                and [(r["architecture"], r["prediction_view"]) for r in topology["rows"]]
                == [("yolo11", "one_to_many"), ("yolo26", "one_to_many"), ("yolo26", "one_to_one")],
                "Unexpected complexity measurement")
    archived = {"report": report_index, **{f"{stage}-{arm}": item["index"]
                                          for stage, items in archives.items() for arm, item in items.items()}}
    evidence = {"status": status, "seed": 42, "TEST": 0, "code_commit": config["code_commit"],
                "source_sha256": config["source_sha256"], "environment_sha256": sha256(args.environment),
                "watch_sha256": sha256(args.watch), "report_manifest_sha256": sha256(report / "SHA256SUMS"),
                "run_controls": controls, "report_binary_rehash": True,
                "completed_formal_arms": sorted(completed),
                "formal_one_to_many_val_receipts": sum(row["val_receipts"] for row in summary["arms"].values()),
                "formal_one_to_one_endpoint_rows": len(e2e),
                "formal_one_to_one_endpoint_receipts": len({row["val_receipt_sha256"] for row in e2e.values()}),
                "onnx": onnx, "onnx_e2e": onnx_e2e, "onnx_train_probe": onnx_train_probe, "paper_val": paper,
                "recommended_yolo26_master_best": selected, "optional_comparison": optional["evidence"] if optional else None,
                "model_complexity": topology,
                "archive_packages": {name: {"path": item["archive"], "sha256": item["sha256"],
                                             "members": item["indexed_source_files"]}
                                     for name, item in archived.items()}}
    return report, report_hashes, root, summary, endpoints, e2e, spans, decision, evidence, archives, optional


def percent(value):
    return f"{float(value) * 100:.2f}"


def delta(left, right, metric="native_mask_ap50_95"):
    return f"{100 * (float(left[metric]) - float(right[metric])):+.2f}"


def markdown(root, summary, endpoints, e2e, spans, decision, evidence, optional):
    status = evidence["status"]
    formal_count = evidence["formal_one_to_many_val_receipts"]
    lines = ["# Phase 5 YOLO26 迁移结果", "",
             f"Seed42 正式矩阵为 **{status}**。冻结 TRAIN 668 张、1,266 个实例。每次 VAL 使用 154 张、296 个实例。"
             f"已核验 {formal_count} 份 one-to-many 正式 VAL 回执。one-to-one 含 {len(e2e)} 行端点记录，"
             f"对应 {evidence['formal_one_to_one_endpoint_receipts']} 份独立回执。"
             "TEST 访问为 0。", "",
             "## 主指标", "",
             "MASTER Standard 使用原生 one-to-many。Best 由 Box + Mask AP50–95 的 Fitness 选定，同分取后。"
             "E175–E200 为六个固定检查点的均值。表中数值均为百分数。", "",
             "| 架构 | 臂 | Best Epoch | Best Box | Best Mask | E200 Box | E200 Mask | E175–E200 Box | E175–E200 Mask |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arch in ("yolo11", "yolo26"):
        for arm in ARMS:
            best = endpoints.get((arch, arm, BEST, PRIMARY))
            if best is None:
                continue
            last, late = (spans[arch, arm, span] for span in (LAST, LATE))
            values = [percent(row[metric]) for row in (best, last, late) for metric in METRICS[:2]]
            lines.append(f"| {arch.upper()} | {LABELS[arm]} | {best['epoch']} | " + " | ".join(values) + " |")
    lines += ["", "## 同种子比较", "",
              "YOLO11 的 J0、J1、PCSS 分别使用已验收的 J0、C0、C2。历史 C2 的 MASTER Best 在 E185，"
              "Box AP50–95 为 37.95%，Mask AP50–95 为 33.42%。"]
    pairs = [("YOLO26 − YOLO11 J0", ("yolo26", "j0"), ("yolo11", "j0")),
             ("YOLO26 − YOLO11 J1", ("yolo26", "j1"), ("yolo11", "j1")),
             ("YOLO26 − YOLO11 PCSS", ("yolo26", "pcss"), ("yolo11", "pcss")),
             ("YOLO26 J1 − J0", ("yolo26", "j1"), ("yolo26", "j0")),
             ("YOLO26 PCSS − J1", ("yolo26", "pcss"), ("yolo26", "j1"))]
    comparisons = []
    for label, left, right in pairs:
        if (*left, BEST, PRIMARY) not in endpoints or (*right, BEST, PRIMARY) not in endpoints:
            continue
        one, two = (endpoints[*pair, BEST, PRIMARY] for pair in (left, right))
        values = [delta(one, two, metric) for metric in METRICS[:2]]
        values += [delta(spans[*left, span], spans[*right, span]) for span in (LAST, LATE)]
        values += [delta(one, two, metric) for metric in METRICS[2:]]
        comparisons.append(f"| {label} | " + " | ".join(values) + " |")
    if comparisons:
        lines += ["", "差值单位为百分点。Best 比较使用各臂按同一规则选出的检查点。", "",
                  "| 比较 | Best Box | Best Mask | E200 Mask | 后期均值 Mask | Best 去 Tip curl Macro6 Mask | Best Burn Mask | Best Corrosion Mask | Best Tip curl Mask |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|", *comparisons]
    if optional:
        lines += ["", "## 单因素权重对照", "",
                  "另从同一 COCO 权重训练 PCSS λ12，保留 SupCon ×8、A/N 配对、原生双头损失和精度策略。"
                  "冻结决策同时考虑 λ24 的后期 Mask 轨迹、六类结果和后期共享梯度幅度。"]
        other = optional["summary"]
        if optional["status"] == "COMPLETE":
            candidate = optional["evidence"]["formal_best_primary"]
            control = endpoints["yolo26", "pcss", BEST, PRIMARY]
            benchmark = endpoints["yolo11", "pcss", BEST, PRIMARY]
            late = next(row for row in other["primary_spans"] if row["arm"] == "pcss12" and row["span"] == LATE)
            lines += ["", "| 方法 | MASTER Best | Best Box | Best Mask | 后期 Box | 后期 Mask | Best Macro6 Mask |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for name, best, ending in (("YOLO26 PCSS λ12", candidate, late),
                                       ("YOLO26 PCSS λ24", control, spans["yolo26", "pcss", LATE]),
                                       ("YOLO11 C2 λ24", benchmark, spans["yolo11", "pcss", LATE])):
                values = [percent(best[key]) for key in METRICS[:2]] + [
                    percent(ending[key]) for key in METRICS[:2]] + [percent(best[METRICS[2]])]
                lines.append(f"| {name} | E{best['epoch']} | " + " | ".join(values) + " |")
            lines += ["", f"λ12 相对同架构 λ24 的 Best Box 与 Mask 差值分别为 "
                      f"{delta(candidate, control, METRICS[0])} 和 {delta(candidate, control)} pp。"
                      f"对照核验 {other['train_identity']['matched_steps']:,} 次同一输入和配对更新。"
                      "这组结果支持保留 λ24。晚期梯度比例来自四个固定批次，适合作为提出降权候选的依据。"]
        else:
            lines += ["", "λ12 按已核验的终态与已提交记录交接，计分仅使用完成的对照臂。"]
        if optional["public_tables"]:
            lines += ["", f"[λ12 对照表](../../{RESULTS}/pcss_lambda12/val_best_and_last.csv) · "
                      f"[λ12 证据](../../{RESULTS}/pcss_lambda12/CLOSEOUT.json)"]
    selected = evidence["recommended_yolo26_master_best"]
    if selected:
        variant = {"j0": "J0", "j1": "J1", "pcss": "PCSS λ24", "pcss12": "PCSS λ12"}[selected["arm"]]
        c2 = endpoints["yolo11", "pcss", BEST, PRIMARY]
        same_view = list(e2e.values()) + (optional["endpoints"]["end_to_end"] if optional else [])
        same_endpoint = next(row for row in same_view if row["checkpoint_sha256"] == selected["checkpoint_sha256"]
                             and row["state_sha256"] == selected["state_sha256"] and row["job"] == PRIMARY
                             and row["endpoint"] == BEST)
        lines += ["", "## 待审计模型", "",
                  f"分割优先候选为 **YOLO26 {variant} MASTER E{selected['epoch']}**。在同一检查点，"
                  f"相较 YOLO11 C2 的 Best Box 差值为 {delta(selected, c2, METRICS[0])} pp，"
                  f"Best Mask 差值为 {delta(selected, c2)} pp。该候选的 Macro6 Mask、实例数加权 Mask、"
                  f"Burn Mask 与 Corrosion Mask 分别为 {percent(selected[METRICS[2]])}%、"
                  f"{percent(selected['support_weighted_mask_ap50_95'])}%、{percent(selected[METRICS[3]])}%、"
                  f"{percent(selected[METRICS[4]])}%。实例数加权结果是描述统计。"]
        lines += ["", f"同一权重的 one-to-one Standard Box/Mask AP50–95 为 "
                  f"{percent(same_endpoint[METRICS[0]])}% / {percent(same_endpoint[METRICS[1]])}%。"
                  "两个视图保留各自的原生后处理。"]
    lines += ["", "架构对比只覆盖同一 Seed42 与冻结回放。单个种子上的差值和类级变化属于描述性证据。"
              "PCSS 的方法迁移、最终候选与进一步实验由独立科研审计判定。", "",
              "## 执行和工程记录", "",
              "| 臂 | 正式状态 | 已核验更新 | 正式 VAL | 总耗时 (h) | 峰值显存分配 (GiB) | 峰值显存保留 (GiB) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for arm, row in summary["arms"].items():
        resources = [f"{row[key] / unit:.2f}" if row[key] is not None else "—"
                     for key, unit in (("wall_seconds", 3600), ("peak_allocated_bytes", 2**30), ("peak_reserved_bytes", 2**30))]
        lines.append(f"| {LABELS[arm]} | {row['status']} | {row['steps']:,} | {row['val_receipts']} | "
                     + " | ".join(resources) + " |")
    if optional and optional["summary"]:
        row = optional["summary"]["candidate"]
        resources = [f"{row[key] / unit:.2f}" if row[key] is not None else "—"
                     for key, unit in (("wall_seconds", 3600), ("peak_allocated_bytes", 2**30), ("peak_reserved_bytes", 2**30))]
        lines.append(f"| PCSS λ12 | {row['status']} | {row['steps']:,} | {row['val_receipts']} | "
                     + " | ".join(resources) + " |")
    if decision:
        precision = "Proto26.cv2 局部 FP32" if decision["proto_fp32"] else "Proto26.cv2 原生 AMP"
        if decision.get("semantic_precision"):
            precision += "、原生语义头首个 Conv→BN→SiLU 局部 FP32"
        lines += ["", f"正式固定配置使用 SupCon ×{decision['supcon']}、PCSS ×{decision['pcss']} 与{precision}。"
                  "三臂均从官方 COCO 权重重新初始化。E5 恢复探针两次从同一 PCSS Smoke 检查点恢复，"
                  "通过一次真实 U106 更新得到一致的 MASTER、EMA 与损失。"
                  "该探针比较两次独立恢复执行，连续轨迹由正式逐步日志提供。"]
    onnx = evidence["onnx"]
    if onnx:
        lines += ["", f"固定尺寸 ONNX CPU 对齐结果为 **{onnx['status']}**，"
                  f"使用 {onnx['role']} E{onnx['epoch']} 的 {onnx['view']}。"
                  "RK3588 与 Jetson 的板端结果为待验证。"]
    else:
        lines += ["", "本收尾未收到可验真的 ONNX 工程回执。RK3588 与 Jetson 的板端结果为待验证。"]
    if evidence["onnx_e2e"]:
        lines += [f"同一检查点的 one-to-one 导出也记录为 **{evidence['onnx_e2e']['status']}**。"]
    if evidence["onnx_train_probe"]:
        probe = evidence["onnx_train_probe"]["prediction_views"]
        views = probe["one_to_many"]["comparison"]["fixed_postprocessing_views"]
        lines += ["", f"在固定 TRAIN 图像上，dense ONNX 在 0.001 和 0.25 置信度下分别保留 "
                  f"{views[0]['onnx_instances']} 和 {views[1]['onnx_instances']} 个预测，类别与二值掩膜均一致。"
                  "one-to-one 在该图的两个阈值保留结果同样匹配，完整 Top-300 张量仍未通过逐元素对齐。"
                  "[工程回执](../../" + RESULTS + "/ONNX_TRAIN_PARITY.json)"]
    if evidence["model_complexity"]:
        dense = [r for r in evidence["model_complexity"]["rows"] if r["prediction_view"] == "one_to_many"]
        lines += ["", f"640 FP32 融合推理图的参数量和估算 FLOPs 为 YOLO11 "
                  f"{dense[0]['parameters']:,} / {dense[0]['estimated_fused_gflops']:.2f} GFLOPs、YOLO26 "
                  f"{dense[1]['parameters']:,} / {dense[1]['estimated_fused_gflops']:.2f} GFLOPs。"
                  "估算范围为原生图，端侧时延待实机测量。"]
    if evidence["paper_val"]:
        lines += ["", f"[Box/Mask PR 和 F1](../../{RESULTS}/selected_val/val_pr_f1.pdf) · "
                  f"[Box 混淆矩阵](../../{RESULTS}/selected_val/val_box_confusion.pdf)"]
    archive = root.as_posix()
    handoff = ["# Phase 5 交接", "",
               f"Seed42 三臂正式矩阵状态为 **{status}**，已核验 {formal_count} 份正式 VAL 回执。"
               f"实际部署提交为 `{evidence['code_commit']}`。", "",
               "交接状态为等待独立科研审计。主分析使用 MASTER Standard one-to-many。"
               "同检查点 one-to-one 作为端点补充。原始逐步日志、完整检查点、评价回执与失败日志保存在 Windows 独立归档。", "",
               f"Windows 归档根目录为 `{archive}`。索引记录包和成员 SHA256，公开结果提供汇总表与证据校验清单。", "",
               "| 归档 | 成员 | SHA256 |", "|---|---:|---|"]
    for name, item in sorted(evidence["archive_packages"].items()):
        handoff.append(f"| {name} | {item['members']} | `{item['sha256']}` |")
    if optional:
        handoff += ["", f"唯一补充臂 PCSS λ12 状态为 **{optional['status']}**。"
                    f"完整证据保存于 `{optional['evidence']['windows_root']}`。"]
        if optional["public_tables"]:
            handoff += [f"[权重比较和状态回执](../../{RESULTS}/pcss_lambda12/CLOSEOUT.json)"]
    handoff += ["", "原始故障与修复证据位于取证报告。正式模型留待科研审计，RK3588 和 Jetson 实机验证待开展。", "",
                "[实验协议](PHASE5_PROTOCOL.md) · [结果](PHASE5_RESULTS.md) · [数值取证](PHASE5_NUMERICAL_REPAIR.md) · "
                f"[公开汇总](../../{RESULTS}/summary.json) · [SHA256 清单](../../{RESULTS}/SHA256SUMS)"]
    lines += ["", f"[VAL Best/Last](../../{RESULTS}/val_best_and_last.csv) · "
              f"[one-to-one 端点](../../{RESULTS}/val_e2e_best_and_last.csv) · "
              f"[类级差值](../../{RESULTS}/val_classes_increments.csv) · [交接](PHASE5_HANDOFF.md)"]
    return "\n".join(lines) + "\n", "\n".join(handoff) + "\n"


def bytes_json(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def add_header(raw, addition):
    lines = raw.decode("utf-8").splitlines(keepends=True)
    require(lines[0].startswith("# "), "Expected an existing Markdown project title")
    text = addition.encode("utf-8")
    return raw if text in raw else lines[0].encode("utf-8") + b"\n" + text + b"".join(
        line.encode("utf-8") for line in lines[1:])


def registry(raw, evidence, root, archives, optional):
    content = raw.decode("utf-8-sig")
    reader = csv.DictReader(StringIO(content))
    times = [item["terminal"] for items in archives.values() for item in items.values() if item["complete"]]
    start = min((row["started_at"] for row in times),
                default=(root / "execution" / "DEPLOYMENT.json").stat().st_mtime)
    if not isinstance(start, str):
        from datetime import datetime, timezone
        start = datetime.fromtimestamp(start, timezone.utc).isoformat()
    closed = [item["terminal"]["finished_at"] for item in archives["formal"].values() if item["complete"]]
    stopped = [document(item["controls"] / f"FORMAL_EXIT_{arm}.json")["finished_at"]
               for arm, item in archives["formal"].items()]
    end = max((*closed, *stopped, *(row["finished_at"] for row in times)), default=start)
    row = {"experiment_id": EXPERIMENT, "name": "Phase 5 YOLO26 Seed42 H200 migration",
           "status": evidence["status"] + "_PENDING_CHATGPT_AUDIT", "start_time": start, "end_time": end,
           "git_commit": evidence["code_commit"], "data_root": "FROZEN_SEED42_TRAIN_VAL_AND_ALIGNED_N",
           "data_manifest_sha256": evidence["run_controls"]["REPLAY_PASS.json"], "command": "tools/pcss_phase5/launch.sh",
           "output_dir": RESULTS,
           "summary": f"正式 one-to-many VAL {evidence['formal_one_to_many_val_receipts']} 份，"
                      f"同检查点 one-to-one 端点 {evidence['formal_one_to_one_endpoint_receipts']} 份，TEST 为 0。"}
    additions = [row]
    if optional:
        other = optional["evidence"]
        location = Path(other["windows_root"])
        watch = document(location / "watch" / "WATCH_CONCLUSION.json")
        arm = watch["terminal"]["pcss"]
        if arm:
            controls = location / safe_leaf(watch["archives"]["formal"]["pcss"]) / "run-controls"
            started = controls / "LAUNCH_START.txt"
            additions.append({**row, "experiment_id": EXPERIMENT.replace("-20261210", "-LAMBDA12-20261210"),
                "name": "Phase 5 YOLO26 Seed42 H200 PCSS fixed lambda 12",
                "status": optional["status"] + "_PENDING_CHATGPT_AUDIT",
                "start_time": started.read_text().strip(), "end_time": arm["finished_at"],
                "git_commit": other["code_commit"], "output_dir": f"{RESULTS}/pcss_lambda12",
                "data_manifest_sha256": other["archive_controls_sha256"]["REPLAY_PASS.json"],
                "summary": f"PCSS λ24→12，{other['candidate_val_rows']} 份已核验正式 VAL 回执，TEST 为 0。"})
    existing = list(reader)
    pending = []
    for registered in additions:
        claimed = [prior for prior in existing if prior["experiment_id"] == registered["experiment_id"]]
        require(not claimed or claimed == [registered], "Existing registry ID describes different Phase 5 evidence")
        if not claimed:
            pending.append(registered)
    if not pending:
        return raw
    line_end = "\r\n" if "\r\n" in content[:1000] else "\n"
    output = StringIO(newline="")
    csv.DictWriter(output, fieldnames=reader.fieldnames, lineterminator=line_end).writerows(pending)
    require(raw.endswith(b"\n"), "Experiment registry must end in a complete record")
    return raw + output.getvalue().encode("utf-8")


def publish(evidence_set, args):
    report, hashes, root, summary, endpoints, e2e, spans, decision, evidence, archives, optional = evidence_set
    adjusted = {**summary, "arms": {
        arm: {**row, "hold": ({"phase": row["hold"].get("phase")} if row["hold"] else None)}
        for arm, row in summary["arms"].items()}}
    tables = set(PUBLIC_TABLES) | {f"{name}.{ext}" for name in FIGURES for ext in ("png", "pdf")}
    if evidence["status"] == "PARTIAL":
        tables |= {name for name in hashes if name.startswith("partial_val_") and name.endswith(".csv")}
    require(tables <= set(hashes), "Verified report omitted required publication figures or tables")
    exported = {name: (report / name).read_bytes() for name in sorted(tables)}
    exported["summary.json"] = bytes_json(adjusted)
    exported["CLOSEOUT.json"] = bytes_json(evidence)
    if optional:
        for name, row in optional["public_tables"].items():
            raw = Path(row["path"]).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == row["sha256"], "Optional table changed before publication")
            exported[f"pcss_lambda12/{safe_leaf(name)}"] = raw
        exported["pcss_lambda12/CLOSEOUT.json"] = bytes_json(optional["evidence"])
    if args.paper:
        for name in PAPER_ASSETS:
            exported[f"selected_val/{name}"] = (args.paper / name).read_bytes()
    if args.training_figures:
        for name in TRAINING_FIGURES:
            for extension in ("png", "pdf"):
                leaf = f"{name}.{extension}"
                exported[leaf] = (args.training_figures / leaf).read_bytes()
    if args.complexity:
        exported["MODEL_COMPLEXITY.json"] = args.complexity.read_bytes()
    if args.onnx_train_probe:
        exported["ONNX_TRAIN_PARITY.json"] = args.onnx_train_probe.read_bytes()
    for folder, leaf in ((args.onnx, "ONNX_PARITY_DENSE.json"), (args.onnx_e2e, "ONNX_PARITY_E2E.json")):
        if folder:
            exported[leaf] = (folder / "ONNX_PARITY.json").read_bytes()
    exported["SHA256SUMS"] = "".join(f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
                                   for name, raw in sorted(exported.items())).encode("utf-8")
    results, handoff = markdown(root, summary, endpoints, e2e, spans, decision, evidence, optional)
    immutable = {REPO / RESULTS / name: raw for name, raw in exported.items()}
    immutable[REPO / DOCS / "PHASE5_RESULTS.md"] = results.encode("utf-8")
    immutable[REPO / DOCS / "PHASE5_HANDOFF.md"] = handoff.encode("utf-8")
    for path, expected in immutable.items():
        require(not path.exists() or path.read_bytes() == expected, f"Prior Phase 5 output differs: {path}")
    for name in ("PROJECT_STATE.md", "DECISION_LOG.md", "experiment_index.md"):
        path = REPO / "docs" / name
        original = path.read_bytes()
        title = "PCSS Phase 5 YOLO26 Seed42 迁移"
        text = (f"正式矩阵 {evidence['status']}，核验 {evidence['formal_one_to_many_val_receipts']} 份正式 VAL。"
                "等待独立科研审计。 "
                "[协议](pcss_phase5/PHASE5_PROTOCOL.md) · [结果](pcss_phase5/PHASE5_RESULTS.md) · "
                "[交接](pcss_phase5/PHASE5_HANDOFF.md)\n")
        entry = f"- **{title}**。{text}" if name == "experiment_index.md" else f"## {title}\n\n{text}"
        immutable[path] = add_header(original, entry)
    registry_path = REPO / "results/experiment_registry.csv"
    immutable[registry_path] = registry(registry_path.read_bytes(), evidence, root, archives, optional)
    for path, raw in immutable.items():
        if path.is_file() and path.read_bytes() == raw:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{path.name}.{uuid4().hex}.part")
        with part.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
        require(path.read_bytes() == raw, f"Publication readback differs: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path, help="Verified Windows report package root")
    parser.add_argument("--watch", required=True, type=Path, help="Windows watch/WATCH_CONCLUSION.json")
    parser.add_argument("--environment", required=True, type=Path, help="Archived environment JSON bound by CONFIG")
    parser.add_argument("--resume-proof", type=Path, help="Archived E5 PCSS resume proof, required for formal")
    parser.add_argument("--optional-report", type=Path, help="Verified independent λ12 report package")
    parser.add_argument("--optional-watch", type=Path, help="Verified independent λ12 watcher close")
    parser.add_argument("--onnx", type=Path, help="Selected dense export directory with ONNX_PARITY.json")
    parser.add_argument("--onnx-e2e", type=Path, help="Selected end-to-end export directory with ONNX_PARITY.json")
    parser.add_argument("--onnx-train-probe", type=Path, help="Verified same-export parity on one frozen TRAIN sample")
    parser.add_argument("--paper", type=Path, help="Verified selected Best paper replay directory")
    parser.add_argument("--training-figures", type=Path, help="Local plots from the verified core training CSV")
    parser.add_argument("--complexity", type=Path, help="Verified CPU architecture measurement receipt")
    parser.add_argument("--publish", action="store_true", help="Write the verified aggregate results and registry")
    args = parser.parse_args()
    for field in ("report", "watch", "environment", "resume_proof", "optional_report", "optional_watch",
                  "onnx", "onnx_e2e", "onnx_train_probe", "paper", "training_figures", "complexity"):
        value = getattr(args, field)
        if value:
            setattr(args, field, value.resolve(strict=True))
    verified = verify(args)
    if args.publish:
        publish(verified, args)
    print(json.dumps(verified[8], indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
