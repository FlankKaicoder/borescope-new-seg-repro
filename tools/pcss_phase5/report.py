"""Verify and compare accepted YOLO11 Seed42 with the matching YOLO26 arms."""
import argparse
from pathlib import Path
import math

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.schedule import mathematical_lr
from tools.pcss_phase2 import report as previous
from tools.pcss_phase3 import report_final as phase3
from tools.pcss_phase4 import report_seed42
from tools.pcss_v04 import pilot_report as pilot
from .eval import ARMS, DENSE, END_TO_END, EVALUATOR_SHA256, endpoint_selection


ARCHITECTURES = ("yolo11", "yolo26")
MATCHED_HISTORY = {"j0": "j0", "c0": "j1", "c2": "pcss"}
E200, LATE, BEST = "E200_LAST", "E175_E200_MEAN", "BEST_STANDARD_FITNESS"
PRIMARY = "MASTER_STANDARD"
GROUPS = {"overall": phase3.KEYS, "classes": phase3.CLASS_KEYS, "sizes": phase3.SIZE_KEYS}


def describe(arm):
    return {"status": arm.status, "steps": len(arm.steps), "epochs": len(arm.epochs),
            "val_receipts": sum(map(len, arm.evaluations.values())), "hold": arm.hold,
            "input_sha256": arm.input_sha256, "uncommitted_val": arm.outside_epoch_ledger,
            "wall_seconds": arm.done.get("seconds") if arm.done else None,
            "peak_allocated_bytes": max((r["peak_allocated_bytes"] for r in arm.steps), default=None),
            "peak_reserved_bytes": max((r["peak_reserved_bytes"] for r in arm.steps), default=None)}


def verify_train(arm, profile):
    exposures = 0
    weight = profile["arms"][arm.name]["proto_weight"]
    for i, row in enumerate(arm.steps, 1):
        epoch, batch = divmod(i - 1, previous.BATCHES)
        expected = mathematical_lr(i, previous.EPOCHS)
        require((row["step"], row["epoch"], row["batch_index"], row["images"]) ==
                (i, epoch + 1, batch, 28 if batch == previous.BATCHES - 1 else 32)
                and len(row["lr"]) == len(expected)
                and all(math.isclose(got, want, rel_tol=0., abs_tol=1e-14) for got, want in zip(row["lr"], expected)),
                f"Phase 5 frozen schedule differs: {arm.name}/U{i}")
        require(all(pilot.is_sha(row[key]) for key in ("native_batch_sha256", "trace_sha256"))
                and row["adamw_calls"] == 1 and row["ema_updates"] == i and row["amp_skips"] == 0,
                f"Phase 5 native TRAIN identity/optimizer clock differs: {arm.name}/U{i}")
        expected_o2m = max(1. - epoch / (previous.EPOCHS - 1), 0.) * (.8 - .1) + .1
        require(row["criterion"] == {"updates": epoch, "o2m": expected_o2m, "o2o": 1. - expected_o2m,
                                     "o2m_copy": .8, "final_o2m": .1, "total": 1.},
                f"Phase 5 native criterion clock differs: {arm.name}/U{i}")
        require(all(pilot.nonnegative(row[key]) for key in ("loss", "yolo_loss", "seconds"))
                and all(pilot.count(row[key]) for key in ("active_rois", "normal_images", "peak_allocated_bytes", "peak_reserved_bytes"))
                and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"],
                f"Phase 5 nonfinite loss or incomplete runtime telemetry: {arm.name}/U{i}")
        auxiliary = row.get("pcss_loss")
        contrast = row.get("supcon_loss")
        if arm.name == "j0":
            require(contrast in (None, 0.), f"J0 used SupCon at U{i}")
        else:
            require(pilot.nonnegative(contrast), f"Missing native SupCon objective: {arm.name}/U{i}")
        active = row["active_rois"] > 0
        require((row["normal_images"] > 0) == active
                and (not active or (arm.name == "pcss" and row["n_bn_unchanged"] is True))
                and (pilot.nonnegative(auxiliary) if active else auxiliary in (None, 0.)),
                f"Phase 5 N route or auxiliary label differs: {arm.name}/U{i}")
        if arm.name == "pcss":
            require(all(pilot.is_sha(row[k]) for k in ("matching_sha256", "roi_target_sha256", "n_replay_sha256")),
                    f"Phase 5 sealed paired identity missing: {arm.name}/U{i}")
        exposures += active
        total = row["yolo_loss"] + profile["supcon"] * (contrast or 0.) + weight * (auxiliary or 0.)
        require(row["decoder_updates"] == exposures and math.isclose(row["loss"], total, abs_tol=2e-5, rel_tol=2e-6),
                f"Phase 5 weighted loss or Decoder clock differs: {arm.name}/U{i}")


def read_run(run):
    path = run / "CONFIG.json"
    config = pilot.read_json(path)
    profile = config["profile"]
    config_sha = sha256(path)
    require(profile["seed"] == 42 and profile["test_authorized"] is False
            and profile["effective_updates_per_arm"] == previous.UPDATES and profile["epochs_per_arm"] == previous.EPOCHS
            and profile["supcon"] == 8 and profile["primary_view"] == DENSE
            and {name: profile["arms"][name]["proto_weight"] for name in ARMS} == {"j0": 0, "j1": 0, "pcss": 24},
            "Phase 5 configuration differs from the registered Seed42 H200 procedure")
    replay_path = run / "REPLAY_PASS.json"
    replay = pilot.read_json(replay_path)
    require(sha256(replay_path) == config["replay_sha256"] and replay["status"] == "PASS"
            and replay["seed"] == 42 and replay["steps"] == previous.UPDATES and replay["epochs"] == previous.EPOCHS
            and replay["TRAIN"] == {"images": 668, "instances": 1266} and replay["TEST"] == 0,
            "Phase 5 full Seed42 replay seal differs")
    if not (run / "formal").is_dir():
        return config, config_sha, None
    smoke_path, trial_path = (run / name for name in ("SMOKE_PASS.json", "TRAINING_PROFILE.json"))
    smoke, decision = (pilot.read_json(p) for p in (smoke_path, trial_path))
    require(smoke["status"] == "PASS" and smoke["seed"] == 42 and smoke["test_accesses"] == 0
            and smoke["config_sha256"] == config_sha and smoke["source_sha256"] == config["source_sha256"]
            and set(smoke["arm_done_sha256"]) == set(ARMS)
            and decision["status"] == "FROZEN" and decision["smoke_pass_sha256"] == sha256(smoke_path)
            and decision["supcon"] in (4, 8) and decision["pcss"] in (12, 24)
            and type(decision["proto_fp32"]) is bool and decision["proto_fp32"] == profile["proto_fp32"]
            and decision.get("semantic_precision") == profile.get("semantic_precision"),
            "Formal Seed42 decision is not bound to the passing trial")
    resolved = {**profile, "supcon": decision["supcon"], "proto_fp32": decision["proto_fp32"],
                "arms": {**profile["arms"], "pcss": {**profile["arms"]["pcss"], "proto_weight": decision["pcss"]}}}
    return {**config, "profile": resolved}, config_sha, {**decision, "sha256": sha256(trial_path)}


def read_arm(base, name, config, config_sha, verify_binary):
    root = base / "formal" / name
    closing = base / f"FORMAL_EXIT_{name}.json"
    if not root.is_dir():
        if closing.is_file():
            flag = pilot.read_json(closing)
            require(flag["arm"] == name and flag["status"] == "HOLD"
                    and flag["terminal_file"] is flag["terminal_sha256"] is None,
                    f"Phase 5 wrapper refers to an absent arm: {name}")
            return previous.Arm(name, "HOLD", hold=flag, input_sha256={closing.name: sha256(closing)})
        return previous.Arm(name, "NOT_STARTED")
    require(root.resolve(strict=True) == root, f"Formal arm escaped: {name}")
    paths = {leaf: root / f"{leaf}.json" for leaf in ("START", "DONE", "HOLD")}
    start, done, hold = (pilot.read_json(path) if path.is_file() else None for path in paths.values())
    require(not (done and hold), f"Conflicting terminal records: {name}")
    if not closing.is_file():
        return previous.Arm(name, "INCOMPLETE")
    flag = pilot.read_json(closing)
    terminal_file = "DONE.json" if done else "HOLD.json" if hold else None
    terminal_hash = sha256(root / terminal_file) if terminal_file else None
    require(flag["arm"] == name and flag["terminal_file"] == terminal_file and flag["terminal_sha256"] == terminal_hash
            and flag["status"] == ("TRAIN_COMPLETE" if done else "HOLD") and (not done or flag["returncode"] == 0),
            f"Phase 5 wrapper and arm disagree: {name}")
    status = "COMPLETE" if done else "HOLD"
    arm = previous.Arm(name, status, start, done, None if done else hold or flag)
    arm.input_sha256 = {path.name: sha256(path) for path in paths.values() if path.is_file()}
    arm.input_sha256[closing.name] = sha256(closing)
    if not start or status == "INCOMPLETE":
        require(not done and (not hold or hold["arm"] == name), f"Terminal arm missing START: {name}")
        return arm
    binding = start["bindings"]
    require(start["from_fresh_coco"] is True and start["arm"] == binding["arm_id"] == name
            and start["stage"] == binding["stage"] == "formal" and binding["approval_sha256"] == config_sha
            and binding["config_sha256"] == digest(config["profile"])
            and all(binding[field] == config[field] for field in ("code_commit", "execution_id", "source_sha256"))
            and start["evaluator_sha256"] == EVALUATOR_SHA256, f"Phase 5 START identity differs: {name}")
    previous.checkpoint(root, start["e0_checkpoint"], 0, verify_binary)
    for key in ("steps", "epochs"):
        path = root / f"{key}.jsonl"
        if done or path.is_file():
            rows, observed = previous.jsonl(path, done[f"{key}_sha256"] if done else None)
            setattr(arm, key, rows)
            arm.input_sha256[path.name] = observed
    require(len(arm.steps) <= previous.UPDATES and len(arm.epochs) <= previous.EPOCHS, f"Unexpected H200 horizon: {name}")
    verify_train(arm, config["profile"])
    arm.evaluations = previous.evaluations(arm, root, verify_binary)
    val_names = set()
    for items in arm.evaluations.values():
        for entry in items.values():
            reference = entry["reference"]
            path = pilot.receipt_path(root, reference)
            val_names.add(path.name)
            receipt = pilot.read_json(path)
            require(receipt["binding"]["prediction_view"] == DENSE
                    and entry["overall"]["evaluator_sha256"] == EVALUATOR_SHA256,
                    f"Phase 5 formal comparison used a different validator or prediction view: {name}")
    arm.outside_epoch_ledger = sorted(p.name for p in (root / "val").glob("validation_*.json") if p.name not in val_names)
    if done:
        require(done["status"] == "TRAIN_COMPLETE" and done["arm"] == name and done["stage"] == "formal"
                and done["TEST"] == done["amp_skips"] == 0 and done["effective_updates"] == len(arm.steps) == previous.UPDATES
                and len(arm.epochs) == previous.EPOCHS and done["val_passes"] == sum(map(len, arm.evaluations.values()))
                == previous.EVAL_COUNT and tuple(arm.evaluations) == previous.EVAL_EPOCHS and not arm.outside_epoch_ledger,
                f"Incomplete Phase 5 H200 arm: {name}")
        pilot.validate_endpoint(done["endpoint"], arm.evaluations, arm.epochs)
        actual = [sum(values) for values in zip(*(r["class_exposures"] for r in arm.steps), strict=True)]
        selected = [sum(values) for values in zip(*(r["selected_class_exposures"] for r in arm.steps), strict=True)]
        profile = config["profile"]
        expected = profile["frozen_class_exposures"] if name == "pcss" else [0] * 6
        decoder = profile["frozen_active_aux_steps"] if name == "pcss" else 0
        require(done["seed"] == 42 and selected == done["frozen_class_exposures"] == expected
                and actual == done["actual_class_exposures"] == expected
                and arm.steps[-1]["decoder_updates"] == decoder,
                f"Phase 5 frozen pair coverage or Decoder clock differs: {name}")
    return arm


def verify_parity(arms, accepted, historical):
    native = max(arms, key=lambda a: len(a.steps))
    for field in ("coco_sha256", "initial_native_sha256", "initial_native_state_sha256"):
        observed = [arm.start[field] for arm in arms if arm.start]
        require(all(pilot.is_sha(value) for value in observed) and len(set(observed)) <= 1,
                f"Phase 5 initialization differs across arms: {field}")
    for arm in arms:
        for step, counterpart in zip(arm.steps, native.steps):
            require(all(step[k] == counterpart[k] for k in ("native_batch_sha256", "trace_sha256", "step", "lr")),
                    f"Phase 5 same-seed native TRAIN replay differs: {arm.name}/U{step['step']}")
        for items in arm.evaluations.values():
            for case in items.values():
                require(case["overall"]["val_files_sha256"] == accepted["val_files_sha256"],
                        f"Phase 5 VAL population identity differs: {arm.name}")
    return {"reference_arm": native.name, "reference_steps": len(native.steps),
            "accepted_seed42_val_receipts": len(historical["overall"])}


def e2e_endpoints(base, arms):
    output = []
    for arm in arms:
        supplement = arm.done["e2e_endpoints"]
        require(set(supplement) == set(pilot.ROLES), f"E2E role coverage differs: {arm.name}")
        endpoint = arm.done["endpoint"]
        root = base / "formal" / arm.name
        for role, choices in supplement.items():
            require(set(choices) == {"BEST", "LAST"}, f"E2E Best/Last coverage differs: {arm.name}/{role}")
            for choice, jobs in choices.items():
                checkpoint, same_dense = endpoint_selection(endpoint, role, choice)
                require(set(jobs) == {f"{role}_{mode}" for mode in pilot.MODES},
                        f"E2E operating modes differ: {arm.name}/{role}/{choice}")
                for job, reference in jobs.items():
                    path = pilot.receipt_path(root, reference)
                    require(path.parent == root / "val_e2e", "E2E receipt escaped its selected output directory")
                    doc = pilot.read_json(path)
                    claim = pilot.read_json(path.with_name(path.name.replace("validation_", "begin_", 1)))
                    require(doc["binding"] == claim and claim["evaluator_sha256"] == EVALUATOR_SHA256,
                            f"E2E native evaluator or claim differs: {arm.name}/{role}/{choice}")
                    binding = {**arm.start["bindings"], "prediction_view": END_TO_END,
                               "same_checkpoint_dense_standard_receipt_sha256": same_dense["sha256"]}
                    pilot.validate_val(doc, checkpoint, checkpoint["epoch"], job, binding)
                    item = previous.normalize_pass(arm.name, checkpoint["epoch"], job, reference, doc)
                    output.append({"architecture": "yolo26", "prediction_view": END_TO_END,
                                   "endpoint": BEST if choice == "BEST" else E200,
                                   "checkpoint_file": checkpoint["file"], "val_receipt_file": reference["file"], **item["overall"]})
    return output


def tagged(architecture, rows):
    output = []
    for row in rows:
        if architecture == "yolo11" and row["arm"] not in MATCHED_HISTORY:
            continue
        arm = MATCHED_HISTORY[row["arm"]] if architecture == "yolo11" else row["arm"]
        output.append({"architecture": architecture, "prediction_view": DENSE, **row, "arm": arm})
    return output


def metric_fields(rows):
    return tuple(key for key in rows[0] if key.startswith(("native_", "macro7_", "macro6_",
                 "support_weighted_", "burn_", "corrosion_", "tip_curl_", "fixed_")))


def differences(rows, pairs, *, classwise=False):
    keys = ("span", "job", "class") if classwise else ("span", "job")
    outcomes = {}
    for record in rows:
        key = tuple(record[field] for field in keys)
        outcomes.setdefault(key, {})[record["architecture"], record["arm"]] = record
    for key, variants in outcomes.items():
        for desc, left, right in pairs:
            one, two = variants.get(left), variants.get(right)
            data = {**dict(zip(keys, key, strict=True)), "comparison": desc, "architecture": left[0], "arm": left[1],
                    "reference_architecture": right[0], "reference_arm": right[1], "available": one is not None and two is not None}
            for metric in metric_fields(rows):
                rates = metric.endswith(("_ap50", "_ap50_95", "_precision", "_recall"))
                prefix = "_delta_pp" if rates else "_delta"
                m1, m2 = one.get(metric) if one else None, two.get(metric) if two else None
                data[metric + prefix] = (m1 - m2) * (100. if rates else 1.) if m1 is not None and m2 is not None else None
            yield data


def supplement_differences(endpoints, supplement):
    dense = {(r["arm"], r["endpoint"], r["job"]): r for r in endpoints if r["architecture"] == "yolo26"}
    for row in supplement:
        reference = dense[row["arm"], row["endpoint"], row["job"]]
        require(reference["checkpoint_sha256"] == row["checkpoint_sha256"]
                and reference["state_sha256"] == row["state_sha256"], "E2E/dense comparison changed checkpoint or evaluated role")
        metrics = ("native_box_ap50_95", "native_mask_ap50_95", "macro6_without_tip_curl_mask_ap50_95",
                   "support_weighted_mask_ap50_95")
        yield {"arm": row["arm"], "endpoint": row["endpoint"], "epoch": row["epoch"], "job": row["job"],
               **{key + "_delta_pp": 100. * (row[key] - reference[key]) for key in metrics}}


def training_steps(arms):
    rows = phase3.step_rows(arms)
    original = [rec for arm in arms for rec in arm.steps]
    return [{**row, **{key: value for key, value in step["native_loss_parts"].items()},
             "criterion_o2m": step["criterion"]["o2m"], "criterion_o2o": step["criterion"]["o2o"]}
            for row, step in zip(rows, original, strict=True)]


def run_report(base, phase2_root, phase3_root, output, *, verify_binary=True, figures=True):
    accepted, _, historical = report_seed42.read(phase2_root, phase3_root)
    config, config_sha, training_decision = read_run(base)
    arms = [read_arm(base, name, config, config_sha, verify_binary) for name in ARMS]
    parity = verify_parity(arms, accepted, historical)
    done = [arm for arm in arms if arm.status == "COMPLETE"]
    partial = [arm for arm in arms if arm.status != "COMPLETE"]
    e2e = e2e_endpoints(base, done)
    endpoints = tagged("yolo11", historical["endpoints"]) + tagged("yolo26", previous.endpoints(done))
    training = tagged("yolo11", historical["training"]) + tagged("yolo26", previous.training_tables(arms)[0])
    pairs = [("architecture", ("yolo26", a), ("yolo11", a)) for a in ARMS]
    pairs += [(f"{arch}_pcss_increment", (arch, "pcss"), (arch, "j1")) for arch in ARCHITECTURES]
    pairs += [(f"{arch}_supcon_increment", (arch, "j1"), (arch, "j0")) for arch in ARCHITECTURES]
    output.mkdir(parents=True, exist_ok=False)
    table = {}
    for kind, keys in GROUPS.items():
        rows = tagged("yolo11", historical[kind]) + tagged("yolo26", previous.measured_rows(done, kind))
        fields = metric_fields(rows) if kind != "sizes" else ("gt", "mask_tp", "mask_fn", "mask_recall")
        late = previous.windows(rows, ("architecture", "prediction_view", *keys), fields)
        spans = [{"span": E200, **row} for row in rows if row["epoch"] == previous.EPOCHS] + [
            {"span": LATE, **row} for row in late]
        table[kind] = {"rows": rows, "spans": spans}
        previous.csv_rows(output / f"val_{kind}_by_epoch.csv", rows)
        previous.csv_rows(output / f"val_{kind}_by_span.csv", spans)
        previous.csv_rows(output / f"partial_val_{kind}.csv", tagged("yolo26", previous.measured_rows(partial, kind)))
        if kind != "sizes":
            previous.csv_rows(output / f"val_{kind}_increments.csv", list(differences(spans, pairs, classwise=kind == "classes")))
    previous.csv_rows(output / "val_best_and_last.csv", endpoints)
    previous.csv_rows(output / "val_e2e_best_and_last.csv", e2e)
    previous.csv_rows(output / "val_e2e_minus_dense.csv", list(supplement_differences(endpoints, e2e)))
    previous.csv_rows(output / "train_by_epoch.csv", training)
    previous.csv_rows(output / "phase5_training_steps.csv", training_steps(arms))
    compare = list(differences(table["overall"]["spans"], pairs))
    summary = {"schema": "PCSS_PHASE5_ARCHITECTURE_COMPARISON_V1",
               "status": "COMPLETE" if len(done) == len(ARMS) else "PARTIAL", "seed": 42,
               "config_sha256": config_sha, "evaluator_sha256": EVALUATOR_SHA256,
               "val_files_sha256": accepted["val_files_sha256"], "end_to_end_endpoint_rows": len(e2e),
               "arms": {arm.name: describe(arm) for arm in arms}, "train_parity": parity,
               "formal_training_decision": training_decision,
               "primary_val": [row for row in table["overall"]["spans"] if row["job"] == PRIMARY],
               "primary_contrasts": [row for row in compare if row["job"] == PRIMARY],
               "checkpoint_binaries_rehashed": verify_binary, "prediction_view": DENSE,
               "phase2_acceptance_sha256": phase3.P2_ACCEPTANCE_SHA,
               "phase3_acceptance_sha256": report_seed42.PHASE3_ACCEPTANCE}
    write_json_exclusive(output / "summary.json", summary)
    if figures:
        from .report_figures import render
        render(output, table["overall"]["rows"], table["classes"]["spans"], training)
    with (output / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as handle:
        for p in sorted(path for path in output.iterdir() if path.is_file() and path.name != "SHA256SUMS"):
            handle.write(f"{sha256(p)}  {p.name}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase5-run", type=Path, required=True)
    parser.add_argument("--phase2-results", type=Path, required=True)
    parser.add_argument("--phase3-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-checkpoints", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    run_report(args.phase5_run.resolve(strict=True), args.phase2_results, args.phase3_results, args.output,
               verify_binary=args.verify_checkpoints, figures=not args.skip_figures)


if __name__ == "__main__":
    main()
