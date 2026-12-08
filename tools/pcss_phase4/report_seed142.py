"""Validate terminal Seed142 TRAIN and frozen VAL evidence."""
import hashlib
import json
import math

from tools.exp18.common import digest, require
from tools.exp18.schedule import mathematical_lr
from tools.pcss_phase2 import report as phase2
from tools.pcss_v04 import pilot_report as pilot


SEED = 142
ARMS = ("j0", "c0", "c1", "c2")
PRESEAL = {"replay_summary_sha256": "REPLAY_PASS.json", "initialization_sha256": "INITIALIZATION_RECEIPT.json"}
AUX_ARMS = ("c1", "c2")
PCSS_CLASSES = (0, 1, 2, 3, 4, 6)


def document(path):
    require(path.is_file() and not path.is_symlink(), f"Missing regular receipt: {path}")
    contents = path.read_bytes()
    return json.loads(contents), hashlib.sha256(contents).hexdigest()


def controls(base):
    config, config_sha = document(base / "CONFIG.json")
    profile = config["profile"]
    require(profile["seed"] == SEED and profile["supcon"] == 8
            and {arm: profile["arms"][arm]["proto_weight"] for arm in ARMS}
            == {"j0": 0, "c0": 0, "c1": 24, "c2": 24}
            and all(profile["arms"][arm]["p3_weight"] == 0 and not profile["arms"][arm]["dynamic"] for arm in ARMS),
            "Seed142 method or weight bindings differ")
    identities = {"CONFIG.json": config_sha}
    preseal = {}
    for key, leaf in PRESEAL.items():
        receipt, observed = document(base / leaf)
        require(pilot.is_sha(config[key]) and observed == config[key] and receipt["status"] == "PASS",
                f"Seed142 CONFIG does not bind its passing {leaf}")
        identities[leaf] = observed
        preseal[key] = receipt
    replay = preseal["replay_summary_sha256"]
    comparison = replay["seed42_comparison"]
    require(replay["seed"] == replay["matching_seed"] == SEED and replay["epochs"] == phase2.EPOCHS
            and replay["steps"] == comparison["positional_order_changed"] == comparison["steps_compared"] == phase2.UPDATES
            and replay["active_steps"] + replay["empty_steps"] == phase2.UPDATES
            and replay["matched_polygons"] == sum(replay["matched_polygons_by_class"].values()) > 0
            and replay["class_exposures"]["5"] == replay["active_class_exposures"]["5"]
            == replay["matched_polygons_by_class"].get("5", 0) == 0
            and comparison["source_matched_geometry_changed"] > 0 and comparison["source_matched_hsv_changed"] > 0
            and comparison["same_epoch_source_comparisons"] == 668 * phase2.EPOCHS
            and replay["native_counts"] == {"images": 668, "instances": 1266,
                                             "full_batches_each_epoch": 20, "tail_images": 28}
            and all(replay[key] == 0 for key in ("test_reads", "val_reads", "gpu_initializations", "updates"))
            and len(replay["commits"]) == phase2.EPOCHS
            and all(r["epoch"] == index and r["file"] == f"epoch_{index:03d}.jsonl.gz"
                    and pilot.count(r["bytes"]) and r["bytes"] > 0
                    and all(pilot.is_sha(r[k]) for k in ("sha256", "rows_sha256"))
                    for index, r in enumerate(replay["commits"])),
            "Seed142 independent replay audit is incomplete")
    initialization = preseal["initialization_sha256"]
    unsigned = {key: value for key, value in initialization.items() if key != "preseal_sha256"}
    require(initialization["preseal_sha256"] == digest(unsigned) and set(initialization["arms"]) == set(ARMS)
            and all(initialization[k] == 0 for k in ("train_updates", "val_accesses", "test_accesses")),
            "Fresh initialization preseal evidence is incomplete")
    smoke_path = base / "SMOKE_PASS.json"
    if smoke_path.is_file():
        smoke, observed = document(smoke_path)
        require(smoke["status"] == "PASS" and smoke["seed"] == SEED and smoke["config_sha256"] == config_sha
                and smoke["source_sha256"] == config["source_sha256"]
                and smoke["val_accesses"] == smoke["test_accesses"] == 0
                and set(smoke["arm_done_sha256"]) == set(ARMS)
                and all(pilot.is_sha(sha) for sha in smoke["arm_done_sha256"].values())
                and all(smoke[key] == config[key] for key in PRESEAL), "Seed142 formal smoke binding differs")
        identities[smoke_path.name] = observed
    return config, identities, preseal


def verify_schedule(arm):
    for step, row in enumerate(arm.steps, 1):
        expected = mathematical_lr(step, phase2.EPOCHS)
        require(len(row["lr"]) == len(expected) and all(
            math.isclose(a, b, rel_tol=0., abs_tol=1e-14) for a, b in zip(row["lr"], expected)),
            f"Seed142 H200 training LR differs: {arm.name}/U{step}")


def validate_native_control(arm):
    identity_keys = ("native_batch_sha256", "trace_sha256")
    for step, row in enumerate(arm.steps, 1):
        epoch, batch = divmod(step - 1, phase2.BATCHES)
        require((row["step"], row["epoch"], row["batch_index"], row["images"])
                == (step, epoch + 1, batch, 28 if batch == phase2.BATCHES - 1 else 32)
                and all(pilot.is_sha(row[k]) if k in identity_keys else row[k] is None for k in pilot.STEP_IDENTITIES)
                and row["amp_skips"] == 0 and row["adamw_calls"] == 1 and row["ema_updates"] == step,
                f"Seed142 native replay identity or clock differs: {arm.name}/U{step}")
        require(row["active_rois"] == row["normal_images"] == row["decoder_updates"] == 0
                and all(row[k] == [0] * 6 for k in ("selected_class_exposures", "class_exposures"))
                and all(row.get(k) in (None, 0.) for k in ("pcss_loss", "pcss_ce", "pcss_dice"))
                and all(pilot.nonnegative(row[k]) for k in ("loss", "yolo_loss", "seconds"))
                and all(pilot.count(row[k]) for k in ("peak_allocated_bytes", "peak_reserved_bytes"))
                and 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"],
                f"Seed142 native run used PCSS or recorded invalid loss/resources: {arm.name}/U{step}")
        supcon = row["supcon_loss"]
        require(supcon is None if arm.name == "j0" else pilot.nonnegative(supcon),
                f"Seed142 native SupCon route differs: {arm.name}/U{step}")
        require(math.isclose(row["loss"], row["yolo_loss"] + 8 * (supcon or 0.), abs_tol=2e-5, rel_tol=2e-6),
                f"Seed142 native objective differs: {arm.name}/U{step}")


def read_arm(base, name, config, identities, replay, verify_binary):
    directory = base / "formal" / name
    marker_path = base / f"FORMAL_EXIT_{name}.json"
    if not marker_path.is_file():
        return phase2.Arm(name, "INCOMPLETE" if directory.exists() else "NOT_STARTED")
    require("SMOKE_PASS.json" in identities, "Formal Seed142 receipts appeared without a same-source smoke PASS")
    marker, marker_sha = document(marker_path)
    terminal_file = marker["terminal_file"]
    complete = marker["status"] == "TRAIN_COMPLETE"
    require(marker["arm"] == name and type(marker["returncode"]) is int and (
        complete and marker["returncode"] == 0 and terminal_file == "DONE.json"
        or marker["status"] == "HOLD" and terminal_file in (None, "HOLD.json")
    ), f"Inconsistent formal wrapper receipt: {name}")
    initial_inputs = {**identities, marker_path.name: marker_sha}
    if terminal_file is None:
        require(marker["terminal_sha256"] is None, f"Terminal hash without receipt: {name}")
        return phase2.Arm(name, "HOLD", hold=marker, input_sha256=initial_inputs)
    require(directory.resolve(strict=True) == directory and directory.is_dir(), f"Arm path escaped: {name}")
    terminal, terminal_sha = document(directory / terminal_file)
    require(terminal_sha == marker["terminal_sha256"] and terminal["arm"] == name
            and terminal["stage"] == "formal" and terminal["status"] == marker["status"],
            f"Formal wrapper terminal identity differs: {name}")
    require(not (directory / ("HOLD.json" if complete else "DONE.json")).exists(), f"Conflicting terminal records: {name}")
    arm = phase2.Arm(name, "COMPLETE" if complete else "HOLD", done=terminal if complete else None,
                     hold=None if complete else terminal, input_sha256={**initial_inputs, terminal_file: terminal_sha})
    start_path = directory / "START.json"
    if not start_path.is_file():
        require(not complete and not any((directory / leaf).exists() for leaf in ("steps.jsonl", "epochs.jsonl")),
                f"Formal records appeared without START: {name}")
        return arm
    start, start_sha = document(start_path)
    arm.start = start
    arm.input_sha256["START.json"] = start_sha
    binding = start["bindings"]
    require(start["arm"] == binding["arm_id"] == name and start["stage"] == binding["stage"] == "formal"
            and start["from_fresh_coco"] is True and binding["seed"] == SEED
            and binding["approval_sha256"] == identities["CONFIG.json"]
            and binding["config_sha256"] == digest(config["profile"])
            and all(binding[k] == config[k] for k in ("execution_id", "code_commit", "source_sha256", "replay_summary_sha256")),
            f"Seed142 START identity differs: {name}")
    phase2.checkpoint(directory, start["e0_checkpoint"], 0, verify_binary)
    for key in ("steps", "epochs"):
        path = directory / f"{key}.jsonl"
        if complete or path.is_file():
            require(not path.is_symlink(), f"Formal ledger escaped: {path}")
            rows, observed = phase2.jsonl(path, terminal[f"{key}_sha256"] if complete else None)
            setattr(arm, key, rows)
            arm.input_sha256[path.name] = observed
    require(len(arm.steps) <= phase2.UPDATES and len(arm.epochs) <= phase2.EPOCHS, f"H200 horizon exceeded: {name}")
    if name not in AUX_ARMS:
        validate_native_control(arm)
    else:
        phase2.validate_steps(arm, config["profile"])
    verify_schedule(arm)
    arm.evaluations = phase2.evaluations(arm, directory, verify_binary)
    committed = {f"validation_{epoch:03d}_{job}.json" for epoch, jobs in arm.evaluations.items() for job in jobs}
    arm.outside_epoch_ledger = sorted(p.name for p in (directory / "val").glob("validation_*.json") if p.name not in committed)
    if complete:
        require(terminal["effective_updates"] == len(arm.steps) == phase2.UPDATES and len(arm.epochs) == phase2.EPOCHS
                and terminal["val_passes"] == sum(map(len, arm.evaluations.values())) == phase2.EVAL_COUNT
                and tuple(arm.evaluations) == phase2.EVAL_EPOCHS and terminal["TEST"] == terminal["amp_skips"] == 0
                and not arm.outside_epoch_ledger, f"Incomplete Seed142 H200 arm: {name}")
        selected = [sum(column) for column in zip(*(r["selected_class_exposures"] for r in arm.steps), strict=True)]
        actual = [sum(column) for column in zip(*(r["class_exposures"] for r in arm.steps), strict=True)]
        expected = [replay["class_exposures"][str(c)] for c in PCSS_CLASSES] if name in AUX_ARMS else [0] * 6
        expected_active = [replay["active_class_exposures"][str(c)] for c in PCSS_CLASSES] if name in AUX_ARMS else [0] * 6
        decoder = replay["active_steps"] if name in AUX_ARMS else 0
        require(terminal["seed"] == SEED and selected == terminal["frozen_class_exposures"] == expected
                and actual == terminal["actual_class_exposures"] == expected_active
                and arm.steps[-1]["decoder_updates"] == terminal["decoder_updates"] == decoder,
                f"Seed142 frozen exposure/Decoder clock differs: {name}")
        pilot.validate_endpoint(terminal["endpoint"], arm.evaluations, arm.epochs)
    return arm


def validate_parity(arms, historical, accepted, initialization):
    def shared_start(key, values):
        present = [a.start[key] for a in values]
        require(all(pilot.is_sha(x) for x in present) and len(set(present)) <= 1,
                f"Seed142 common initialization differs: {key}")

    started = [arm for arm in arms if arm.start]
    shared_start("initial_native_sha256", started)
    shared_start("initial_projection_sha256", [a for a in started if a.name in ("c0", "c1", "c2")])
    shared_start("initial_decoder_sha256", [a for a in started if a.name in ("c1", "c2")])
    for arm in started:
        frozen = initialization["arms"][arm.name]
        require(all(arm.start.get(key) == val for key, val in frozen.items())
                and arm.start["initialization_preseal_sha256"] == initialization["preseal_sha256"],
                f"Seed142 fresh initialization differs from the CPU preseal: {arm.name}")
        require(arm.start["coco_sha256"] == historical[arm.name]["coco_sha256"]
                and arm.start["initial_native_sha256"] != historical[arm.name]["initial_native_sha256"]
                and arm.start["evaluator_sha256"] == accepted["evaluator_sha256"],
                f"Seed142 Seed42-control provenance differs: {arm.name}")
        for key in ("initial_projection_sha256", "initial_decoder_sha256"):
            require(arm.start[key] is None or arm.start[key] != historical[arm.name][key],
                    f"Seed142 reused Seed42 auxiliary initialization: {arm.name}/{key}")
        require(arm.name != "j0" or arm.start["initial_projection_sha256"] is None,
                "Native J0 initialized a projection")
        require(arm.name not in ("j0", "c0") or arm.start["initial_decoder_sha256"] is None,
                f"Non-PCSS arm initialized a Decoder: {arm.name}")
        for items in arm.evaluations.values():
            for item in items.values():
                row = item["overall"]
                require(row["evaluator_sha256"] == accepted["evaluator_sha256"]
                        and row["val_files_sha256"] == accepted["val_files_sha256"],
                        f"Seed142 frozen VAL/evaluator differs from Seed42: {arm.name}")
    native_fields = ("step", "epoch", "batch_index", "native_batch_sha256", "trace_sha256", "images", "lr")
    auxiliary_fields = (*pilot.STEP_IDENTITIES, "selected_class_exposures", "eligible_class_exposures",
                        "class_exposures", "active_rois", "decoder_updates")
    complete_native = max(arms, key=lambda a: len(a.steps))
    aux_arms = [a for a in arms if a.name in AUX_ARMS]
    complete_auxiliary = max(aux_arms, key=lambda a: len(a.steps))
    for arm in arms:
        for own, reference in zip(arm.steps, complete_native.steps):
            require(all(own[k] == reference[k] for k in native_fields), f"Seed142 native replay differs: {arm.name}/U{own['step']}")
        if arm.name in AUX_ARMS:
            for own, reference in zip(arm.steps, complete_auxiliary.steps):
                require(all(own[k] == reference[k] for k in auxiliary_fields),
                        f"Seed142 candidate PCSS replay/exposure differs: {arm.name}/U{own['step']}")
    return {"native_arm": complete_native.name, "native_receipts": len(complete_native.steps),
            "auxiliary_arm": complete_auxiliary.name, "auxiliary_receipts": len(complete_auxiliary.steps)}
