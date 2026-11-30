"""Restore the two accepted PCSS E50 V1 checkpoints at their committed boundaries."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path

from tools.exp18.common import digest, require
from tools.exp18.schedule import point


ORIGIN_COMMIT = "8b90519ff7f0fc7281bc71ffb21eab8c614fd97d"
CONFIG_SHA256 = "55f320088042b84875ef5a30993a6fce4c72d3d094c589e710d42a91ddb4bcb5"
COMPLETE_SHA256 = "d0913aae3e8c55ef20a66cc610d1cc4c8a00324c8e490a46a81907397ee599ba"
ACCEPTANCE_SHA256 = {
    "pilot_a": "67e297bb42c6eb08ee5512a1a0ba4eb7d209b4cd7c0103ec9c0d97335794e49c",
    "pilot_an": "686b9b413248965c39b38d16f3ea29f8208e58f57fb54dcf04f3c80d7290936e",
}
CHECKPOINT_RECEIPT_SHA256 = {
    "pilot_a": "aaf62a605bab2b3416c3d6821a4c00a39f43f0def68cc0c64e962dec418f1714",
    "pilot_an": "8f8d5348daf6c76ac506b2d13a8b4ef6c63b9cdebff24bf45f9a86cc81642bf3",
}
CHECKPOINT_FILE = "checkpoints/E050.pt"
EPOCH, STEP, ACTIVE_STEPS = 50, 1050, 975
DECODER_PREFIX = "pcss_decoder."
BN_SUFFIXES = (".running_mean", ".running_var", ".num_batches_tracked")
STATE_KEYS = {"schema", "bindings", "epoch", "step", "state", "ema", "optimizer", "scheduler", "scaler",
              "rng", "backend", "model_config", "class_names", "role_state_sha256"}


def _bound_bytes(path, expected, *, size=None):
    require(path.resolve(strict=True) == path and path.is_file(), "Pilot origin path escaped: " + str(path))
    raw = path.read_bytes()
    require((size is None or len(raw) == size) and hashlib.sha256(raw).hexdigest() == expected,
            "Pilot origin artifact bytes differ: " + str(path))
    return raw


def _bound_json(path, expected):
    return json.loads(_bound_bytes(path, expected))


def _bn(state, *, role):
    tracked = {name: tensor for name, tensor in state.items() if name.endswith(BN_SUFFIXES)}
    prefixes = {name.rsplit(".", 1)[0] for name in tracked}
    require(prefixes and set(tracked) == {prefix + suffix for prefix in prefixes for suffix in BN_SUFFIXES},
            f"{role} checkpoint has incomplete BatchNorm buffers")
    return tracked


def _verify_payload(record, bindings, accepted, checkpoint):
    import torch
    from tools.exp18.checkpoint import _tree, backend_state, state_hash
    from tools.exp18.data import CLASSES

    require(set(record) == STATE_KEYS and record["schema"] == "PCSS_V04_PILOT_CHECKPOINT_V1"
            and record["bindings"] == bindings and record["epoch"] == EPOCH and record["step"] == STEP,
            "Expected the exact accepted Pilot E50 V1 payload and bindings")
    require(record["class_names"] == dict(enumerate(CLASSES)) and isinstance(record["model_config"], dict),
            "Pilot model configuration or class order differs")
    _tree(record)  # Enforce CPU-only transport and finite checkpoint tensors before publication.
    master, ema = record["state"], record["ema"]
    require(set(ema) == {"state", "updates", "head_active_updates"} and ema["updates"] == STEP
            and ema["head_active_updates"] == accepted["decoder_updates"] == ACTIVE_STEPS,
            "EMA clocks differ from the accepted Pilot E50 ledger")
    require(master.keys() == ema["state"].keys() and any(name.startswith(DECODER_PREFIX) for name in master)
            and all(t.shape == ema["state"][name].shape and t.dtype == ema["state"][name].dtype
                    for name, t in master.items()), "MASTER and EMA tensor layouts differ")
    roles = {"MASTER": state_hash(master), "EMA": state_hash(ema["state"])}
    require(roles == record["role_state_sha256"] == checkpoint["role_state_sha256"], "E50 role SHA differs")
    master_bn, ema_bn = _bn(master, role="MASTER"), _bn(ema["state"], role="EMA")
    require(master_bn.keys() == ema_bn.keys(), "MASTER and EMA BN schema differ")

    optimizer, schedule = record["optimizer"], record["scheduler"]
    expected = point(STEP, 200)
    require(set(optimizer) == {"state", "param_groups"} and optimizer["state"], "Missing E50 AdamW state")
    groups = optimizer["param_groups"]
    require([group["param_group"] for group in groups] == ["weight", "bn", "bias"]
            and [group["lr"] for group in groups] == expected["lr"]
            and [group["weight_decay"] for group in groups] == expected["weight_decay"]
            and all(list(group["betas"]) == expected["betas"] and group["eps"] == 1e-8 for group in groups),
            "E50 AdamW groups do not match the H200 boundary")
    indexed = [identifier for group in groups for identifier in group["params"]]
    require(len(set(indexed)) == len(indexed) and set(optimizer["state"]) <= set(indexed),
            "Missing or duplicated AdamW parameter IDs")
    for slot in optimizer["state"].values():
        require(set(slot) >= {"step", "exp_avg", "exp_avg_sq"} and isinstance(slot["step"], torch.Tensor)
                and slot["step"].numel() == 1 and float(slot["step"]) in (STEP, ACTIVE_STEPS)
                and slot["exp_avg"].shape == slot["exp_avg_sq"].shape,
                "AdamW moment or update clock differs from the E50 boundary")

    require(schedule["last_epoch"] == EPOCH - 1 and schedule["_step_count"] == EPOCH + 1
            and schedule["base_lrs"] == [.01, .01, .01] and schedule["_last_lr"] == expected["lr"]
            and schedule["lr_lambdas"] == [None, None, None], "E50 LambdaLR cursor or H200 learning rate differs")
    require(record["scaler"] == {"scale": 1., "growth_factor": 2., "backoff_factor": .5,
                                "growth_interval": 2000, "_growth_tracker": STEP},
            "E50 GradScaler must preserve its original unskipped update and growth clock")
    rng = record["rng"]
    require(set(rng) == {"torch", "python", "numpy", "cuda"} and isinstance(rng["python"], tuple)
            and isinstance(rng["numpy"], tuple) and len(rng["numpy"]) == 5 and rng["numpy"][0] == "MT19937"
            and rng["numpy"][1].shape == (624,) and rng["numpy"][1].dtype == torch.int64
            and isinstance(rng["cuda"], list) and len(rng["cuda"]) == 1
            and all(t.dtype == torch.uint8 and t.ndim == 1 and t.numel() for t in (rng["torch"], *rng["cuda"])),
            "Incomplete Python, NumPy, Torch CPU or single-CUDA RNG state")
    backend = record["backend"]
    require(backend.keys() == backend_state().keys() and backend["deterministic_algorithms"] is True
            and backend["matmul_allow_tf32"] is False and backend["cudnn_allow_tf32"] is True,
            "E50 deterministic or backend state differs")
    return {"MASTER": roles["MASTER"], "EMA_model": roles["EMA"], "EMA": state_hash(ema),
            "MASTER_BN": state_hash(master_bn), "EMA_BN": state_hash(ema_bn),
            **{name: state_hash(record[key]) for name, key in (("AdamW", "optimizer"), ("LambdaLR", "scheduler"),
               ("GradScaler", "scaler"), ("RNG", "rng"), ("backend", "backend"))}}


def verify_sources(original_root, arm):
    """Verify the sealed source and deserialize the exact E50 payload onto CPU."""
    import torch
    from tools.exp18.checkpoint import state_hash
    from . import pilot_report, pilot_run
    from .pilot_packets import FROZEN_SUMMARY_SHA256

    require(arm in ACCEPTANCE_SHA256, "Unknown PCSS continuation arm")
    root = Path(original_root).absolute()
    require(root.resolve(strict=True) == root and root.is_dir(), "Original Pilot root must be a real read-only directory")
    owned = root / arm
    config = _bound_json(root / "CONFIG.json", CONFIG_SHA256)
    complete = _bound_json(root / "PILOT_COMPLETE.json", COMPLETE_SHA256)
    require(config["profile"] == pilot_run.FROZEN_PROFILE and config["code_commit"] == ORIGIN_COMMIT
            and complete["status"] == "ACCEPTED_TWO_SERIAL_ARMS" and complete["arms"] == list(ACCEPTANCE_SHA256)
            and complete["acceptance_sha256"] == ACCEPTANCE_SHA256 and complete["effective_updates"] == 2 * STEP
            and complete["VAL"] == 80 and complete["TEST"] == 0, "Accepted Pilot scope or execution identity differs")
    accepted = _bound_json(owned / "ACCEPTED.json", ACCEPTANCE_SHA256[arm])
    start = _bound_json(owned / "START.json", accepted["start_sha256"])
    done = _bound_json(owned / "DONE.json", accepted["done_sha256"])
    pilot_report.validate_start_done(start, done, arm)
    bindings = {"arm_id": arm, "code_commit": ORIGIN_COMMIT, "config_sha256": digest(config["profile"]),
                "execution_id": config["execution_id"], "source_sha256": config["source_sha256"],
                "approval_sha256": CONFIG_SHA256}
    require(accepted["status"] == "PASS" and accepted["effective_updates"] == STEP and accepted["VAL"] == 40
            and accepted["TEST"] == 0 and accepted["amp_skips"] == 0 and accepted["arm"] == arm
            and accepted["decoder_updates"] == ACTIVE_STEPS and start["bindings"] == bindings
            and start["config_sha256"] == bindings["config_sha256"], "Original Pilot acceptance, config or E50 clock differs")
    require(start["prior_acceptance_sha256"] == (ACCEPTANCE_SHA256["pilot_a"] if arm == "pilot_an" else None),
            "Original Pilot serial arm provenance differs")

    ledgers = {kind: accepted[f"{kind}_sha256"] for kind in ("steps", "epochs")}
    require(all(done[f"{key}_sha256"] == value for key, value in ledgers.items()), "Accepted journal SHAs disagree")
    steps, epochs = ([json.loads(line) for line in _bound_bytes(owned / f"{kind}.jsonl", ledgers[kind]).splitlines()]
                     for kind in ("steps", "epochs"))
    require(pilot_report.validate_steps(steps, arm) == done["frozen_class_exposures"] == pilot_run.FROZEN_CLASS_COUNTS,
            "Original Pilot TRAIN ledger exposure differs")
    require([(row["epoch"], row["step"]) for row in epochs] == [(i, i * 21) for i in range(1, EPOCH + 1)]
            and steps[-1]["decoder_updates"] == ACTIVE_STEPS, "Original Pilot epoch journal does not close at E50")
    require(all(set(row.get("val", {})) == (set(pilot_run.VAL_JOBS) if row["epoch"] % 5 == 0 else set()) for row in epochs),
            "Original Pilot E5–E50 VAL jobs differ from the committed journal")
    checkpoint = _bound_json(owned / "checkpoints/E050.receipt.json", CHECKPOINT_RECEIPT_SHA256[arm])
    require(checkpoint == epochs[-1]["checkpoint"] == done["endpoint"]["checkpoint"]
            and epochs[-1]["val"] == done["endpoint"]["val"] and checkpoint["file"] == CHECKPOINT_FILE
            and checkpoint["epoch"] == EPOCH and checkpoint["step"] == STEP, "Original E50 checkpoint is not the one committed in the journal")
    path = owned / CHECKPOINT_FILE
    raw = _bound_bytes(path, checkpoint["sha256"], size=checkpoint["bytes"])
    record = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    hashes = _verify_payload(record, bindings, accepted, checkpoint)
    evidence = {"arm": arm, "origin_root": str(root), "origin_checkpoint_path": str(path), "bindings": bindings,
                "origin_config_sha256": CONFIG_SHA256, "origin_completion_sha256": COMPLETE_SHA256,
                "origin_acceptance_sha256": ACCEPTANCE_SHA256[arm], "origin_done_sha256": accepted["done_sha256"],
                "origin_start_sha256": accepted["start_sha256"], "checkpoint_receipt_sha256": CHECKPOINT_RECEIPT_SHA256[arm],
                "checkpoint": checkpoint, "checkpoint_payload_sha256": state_hash(record), "state_hashes": hashes,
                "initialization": {key: start[key] for key in pilot_report.INITIAL_IDENTITIES},
                "journal": {"steps_sha256": ledgers["steps"], "epochs_sha256": ledgers["epochs"],
                            "committed_steps": STEP, "committed_epochs": EPOCH,
                            "last_step_sha256": digest(steps[-1]), "last_epoch_sha256": digest(epochs[-1]),
                            "last_step_replay": {key: steps[-1][key] for key in pilot_run.IDENTITY_KEYS}},
                "best": done["endpoint"]["best"], "e50_val_identity": accepted["val_identity"],
                "next_cursor": {"epoch": EPOCH + 1, "epoch_index": EPOCH, "batch_index": 0, "step": STEP + 1,
                                "frozen_replay_summary_sha256": FROZEN_SUMMARY_SHA256, "schedule": point(STEP + 1, 200)}}
    return record, evidence


def _check_optimizer_mapping(adapter, record):
    from tools.exp18.checkpoint import optimizer_names

    names = optimizer_names(adapter.model, adapter.optimizer)
    parameters = dict(adapter.model.named_parameters())
    current = adapter.optimizer.state_dict()["param_groups"]
    original = record["optimizer"]["param_groups"]
    active = {name for name, parameter in parameters.items() if parameter.requires_grad}
    require(active == {name for name in parameters if ".dfl" not in name}, "Native DFL or PCSS trainability differs")
    by_name = {}
    for fresh_group, stored_group, group_names in zip(current, original, names, strict=True):
        require({k: v for k, v in fresh_group.items() if k != "lr"}
                == {k: v for k, v in stored_group.items() if k != "lr"},
                "AdamW parameter order or group defaults differ from the pinned Pilot builder")
        for identifier, name in zip(stored_group["params"], group_names, strict=True):
            slot = record["optimizer"]["state"].get(identifier)
            if name not in active:
                require(slot is None, "Frozen native parameter has an AdamW slot: " + name)
                continue
            clock = ACTIVE_STEPS if name.startswith(DECODER_PREFIX) else STEP
            require(slot is not None and float(slot["step"]) == clock
                    and all(slot[key].shape == parameters[name].shape and slot[key].dtype == parameters[name].dtype
                            for key in ("exp_avg", "exp_avg_sq")), "AdamW slot or clock differs: " + name)
            by_name[name] = clock
    require(by_name.keys() == active, "AdamW ordered state does not cover exactly the trainable parameters")
    return names, by_name


def restore_adapter(adapter, checkpoint_record, *, source_evidence):
    """Load into the authenticated Pilot builder graph, then prove the complete round trip."""
    import torch
    from tools.exp18.checkpoint import (_restore_rng, _rng_for_safe_pickle, _tree, backend_state,
                                         restore_backend, state_hash)

    record = checkpoint_record
    require(state_hash(record) == source_evidence["checkpoint_payload_sha256"]
            and record["bindings"] == source_evidence["bindings"], "E50 payload changed after CPU verification")
    model, optimizer, scheduler, scaler, ema = (adapter.model, adapter.optimizer, adapter.scheduler, adapter.scaler, adapter.ema)
    require(torch.cuda.is_initialized() and torch.cuda.device_count() == 1
            and isinstance(optimizer, torch.optim.AdamW) and isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
            and isinstance(scaler, torch.amp.GradScaler) and scaler.is_enabled() and ema.head_prefix == DECODER_PREFIX
            and ema.updates == 0 and ema._pending_active is None
            and all(p.device.type == "cuda" and p.grad is None for p in model.parameters())
            and state_hash(model.yaml) == state_hash(record["model_config"]) and model.names == record["class_names"],
            "Continuation adapter differs from the unupdated original Pilot builder")
    require(all(fn(i) == (1 - i / 200.) * .99 + .01 for fn in scheduler.lr_lambdas for i in range(200)),
            "The constructor did not restore the original H200 LR callable")
    names, clocks = _check_optimizer_mapping(adapter, record)
    model.load_state_dict(record["state"], strict=True)
    ema.load_state_dict(record["ema"])
    optimizer.load_state_dict(record["optimizer"])
    scheduler.load_state_dict(record["scheduler"])
    scaler.load_state_dict(record["scaler"])
    model.train()
    ema.ema.eval()
    require(not getattr(model, "end2end", False), "Unexpected mutable end-to-end loss state in YOLO11n-seg")
    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    restore_backend(record["backend"])
    _restore_rng(record["rng"])

    master = _tree(model.state_dict(), native=True)
    average = _tree(ema.state_dict(), native=True)
    actual = {"MASTER": state_hash(master), "EMA_model": state_hash(average["state"]), "EMA": state_hash(average),
              "MASTER_BN": state_hash(_bn(master, role="MASTER")), "EMA_BN": state_hash(_bn(average["state"], role="EMA")),
              "AdamW": state_hash(_tree(optimizer.state_dict(), native=True)), "LambdaLR": state_hash(scheduler.state_dict()),
              "GradScaler": state_hash(scaler.state_dict()), "backend": state_hash(backend_state()),
              "RNG": state_hash(_rng_for_safe_pickle(native=True))}
    expected = source_evidence["state_hashes"]
    mismatches = [key for key in actual if actual[key] != expected[key]]
    require(not mismatches and model.training and not ema.ema.training and ema._pending_active is None
            and all(p.grad is None for p in model.parameters()), "E50 state failed exact round-trip: " + ", ".join(mismatches))
    return {**source_evidence, "status": "EXACT_E50_RESTORE_PASS", "restored_state_hashes": actual,
            "current_scheduler_epoch_index": scheduler.last_epoch, "current_lr": [group["lr"] for group in optimizer.param_groups],
            "ema_updates": ema.updates, "decoder_updates": ema.head_active_updates,
            "optimizer_parameter_order_sha256": digest(names), "optimizer_update_clocks_sha256": digest(clocks),
            "optimizer_parameter_tensors": len(clocks), "BN_buffers_per_role": len(_bn(master, role="MASTER")),
            "sampler_source": "exact accepted epoch-end cursor and sealed H200 replay, no persistent TRAIN workers"}


def restore_exact(original_root, arm, coco, weights):
    """Use the unchanged Pilot builder for structure and resume only from the bound E50 state."""
    from .pilot_run import init_state

    payload, source = verify_sources(original_root, arm)
    adapter, initial = init_state(coco, weights)
    require(initial == source["initialization"], "The pinned Pilot builder identities changed")
    evidence = restore_adapter(adapter, payload, source_evidence=source)
    return adapter, evidence
