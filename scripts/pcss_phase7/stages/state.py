"""Strict import of a frozen P5/P6 training state into an isolated P7 adapter."""
from pathlib import Path

from tools.exp18.common import require, sha256
from .inputs import ARMS, BASE, CHECKPOINTS, PREFIX, SEEDS


def weights(epoch):
    return .1 + (.8 - .1) * max(1. - epoch / 199, 0.)


def check_path(path, pin):
    path = Path(path)
    require(path.is_relative_to(BASE) and not {"test", "val", "tests"}.intersection(
            s.lower() for s in path.parts) and path.resolve(strict=True) == path
            and path.is_file() and sha256(path) == pin, "P7 input path or hash differs")
    return path


def moments(adapter, payload):
    """Remap AdamW slots by parameter name, never by changed group indices."""
    from tools.exp18.checkpoint import optimizer_names
    old = payload["optimizer"]
    current = adapter.optimizer.state_dict()
    names = optimizer_names(adapter.model, adapter.optimizer)
    require(not current["state"] and len(old["param_groups"]) == len(names) == 3, "AdamW structure")
    shaped = dict(adapter.model.named_parameters())
    restored = 0
    for group, source, current_names, saved_names in zip(current["param_groups"], old["param_groups"],
                                                        names, payload["optimizer_names"], strict=True):
        for field in ("param_group", "weight_decay", "betas", "eps", "amsgrad"):
            require(source[field] == group[field], f"AdamW {field}")
        slots = dict(zip(saved_names, source["params"], strict=True))
        require(len(slots) == len(saved_names) and set(slots) <= set(current_names), "Removed source tensor")
        for name, dest in zip(current_names, group["params"], strict=True):
            if name not in slots:
                require(name.startswith(("region_projection.", "pcss_decoder.")), "Missing native moments")
                continue
            value = old["state"][slots[name]]
            require(all(value[key].shape == shaped[name].shape for key in ("exp_avg", "exp_avg_sq"))
                    and int(value["step"]) == (payload["ema"]["head_active_updates"]
                    if name.startswith("pcss_decoder.") else payload["step"]), "AdamW source clocks")
            current["state"][dest] = value
            restored += 1
    require(restored == len(old["state"]), "Unexpected AdamW state")
    adapter.optimizer.load_state_dict(current)


def transfer(adapter, path, state_key, *, inherit_scaler):
    import torch
    from tools.exp18.checkpoint import state_hash
    from tools.pcss_phase5 import runtime as rt
    path = check_path(path, CHECKPOINTS[state_key])
    source = torch.load(path, weights_only=True, map_location="cpu")
    task, file = state_key.split("/")
    epoch = int(file[1:4])
    require(source["schema"] == "PCSS_PHASE5_FULL_CHECKPOINT_V1"
            and source["policy"]["arm"] == ARMS[task] and source["epoch"] == epoch
            and source["step"] == epoch * 21 == source["ema"]["updates"]
            and source["criterion"]["updates"] == epoch
            and abs(source["criterion"]["o2m"] - weights(epoch)) < 1e-12
            and source["class_names"] == dict(adapter.model.names)
            and source["model_config"] == adapter.model.yaml
            and state_hash(source["state"]) == source["role_state_sha256"]["MASTER"], "Source payload")
    allowed = {("j0", "j1"): "region_projection.", ("j1", "pcss"): "pcss_decoder."}
    src, dst = ARMS[task], adapter.model._phase5_arm
    require(src == dst or (src, dst) in allowed, "Unknown auxiliary transition")
    missing, extra = adapter.model.load_state_dict(source["state"], strict=src == dst)
    require(not extra and (not missing if src == dst else len(missing) == 4
            and all(name.startswith(allowed[src, dst]) for name in missing)), "Unexpected state mismatch")
    adapter.ema.ema.load_state_dict(adapter.model.state_dict(), strict=True)
    require(adapter.ema.updates == 0, "EMA must start fresh")
    moments(adapter, source)
    if inherit_scaler:
        adapter.scaler.load_state_dict(source["scaler"])
    for name, value in source["criterion"].items():
        setattr(adapter.model.criterion, name, value)
    require(source["criterion"] == rt.criterion_state(adapter.model, epoch) if inherit_scaler else True,
            "Historical native epoch clock")
    return dict(parent=state_key, sha256=CHECKPOINTS[state_key], epoch=epoch, step=source["step"],
                source_master=source["role_state_sha256"]["MASTER"], new_tensors=sorted(missing),
                prior_lr=[float(g["lr"]) for g in source["optimizer"]["param_groups"]])
