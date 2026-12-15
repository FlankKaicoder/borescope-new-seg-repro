"""D02 exports are native state-dict subsets. Never transfer the decoder or detector heads."""

from pathlib import Path

from scripts.pcss_phase7.stages.inputs import BASE, PREFIX
from tools.exp18.common import require, sha256
from . import plan

ALLOWED = tuple(f"model.{i}." for i in range(23)) + tuple(
    f"model.23.proto.{name}." for name in ("feat_refine", "feat_fuse", "cv1", "upsample", "cv2"))
FORMAT = "P7_D02_FROZEN_PREFIX_V1"


def subset(model):
    return {k: t.detach().cpu().clone() for k, t in model.state_dict().items() if k.startswith(ALLOWED)}


def split(model):
    return [dict((k, v.detach().cpu()) for k, v in model.state_dict().items() if k.startswith(ALLOWED) == val)
            for val in (True, False)]


def make(model, task, source, policy, stage, step):
    from tools.exp18.checkpoint import state_hash
    require(task in plan.TASKS and (stage, step) in (("smoke", 3), ("formal", 2000)), "Prefix stage")
    values = subset(model)
    after = state_hash(values)
    require(source != after and len(values) and all(k.startswith(ALLOWED) for k in values), "No transferred change")
    return dict(format=FORMAT, task=task, stage=stage, updates=step, seed=42, population=plan.PIN,
                start=plan.INITIAL, b05=PREFIX["sha256"], policy=policy, before=source, after=after, values=values)


def _install(model, path, pin, task, *, smoke=False):
    import torch
    from tools.exp18.checkpoint import state_hash
    from tools.pcss_phase5.model import _validate_topology
    path = Path(path)
    require(task in plan.TASKS and path.is_relative_to(BASE/task)
            and path.resolve(strict=True) == path and path.is_file() and sha256(path) == pin,
            "Unrecognized D02 prefix")
    stage = "smoke" if smoke else "formal"
    if not smoke:
        require(path == BASE/task/"formal"/"prefix_final.pt", "Only the sealed final prefix is transferable")
    data = torch.load(path, map_location="cpu", weights_only=True)
    require(data["format"] == FORMAT and data["seed"] == 42 and data["start"] == plan.INITIAL
            and data["stage"] == stage and data["task"] == task and data["updates"] == (3 if smoke else plan.N)
            and data["b05"] == PREFIX["sha256"] and data["population"] == plan.PIN, "Transfer scope")
    _validate_topology(model)
    before, other = split(model)
    target = data["values"]
    protected = state_hash(other)
    require(set(before) == set(target) and all(k.startswith(ALLOWED) for k in target)
            and data["before"] == state_hash(before) and data["after"] == state_hash(target)
            and data["before"] != data["after"], "Expected the unmodified B05 native prefix")
    for k, value in target.items():
        require(value.shape == before[k].shape and value.dtype == before[k].dtype and torch.isfinite(value).all(),
                "Prefix tensor mismatch")
    with torch.no_grad():
        native = model.state_dict()
        for k, value in target.items():
            native[k].copy_(value)
    after, untouched = split(model)
    require(state_hash(after) == data["after"] and protected == state_hash(untouched), "Protected head changed")
    return dict(task=task, updates=data["updates"], stage=stage, sha256=pin, policy=data["policy"],
                source=data["before"], result=data["after"], protected=protected, tensors=len(target))


def install(model, path, pin, task):
    """Use on a fresh native seven-class B05 E000 model, before optimizer or EMA construction."""
    import json
    path = Path(path)
    require(task in plan.TASKS and path == BASE/task/"formal"/"prefix_final.pt",
            "Smoke and non-final artifacts are not transferable")
    receipt = path.parent/"DONE.json"
    require(receipt.resolve(strict=True) == receipt and receipt.is_file(), "Missing completed upstream")
    done = json.loads(receipt.read_bytes())
    require(done["task"] == task and done["prefix"] == pin and done["stage"] == "formal"
            and done["status"] == "PASS_D02" and done["effective_updates"] == plan.N
            and done["population"] == plan.PIN and done["VAL"] == done["TEST"] == 0,
            "Unapproved D02 completion")
    proof = _install(model, path, pin, task)
    # A separately authorized downstream seed may have a different head. Match the transplanted subset
    # while requiring its own protected tensors to remain byte-identical across this installation.
    require(all(done["transfer"][k] == v for k, v in proof.items() if k != "protected")
            and proof["policy"] == done["policy"], "Transfer receipt mismatch")
    return proof
