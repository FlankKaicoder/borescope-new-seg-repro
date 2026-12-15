"""Immutable P2000 sessions and continuation receipts using the B05 RNG and optimizer format."""

import json
import os
from pathlib import Path

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_journal import fsync_directory
from . import plan, volume


def fixed(row):
    return {k: v for k, v in row.items() if k not in {"seconds", "allocated", "reserved"}}


def dataset(rows):
    fields = ("update", "source", "native", "trace", "receipt", "rois", "labels", "valid", "foreground",
              "empty_foreground", "normal_slots", "lr")
    return digest([{k: row[k] for k in fields} for row in rows])


def validate(rows, scheduled, count):
    import math
    require(len(rows) == count <= plan.N and count >= 0, "Trace length")
    for update, (row, item) in enumerate(zip(rows, scheduled[:count], strict=True), 1):
        require(row["update"] == update and row["source"] == item["step"] and row["adamw_calls"] == 1
                and row["rois"] == len(item["keys"]) == sum(row["labels"])
                and row["valid"] >= row["rois"] and all(
                    math.isfinite(row[k]) and row[k] > 0 for k in ("loss", "grad", "p3_grad", "proto_grad",
                                                                   "first_grad", "decoder_grad")), "Trace clock")
    if count == plan.N:
        require([sum(r["labels"][i] for r in rows) for i in range(6)] == plan.TOTAL, "Exposure drift")
    return dataset(rows)


def publish(source, target, pin):
    """Atomic, exclusive publication. No previous state is removed, including incomplete sessions."""
    require(source.is_file() and source.resolve(strict=True) == source and sha256(source) == pin
            and target.resolve() == target, "Publication input")
    if not target.exists():
        os.link(source, target)
        fsync_directory(target.parent)
    require(target.is_file() and sha256(target) == pin, "Conflicting immutable result")
    # Only remove the just-published staging name of this same inode. Archive members must have nlink=1.
    if source.samefile(target):
        require(source != target and target.stat().st_nlink == 2, "Unexpected published aliases")
        source.unlink()
        fsync_directory(source.parent)
    require(target.stat().st_nlink == 1, "Unexpected hard link")
    return pin


def pinned(path, pin):
    require(path.resolve(strict=True) == path and path.is_file() and sha256(path) == pin, f"Changed {path.name}")
    return json.loads(path.read_bytes())


def snap(model, opt, policy_sha, update):
    from scripts.pcss_phase6b.distill import run as kd
    return kd.bundle(model, opt, policy_sha, update, plan.PIN)


def checkpoint(root, session, policy_sha, train, history, scheduled, previous):
    import torch
    from scripts.pcss_phase6b.distill import run as kd
    from . import objective
    model, opt, _, identity = train
    step = len(history)
    population = validate(history, scheduled, step)
    objective.check_state(model, opt, identity, step)
    name = f"U{step:04d}"
    state = snap(model, opt, policy_sha, step)
    sig = kd.tree_hash(state)
    payload = dict(state=state, history=history, signature=sig, initial=digest(identity))
    logical = (session/(name+".pt")).relative_to(root).as_posix()
    path, origin = volume.locate(root, logical, step, policy_sha, writing=True)
    pin = kd.save(path, payload)
    fsync_directory(path.parent)
    require(volume.locate(root, logical, step, policy_sha) == (path, origin), "State mount changed")
    restored = torch.load(path, map_location="cpu", weights_only=True)
    require(restored["signature"] == sig == kd.tree_hash(restored["state"]) and restored["history"] == history
            and restored["initial"] == digest(identity), "Checkpoint round trip")
    receipt = dict(step=step, population=population, state=sig, previous=previous, history=digest(history),
                   policy=policy_sha, file=logical, origin=origin, sha256=pin, bytes=path.stat().st_size)
    proof = session/(name+".json")
    receipt_sha = write_json_exclusive(proof, receipt)["sha256"]
    fsync_directory(session)
    publish(proof, root/"checkpoints"/proof.name, receipt_sha)
    print("D02_STATE", step, sig, receipt_sha, flush=True)
    return receipt_sha, sig


def latest(root, pin, policy_sha, *, smoke=False):
    """Check the complete parent→child receipt chain. Never silently choose an older state."""
    order = volume.SMOKE if smoke else volume.FORMAL
    require(volume.points(root.name) == order, "D02 stage mismatch")
    directory = root/"checkpoints"
    records = sorted(directory.glob("U*.json"))
    require(directory.resolve(strict=True) == directory and records
            and [p.name for p in records] == [f"U{i:04d}.json" for i in order[:len(records)]]
            and sha256(records[-1]) == pin, "Missing, stale or nonsequential checkpoint")
    previous = None
    for path, step in zip(records, order):
        entry = pinned(path, sha256(path))
        data, origin = volume.locate(root, entry["file"], step, policy_sha)
        require(entry["step"] == step and entry["previous"] == previous and entry["policy"] == policy_sha
                and entry["origin"] == origin and data.name == path.with_suffix(".pt").name
                and data.stat().st_size == entry["bytes"] and sha256(data) == entry["sha256"], "State lineage")
        previous = sha256(path)
    return entry, data


def restore(root, pin, policy_sha, train, scheduled, *, smoke=False):
    import torch
    from scripts.pcss_phase6b.distill import run as kd
    from . import objective
    receipt, path = latest(root, pin, policy_sha, smoke=smoke)
    model, opt, _, identity = train
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    history = bundle["history"]
    state = bundle["state"]
    step = receipt["step"]
    require(bundle["initial"] == digest(identity) and kd.tree_hash(state) == receipt["state"] == bundle["signature"]
            and state["update"] == step and state["protocol"] == policy_sha and state["sample_order"] == plan.PIN
            and digest(history) == receipt["history"] and validate(history, scheduled, step) == receipt["population"],
            "Incompatible training history")
    model.load_state_dict(state["student"], strict=True)
    opt.load_state_dict(state["optimizer"])
    kd.restore_rng(state["rng"])
    objective.check_state(model, opt, identity, step)
    require(kd.tree_hash(snap(model, opt, policy_sha, step)) == receipt["state"], "Inexact continuation")
    return history


def append(handle, row):
    handle.write((json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode())
    handle.flush()


def finish(root, session, history):
    source = session/"steps.jsonl"
    with source.open("xb") as f:
        for row in history:
            append(f, row)
        os.fsync(f.fileno())
    require([json.loads(line) for line in source.read_bytes().splitlines()] == history, "Trace serialization")
    return publish(source, root/"steps.jsonl", sha256(source))
