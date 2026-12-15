"""D02 writes only the immutable full training states to a second physical volume."""

import json
import os
from pathlib import Path
import re
import shutil

from tools.exp18.common import require, sha256
from tools.exp18.storage_journal import fsync_directory
from scripts.pcss_phase6b.p00.archive import exists, guarded, load_bytes

SYSTEM = "/root/p7_20261215"
MOUNT = "/root/autodl-tmp"
DATA = MOUNT+"/p7_d02_20261215"
TASKS = ("D02AP", "D02NP")
MiB, GiB = 2**20, 2**30
SYSTEM_MIN = 10*GiB+256*MiB
DATA_MIN = GiB
STATE = re.compile(r"(formal|smoke[0-9]{2})/(s[0-9]{2})/U([0-9]{4})\.pt")
SMOKE = (0, 2, 3)
FORMAL = tuple(range(0, 2001, 100))


def roots(task):
    require(task in TASKS, "D02 task")
    return SYSTEM+"/"+task, DATA+"/"+task


def route(task):
    system, data = roots(task)
    return dict(layout="D02_DUAL_V1", system=system, states=data,
                system_reserve=SYSTEM_MIN, data_reserve=DATA_MIN)


def points(stage):
    require(stage == "formal" or re.fullmatch("smoke[0-9]{2}", stage) and stage != "smoke00", "Stage")
    return FORMAL if stage == "formal" else SMOKE


def physical(task, name):
    """POSIX names also for off-host verification. Only full states change filesystem."""
    system, data = roots(task)
    require(isinstance(name, str) and all(re.fullmatch("[a-zA-Z0-9_.-]+", p) and p not in (".", "..")
            for p in name.split("/")), "Noncanonical D02 name")
    if not name.endswith(".pt") or name == "formal/prefix_final.pt" or re.fullmatch(
            r"smoke[0-9]{2}/smoke_prefix_only\.pt", name) and not name.startswith("smoke00/"):
        return system+"/"+name
    match = STATE.fullmatch(name)
    require(match and match[2] != "s00" and int(match[3]) in points(match[1])
            and (match[1] == "formal" or match[2] == "s01")
            and (int(match[3]) != 0 or match[2] == "s01"), "Invalid D02 state address")
    return data+"/"+name


def allowance(size):
    # U3 contains AdamW moments but only three rows of history. Reserve an additional 3 MiB per state.
    require(type(size) is int and 30*MiB <= size <= 48*MiB, "Unexpected D02 populated state")
    return ((size+MiB-1)//MiB+3)*MiB


def capacity(system, data, weight, remaining):
    require(33*MiB <= weight <= 51*MiB and weight % MiB == 0 and 0 <= remaining <= len(FORMAL),
            "Invalid D02 sizing")
    need = DATA_MIN+(remaining+1)*weight
    require(system >= SYSTEM_MIN and data >= need,
            f"D02 requires system={SYSTEM_MIN} data={need}, available {system} and {data}")
    return dict(system_free=system, data_free=data, system_min=SYSTEM_MIN, data_min=need,
                allowance=weight, remaining=remaining)


def devices(task):
    system, _ = roots(task)
    a, b = guarded(Path(system), True).st_dev, guarded(Path(MOUNT), True).st_dev
    require(a != b, "D02 requires different system and data devices")
    return dict(system_dev=a, data_dev=b)


def _owner(out):
    task = out.parent.name
    system, data = roots(task)
    require(out.parent == Path(system), "Unrecognized D02 owner")
    points(out.name)
    return task, Path(data)/out.name


def _space(weight, remaining):
    return capacity(shutil.disk_usage(SYSTEM).free, shutil.disk_usage(MOUNT).free, weight, remaining)


def preflight(out, weight, committed=0, *, resume=False):
    task, volume = _owner(out)
    dev = devices(task)
    require(0 <= committed <= len(points(out.name)) and (not committed or resume)
            and (not resume or out.name == "formal"), "D02 session boundary")
    for path in (volume.parent.parent, volume.parent, volume):
        if exists(path):
            require(guarded(path, True).st_dev == dev["data_dev"], "Changed data filesystem")
    require(exists(volume) == resume and exists(out) == resume, "D02 volume collision")
    return dict(**dev, **_space(weight, len(points(out.name))-committed))


def open_session(out, session, budget):
    task, volume = _owner(out)
    dev = devices(task)
    require(session.parent == out and re.fullmatch("s[0-9]{2}", session.name) and session.name != "s00"
            and guarded(session, True).st_dev == dev["system_dev"]
            and all(budget[k] == v for k, v in dev.items()), "D02 session mismatch")
    for path in (volume.parent.parent, volume.parent, volume, volume/session.name):
        if path in (volume.parent.parent, volume.parent):
            path.mkdir(exist_ok=True)
        elif path != volume or session.name == "s01":
            path.mkdir(exist_ok=False)
        require(guarded(path, True).st_dev == dev["data_dev"], "Unexpected mounted directory")
        fsync_directory(path.parent)
    return dict(**budget, physical=(volume/session.name).as_posix())


def bind_guard(guard, session):
    """The inherited TRAIN guard has a single output_roots tuple, shared by both audit callbacks."""
    task, volume = _owner(session.parent)
    physical_dir = volume/session.name
    require(re.fullmatch("s[0-9]{2}", session.name) and session.name != "s00"
            and guard.train is guard.cpu and guard.train.output_roots == (session.parent,)
            and guarded(physical_dir, True).st_dev == devices(task)["data_dev"], "D02 TRAIN scope")
    guard.train.output_roots += (physical_dir,)


def locate(out, logical, step, policy, *, writing=False):
    task, _ = _owner(out)
    name = out.name+"/"+logical
    path = Path(physical(task, name))
    match = STATE.fullmatch(name)
    require(match and int(match[3]) == step and not exists(out/logical), "Invalid or shadowed D02 state")
    start_file = out/match[2]/"START.json"
    start = json.loads(load_bytes(start_file))
    bounds = start["mounts"]
    dev = devices(task)
    require(start["policy"] == policy and bounds["physical"] == path.parent.as_posix()
            and all(bounds[k] == v for k, v in dev.items())
            and guarded(path.parent, True).st_dev == dev["data_dev"]
            and guarded(start_file).st_dev == dev["system_dev"], "D02 mount or policy drift")
    if writing:
        require(not exists(path), "D02 state already exists")
        _space(bounds["allowance"], len(points(out.name))-points(out.name).index(step))
    else:
        stamp = guarded(path)
        require(stamp.st_dev == dev["data_dev"] and 0 < stamp.st_size <= bounds["allowance"],
                "D02 state size or volume changed")
    return path, dict(**dev, start_sha256=sha256(start_file))
