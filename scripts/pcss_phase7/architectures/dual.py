"""Two physical roots for approved Phase 7 downstream tasks.

Windows reconstruction uses unchanged relative names. Every inventory row and
TAR member records its actual physical source. No symlinks or online rotation.
"""
from contextlib import contextmanager, ExitStack
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import sys
import tarfile
from threading import RLock
from unittest.mock import patch
import zipfile

from scripts.pcss_phase6b.p00.archive import (digest, exists, guarded, load_bytes, require, save_once)
from tools.exp18.common import write_json_exclusive

_ROUTES = {
    "B04": ("j0", 200, 42), "B05": ("j0", 200, 42), "B03": ("j0", 200, 42),
    "S01": ("j0", 50, 42), "S02": ("j1", 50, 42), "S03": ("j0", 50, 142), "S04": ("j1", 50, 142),
    "D01": ("pcss", 200, 42), "D02A": ("j0", 200, 42), "D02N": ("j0", 200, 42), "D03": ("j0", 200, 42),
}
from scripts.pcss_phase7.replication.slots import SLOTS as REPLICATIONS, SYSTEM_ONLY
_ROUTES.update({k:(v["arm"],50 if v["kind"]=="F50" else 200,v["seed"]) for k,v in REPLICATIONS.items() if k not in SYSTEM_ONLY})
_LOCK = RLock()
_ACTIVE = None
# B04 remains the default for the original B04-only caller and acceptance harness.
TASK = "B04"
ARM, STOP, SEED = _ROUTES[TASK]
ROOT = "/root/p7_20261215/B04"
MOUNT = "/root/autodl-tmp"
DATA = MOUNT+"/p7_b04_20261215"
GiB, MiB = 2**30, 2**20
SYSTEM_MIN = 10*GiB+768*MiB
DATA_MIN = GiB
NAME = re.compile(r"checkpoints/E([0-9]{3})\.(pt|receipt\.json)")


def enabled(task):
    return type(task) is str and task in _ROUTES


@contextmanager
def for_task(task):
    """Bind one authorized route for this worker, CLI or Windows verifier."""
    require(enabled(task), "No approved downstream dual route")
    with _LOCK:
        require(_ACTIVE is None or _ACTIVE == task, "Concurrent route switch")
        if _ACTIVE == task or task == TASK:
            with patch.object(sys.modules[__name__], "_ACTIVE", task):
                yield
            return
        arm, stop, seed = _ROUTES[task]
        with patch.multiple(sys.modules[__name__], _ACTIVE=task, TASK=task, ARM=arm, STOP=stop, SEED=seed,
                            ROOT=f"/root/p7_20261215/{task}", DATA=f"{MOUNT}/p7_{task.lower()}_20261215"):
            yield


def _stage(owned):
    path = Path(owned)
    if path.parent.parent == Path(ROOT) and path.name == ARM:
        stage = path.parent.name
        require(stage == "formal" or re.fullmatch("smoke[0-9]{2}", stage), "Invalid downstream run")
        return stage
    return None


def _volume(owned):
    stage = _stage(owned)
    require(stage is not None, "Foreign checkpoint owner")
    return Path(DATA)/stage/ARM


def locate(owned, relative):
    """Resolve an exact logical arm member. No data-root guessing or discovery."""
    name = str(relative).replace(os.sep, "/")
    require(name and name == PurePosixPath(name).as_posix() and ".." not in name.split("/")
            and not name.startswith("/") and "\\" not in name and ":" not in name, "Noncanonical relative member")
    stage = _stage(owned)
    if stage and (name == "checkpoints" or name.startswith("checkpoints/")):
        match = NAME.fullmatch(name)
        limit = STOP if stage == "formal" else 5
        require(name == "checkpoints" or (match and int(match[1]) in range(0, limit+1, 5)), "Out-of-cadence member")
        return _volume(owned)/name
    return Path(owned)/name


class _Arm(type(Path())):
    """Redirect only joins with the sealed arm, never Path globally."""
    def __truediv__(self, relative):
        if _stage(self):
            return locate(self, relative)
        return Path(self)/relative


def routed(owned):
    return _Arm(owned) if _stage(owned) else owned


def _physical(base, relative):
    """OS-independent POSIX identity for archive verification on Windows."""
    require(base == ROOT+"/formal/"+ARM, "Unexpected archive arm")
    if relative.startswith("checkpoints/"):
        match = NAME.fullmatch(relative)
        require(match and int(match[1]) in range(0, STOP+1, 5), "Checkpoint range")
        return DATA+"/formal/"+ARM+"/"+relative
    return base+"/"+relative


def _normalize(plan):
    """Apply the historical single-base logical validation only after validating both physical roots."""
    # scope.freeze validates before server.main adds task and arm to the plan.
    require((plan["base"], plan.get("task", TASK), plan.get("arm", ARM), plan["seed"]) ==
            (ROOT+"/formal/"+ARM, TASK, ARM, SEED), "Unexpected archive identity")
    logical = []
    devices = {}
    for row in plan["members"]:
        rel = row["relative"]
        path = _physical(plan["base"], rel)
        require(row["server_path"] == "/"+row["member"] == path, "Physical inventory path changed")
        target = rel.startswith("checkpoints/")
        require(devices.setdefault(target, row["device"]) == row["device"], "Unplanned member device")
        name = plan["base"]+"/"+rel
        logical.append(dict(row, server_path=name, member=name[1:]))
    require(len(set(devices.values())) == len(devices), "Archive did not use disjoint mounts")
    return dict(plan, members=logical)


def _capacity(root_free, data_free, predictions, size, count, *, smoke=False):
    total = STOP//5 + 1
    require(type(predictions) is int and predictions >= 0 and type(size) is int and 0 < size <= 256*MiB
            and type(count) is int and 0 <= count <= total and (not smoke or count == 2), "Capacity calculation")
    weight = (math.ceil(size/MiB)+2)*MiB
    pred = math.ceil(predictions*1.35/MiB)*MiB
    if TASK == "B04" or smoke:
        # Unchanged Small admission: 41 states plus one full spare. Smoke
        # uses two states plus a spare for both H200 and inherited F50.
        system = SYSTEM_MIN + min(count, 40)*pred
        data = DATA_MIN + (count+1)*weight
    else:
        # Split the original 40 prediction / 44 checkpoint allowance, keep
        # each floor and round up on F50. Only debit closed points on resume.
        divisor = 3 if STOP == 50 else 1
        closed = total-count
        system = SYSTEM_MIN + math.ceil(40*pred/divisor) - max(0, closed-1)*pred
        data = DATA_MIN + math.ceil(44*weight/divisor) - closed*weight
    require(root_free >= system and data_free >= data,
            f"{TASK} needs system={system} data={data}, available {root_free} and {data_free}")
    return dict(system_required=system, data_required=data, root_free=root_free, data_free=data_free,
                state_allowance=weight, checkpoint_count=count)


def _mounts():
    root, mount = Path(ROOT), Path(MOUNT)
    system, data = guarded(root, True), guarded(mount, True)
    require(os.name == "posix" and system.st_dev != data.st_dev and mount.resolve(strict=True) == mount,
            "Downstream checkpoints need distinct system and data filesystems")
    return shutil.disk_usage(root).free, shutil.disk_usage(mount).free


def budget(done):
    """Probe both mounts before the P7 engine charges the formal slot."""
    require(done["stage"] == "smoke" and done["arm"] == ARM and done["effective_updates"] == 105
            and done.get("seed", 42 if TASK == "B04" else None) == SEED
            and done["TEST"] == 0 and done["status"] == "TRAIN_COMPLETE", "Downstream Smoke identity")
    require(not exists(Path(DATA)/"formal"), "Do not reuse a previous formal volume")
    report = _capacity(*_mounts(), done["prediction_bytes"], done["endpoint"]["checkpoint"]["bytes"], STOP//5+1)
    print(TASK+"_CAPACITY", report, flush=True)
    return report["system_required"]


def verify_file(owned, receipt):
    from tools.pcss_v04.pilot_run import verify_file as native
    stage = _stage(owned)
    epoch = receipt["epoch"]
    require(stage and epoch in range(0, STOP+1 if stage == "formal" else 6, 5)
            and receipt["step"] == epoch*21 and receipt["file"] == f"checkpoints/E{epoch:03d}.pt",
            "Expected a committed downstream checkpoint")
    path = locate(owned, receipt["file"])
    guarded(path)
    require(json.loads(load_bytes(path.with_suffix(".receipt.json"))) == receipt,
            "Sidecar does not bind the gate checkpoint")
    return native(_volume(owned), receipt)


def _init_volume(owned, stage, resuming):
    guarded(Path(owned), True)
    require(_stage(owned) == stage and not exists(Path(owned)/"checkpoints"), "Overlapping checkpoint stores")
    target = _volume(owned)
    if not resuming:
        Path(DATA).mkdir(mode=0o700, exist_ok=True)
        guarded(Path(DATA), True)
        target.parent.mkdir(mode=0o700)
        target.mkdir(mode=0o700)
    require(guarded(target, True).st_dev == guarded(Path(MOUNT), True).st_dev and
            target.resolve(strict=True) == target, "Missing checkpoint volume")
    if resuming:
        guarded(target/"checkpoints", True)
    return target


def wrap_execute(execute):
    if getattr(execute, "_p7_dual", False):
        return execute

    def run(args, policy, owned, session, smoke_done, progress):
        with for_task(args.task):
            return bound(args, policy, owned, session, smoke_done, progress)

    def bound(args, policy, owned, session, smoke_done, progress):
        from scripts.pcss_phase6b.engine import worker, evaluation
        from tools.pcss_phase5 import runtime as rt
        from tools.pcss_v04 import pilot_run as pilot
        require(args.task == policy["task"] == TASK and args.arm == ARM
                and args.stage in ("smoke", "formal", "resume"), "Unexpected downstream task")
        if TASK != "B04":
            require(policy["config"]["seed"] == SEED and policy["arm"] == ARM and
                    policy["schedule"] == ("F50" if STOP == 50 else "H200"), "Policy route mismatch")
        smoke, resume = args.stage == "smoke", args.stage == "resume"
        stage = args.trial if smoke else "formal"
        limit = 5 if smoke else STOP
        free = _mounts()
        if smoke:
            report = _capacity(*free, 32*MiB, 184316623 if TASK == "B04" else 64*MiB, 2, smoke=True)
        else:
            count = STOP//5+1
            if resume:
                closed = len(worker.lines(owned/"epochs.jsonl"))//5
                count -= 1+closed
            report = _capacity(*free, smoke_done["prediction_bytes"],
                               smoke_done["endpoint"]["checkpoint"]["bytes"], count)
        actual = _init_volume(owned, stage, resume)
        report.update(system=str(owned), checkpoints=str(actual/"checkpoints"), system_dev=owned.stat().st_dev,
                      data_dev=actual.stat().st_dev, stage=args.stage)
        write_json_exclusive(session/"MOUNTS.json", report)

        owned_checkpoint, verify, append = rt._owned_checkpoint, pilot.verify_file, pilot.append_row
        original_sample = worker.sample

        def target(root, bindings, epoch):
            require(Path(root) in (owned, actual) and bindings["execution_id"] == TASK
                    and bindings["stage"] == ("smoke" if smoke else "formal")
                    and epoch in range(0, limit+1, 5), "Wrong checkpoint owner")
            return owned_checkpoint(actual, bindings, epoch)

        def checked(root, receipt):
            if Path(root) == owned and NAME.fullmatch(receipt["file"]):
                return verify(actual, receipt)
            return verify(Path(root), receipt)

        class Guard(pilot.PilotIO):
            def __init__(self, root, frozen):
                super().__init__(root, frozen)
                require(Path(root) == owned, "Unbound I/O root")
                for guard in (self.cpu, self.train):
                    guard.output_roots += (actual/"checkpoints",)

        class Validator(evaluation.Validation):
            def __init__(self, **kw):
                super().__init__(**kw)
                require(self.arm_root == owned, "Unexpected VAL root")
                self.arm_root = routed(owned)

            def run_epoch(self, adapter, *, epoch, checkpoint_path, role_state_sha256):
                run = super().run_epoch
                if TASK == "B05":
                    from .boundary import evaluate
                    return evaluate(run, adapter, epoch=epoch, checkpoint_path=checkpoint_path,
                                    role_state_sha256=role_state_sha256)
                return run(adapter, epoch=epoch, checkpoint_path=checkpoint_path,
                           role_state_sha256=role_state_sha256)

        def sample(tag):
            values = original_sample(tag)
            threshold = DATA_MIN + (report["state_allowance"] if tag == "checkpoint" else 0)
            require(values["data_free"] > threshold and guarded(actual, True).st_dev == report["data_dev"],
                    "Data reserve or mount changed")
            return values

        def journal(stream, row):
            if "projected_remaining_bytes" in row:
                remaining = (limit-row["epoch"])//5
                row["projected_remaining_bytes"] = remaining*math.ceil(row["predictions"]["bytes"]*1.35)
                row["projected_checkpoint_bytes"] = remaining*(row["checkpoint"]["bytes"]+2*MiB)
                row["data_boundary_free"] = shutil.disk_usage(actual).free
                require(row["data_boundary_free"] > DATA_MIN+row["projected_checkpoint_bytes"]
                        and row["boundary_free"] > 8*GiB+row["projected_remaining_bytes"],
                        "Independent volume forecast")
            append(stream, row)

        with (ExitStack() as stack, patch.object(rt, "_owned_checkpoint", target),
              patch.multiple(pilot, PilotIO=Guard, verify_file=checked, append_row=journal),
              patch.object(evaluation, "Validation", Validator)):
            if STOP == 50:
                from scripts.pcss_phase7.engine import short
                stack.enter_context(patch.object(short, "sample", sample))
            stack.enter_context(patch.object(worker, "sample", sample))
            return execute(args, policy, routed(owned), session, smoke_done, progress)
    run._p7_dual = True
    return run


@contextmanager
def storage(server=None):
    """Enable physical archive addressing in a client or Linux server for this scope."""
    from scripts.pcss_phase6b.rotation import indexing, server as old, transfer
    from scripts.pcss_phase7.storage import scope, member
    from scripts.pcss_phase6b.p00.archive import regular

    original_entry, original_layout = scope.entry, scope.layout
    original_inventory, original_expected = scope.inventory_check, member.expected
    original_probe, original_send, original_entries = old.probe, transfer.send, indexing.entries

    def entry(owned, relative, base, need_bytes=False):
        if _stage(owned) and relative.startswith("checkpoints/"):
            require(owned.as_posix() == base and _stage(owned) == "formal", "Archive scope")
            target = _volume(owned)
            require(locate(owned, relative) == target/relative, "Unrouted checkpoint")
            return original_entry(target, relative, target.as_posix(), need_bytes)
        return original_entry(owned, relative, base, need_bytes)

    def layout(owned, expected, removed=()):
        if _stage(owned):
            require(not exists(Path(owned)/"checkpoints"), "Shadow checkpoint directory")
            require(guarded(_volume(owned), True).st_dev != guarded(owned, True).st_dev, "Mount collision")
        return original_layout(routed(owned), expected, removed)

    def inventory(plan, task, arm):
        require(not enabled(task) or task == TASK, "Wrong inventory context")
        return original_inventory(_normalize(plan) if task == TASK else plan, task, arm)

    def expected(plan, task, arm):
        require(not enabled(task) or task == TASK, "Wrong publication context")
        if task != TASK:
            return original_expected(plan, task, arm)
        normalized = _normalize(plan)
        # member.expected calls scope.inventory_check. Avoid applying the physical
        # normalization twice when validating the ephemeral single-root view.
        with patch.object(scope, "inventory_check", original_inventory):
            return original_expected(normalized, task, arm)

    def probe(owned, binding, ref):
        if _stage(owned):
            require(_stage(owned) == "formal" and binding["execution_id"] == TASK and binding["arm_id"] == ARM
                    and ref["epoch"] in range(0, STOP+1, 5)
                    and ref["file"] == scope.weight(ref["epoch"]), "Downstream probe identity")
            return original_probe(_volume(owned), binding, ref)
        return original_probe(owned, binding, ref)

    def send(raw, owned, rows, start):
        if _stage(owned):
            for row in rows:
                require(row["server_path"] == locate(owned, row["relative"]).as_posix() == "/"+row["member"],
                        "Frame or member identity differs from storage layout")
        return original_send(raw, routed(owned), rows, start)

    def entries(root, dest, plan, receipt, absent=()):
        package, result = original_entries(root, dest, plan, receipt, absent)
        if plan["base"] == ROOT+"/formal/"+ARM:
            result[1][2][0]["original_roots"] = plan["base"]+"|"+DATA+"/formal/"+ARM
        return package, result

    def physical_stat(path, directory=False):
        if Path(path).parent == Path(ROOT)/"formal"/ARM/"checkpoints":
            path = locate(Path(ROOT)/"formal"/ARM, "checkpoints/"+path.name)
        return regular(path, directory)

    with ExitStack() as stack:
        stack.enter_context(patch.multiple(scope, entry=entry, layout=layout, inventory_check=inventory))
        stack.enter_context(patch.object(member, "expected", expected))
        stack.enter_context(patch.object(old, "probe", probe))
        stack.enter_context(patch.object(transfer, "send", send))
        stack.enter_context(patch.object(indexing, "entries", entries))
        if server is not None:
            original_assert = server.assert_frozen

            def assert_frozen(owned, plan, absent, deep=True):
                if _stage(owned):
                    expected(plan, plan["task"], plan["arm"])
                return original_assert(routed(owned), plan, absent, deep)

            stack.enter_context(patch.multiple(server, send=send, regular=physical_stat,
                                               assert_frozen=assert_frozen))
        yield


def receive_smoke(folder, out, files, pin_name, pin):
    """Fetch exact members in two independent physical directories, restore the standard local layout."""
    from scripts.pcss_phase6b.engine.receive import expected
    from scripts.pcss_phase6b import remote
    match = re.fullmatch(TASK+r"/(smoke[0-9]{2})/"+ARM, folder)
    require(match and files == expected() and pin_name == "DONE.json" and re.fullmatch("[a-f0-9]{64}", pin)
            and out == Path(os.environ["P7_ARCH"])/folder and out.resolve() == out,
            "Smoke source or destination binding")
    stage = match[1]
    files = sorted([*files, "run/s01/MOUNTS.json"])
    sources = {name: (DATA if name.startswith("checkpoints/") else ROOT)+f"/{stage}/{ARM}" for name in files}
    out.mkdir(parents=True, exist_ok=True)
    guarded(out, True)

    def check(names):
        commands = ["set -eu", "umask 077"]
        for name in names:
            src = shlex.quote(sources[name]+"/"+name)
            commands.append(f'test -f {src} && test ! -L {src} && test "$(readlink -f {src})" = {src} || exit 1')
        return "; ".join(commands)+"; "

    def inventory():
        raw = remote.run(check(files)+"sha256sum "+shlex.join([sources[n]+"/"+n for n in files]))
        lines = raw.decode().splitlines()
        refs = {}
        for name, line in zip(files, lines, strict=True):
            require(line[64:] == "  "+sources[name]+"/"+name and re.fullmatch("[a-f0-9]{64}", line[:64]),
                    "Smoke member inventory")
            refs[name] = line[:64]
        require(refs[pin_name] == pin, "Smoke receipt changed")
        return refs

    refs = inventory()
    for root in sorted(set(sources.values())):
        todo = []
        for name in files:
            if sources[name] != root:
                continue
            path = out/name
            path.parent.mkdir(parents=True, exist_ok=True)
            guarded(path.parent, True)
            if not exists(path):
                todo.append(name)
        if todo:
            payload = remote.run(check(todo)+"tar -C "+shlex.quote(root)+" -cf - "+shlex.join(todo))
            with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
                require(archive.getnames() == todo, "Unexpected Smoke membership")
                for item in archive:
                    require(item.isfile() and item.size < 384*MiB, "Unexpected Smoke payload")
                    raw = archive.extractfile(item).read()
                    require(len(raw) == item.size and digest(raw) == refs[item.name], "Smoke transfer mismatch")
                    save_once(out/item.name, raw)
    for name in files:
        require(digest(load_bytes(out/name)) == refs[name], "Smoke member readback")
        if name.endswith((".pt", ".npz")):
            with zipfile.ZipFile(out/name) as archive:
                require(archive.testzip() is None and len(archive.namelist()) == len(set(archive.namelist())),
                        "Invalid Smoke archive")
    require(refs == inventory(), "Changed during Smoke transfer")
    save_once(out/"SHA256SUMS", "".join(f"{refs[k]}  {k}\n" for k in files).encode())
    save_once(out/"PHYSICAL_SOURCES.json", (json.dumps({k: sources[k]+"/"+k for k in files},
              sort_keys=True, indent=2)+"\n").encode())
    return refs
