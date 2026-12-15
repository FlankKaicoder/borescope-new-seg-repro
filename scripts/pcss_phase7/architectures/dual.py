"""Two physical roots for Small. Checkpoints and their sidecars never touch the system mount.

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
import tarfile
from unittest.mock import patch
import zipfile

from scripts.pcss_phase6b.p00.archive import (digest, exists, guarded, load_bytes, require, save_once)
from tools.exp18.common import write_json_exclusive

ROOT = "/root/p7_20261215/B04"
MOUNT = "/root/autodl-tmp"
DATA = MOUNT+"/p7_b04_20261215"
GiB, MiB = 2**30, 2**20
SYSTEM_MIN = 10*GiB+768*MiB
DATA_MIN = GiB
NAME = re.compile(r"checkpoints/E([0-9]{3})\.(pt|receipt\.json)")


def _stage(owned):
    path = Path(owned)
    if path.parent.parent == Path(ROOT) and path.name == "j0":
        stage = path.parent.name
        require(stage == "formal" or re.fullmatch("smoke[0-9]{2}", stage), "Invalid Small run")
        return stage
    return None


def _volume(owned):
    stage = _stage(owned)
    require(stage is not None, "Foreign Small owner")
    return Path(DATA)/stage/"j0"


def locate(owned, relative):
    """Resolve an exact logical arm member. No data-root guessing or discovery."""
    name = str(relative).replace(os.sep, "/")
    require(name and name == PurePosixPath(name).as_posix() and ".." not in name.split("/")
            and not name.startswith("/") and "\\" not in name and ":" not in name, "Noncanonical relative member")
    if _stage(owned) and (name == "checkpoints" or name.startswith("checkpoints/")):
        match = NAME.fullmatch(name)
        require(name == "checkpoints" or (match and int(match[1]) in range(0, 201, 5)), "Out-of-cadence member")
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
    require(base == ROOT+"/formal/j0", "Unexpected B04 arm")
    if relative.startswith("checkpoints/"):
        match = NAME.fullmatch(relative)
        require(match and int(match[1]) in range(0, 201, 5), "Checkpoint range")
        return DATA+"/formal/j0/"+relative
    return base+"/"+relative


def _normalize(plan):
    """Apply the historical single-base logical validation only after validating both physical roots."""
    require(plan["base"] == ROOT+"/formal/j0", "Unexpected B04 base")
    logical = []
    devices = {}
    for row in plan["members"]:
        rel = row["relative"]
        path = _physical(plan["base"], rel)
        require(row["server_path"] == "/"+row["member"] == path, "B04 physical inventory path changed")
        target = rel.startswith("checkpoints/")
        require(devices.setdefault(target, row["device"]) == row["device"], "Unplanned member device")
        name = plan["base"]+"/"+rel
        logical.append(dict(row, server_path=name, member=name[1:]))
    require(len(set(devices.values())) == len(devices), "Small archive did not use disjoint mounts")
    return dict(plan, members=logical)


def _capacity(root_free, data_free, predictions, size, count):
    require(type(predictions) is int and predictions >= 0 and 0 < size <= 256*MiB
            and 0 <= count <= 41, "B04 capacity calculation")
    weight = (math.ceil(size/MiB)+2)*MiB
    # 41 states plus an additional full checkpoint margin, separate from
    # the data-volume reserve. E000 is smaller than a fully populated state.
    system = SYSTEM_MIN + min(count, 40)*math.ceil(predictions*1.35/MiB)*MiB
    data = DATA_MIN + (count+1)*weight
    require(root_free >= system and data_free >= data,
            f"Small needs system={system} data={data}, available {root_free} and {data_free}")
    return dict(system_required=system, data_required=data, root_free=root_free, data_free=data_free,
                state_allowance=weight, checkpoint_count=count)


def _mounts():
    root, mount = Path(ROOT), Path(MOUNT)
    system, data = guarded(root, True), guarded(mount, True)
    require(os.name == "posix" and system.st_dev != data.st_dev and mount.resolve(strict=True) == mount,
            "B04 needs distinct system and data filesystems")
    return shutil.disk_usage(root).free, shutil.disk_usage(mount).free


def budget(done):
    """Probe both mounts before the P7 engine charges the formal slot."""
    require(done["stage"] == "smoke" and done["arm"] == "j0" and done["effective_updates"] == 105
            and done["TEST"] == 0 and done["status"] == "TRAIN_COMPLETE", "B04 Smoke identity")
    require(not exists(Path(DATA)/"formal"), "Do not reuse a previous B04 formal volume")
    report = _capacity(*_mounts(), done["prediction_bytes"], done["endpoint"]["checkpoint"]["bytes"], 41)
    print("B04_CAPACITY", report, flush=True)
    return report["system_required"]


def verify_file(owned, receipt):
    from tools.pcss_v04.pilot_run import verify_file as native
    stage = _stage(owned)
    epoch = receipt["epoch"]
    require(stage and epoch in range(0, 201 if stage == "formal" else 6, 5)
            and receipt["step"] == epoch*21 and receipt["file"] == f"checkpoints/E{epoch:03d}.pt",
            "Expected a committed B04 checkpoint")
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
            target.resolve(strict=True) == target, "Missing B04 checkpoint volume")
    if resuming:
        guarded(target/"checkpoints", True)
    return target


def wrap_execute(execute):
    def run(args, policy, owned, session, smoke_done, progress):
        from scripts.pcss_phase6b.engine import worker, evaluation
        from tools.pcss_phase5 import runtime as rt
        from tools.pcss_v04 import pilot_run as pilot
        require(args.task == policy["task"] == "B04" and args.arm == "j0", "Unexpected B04 task")
        smoke, resume = args.stage == "smoke", args.stage == "resume"
        stage = args.trial if smoke else "formal"
        limit = 5 if smoke else 200
        free = _mounts()
        if smoke:
            report = _capacity(*free, 32*MiB, 184316623, 2)
        else:
            count = 41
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
            require(Path(root) in (owned, actual) and bindings["execution_id"] == "B04"
                    and bindings["stage"] == ("smoke" if smoke else "formal")
                    and epoch in range(0, limit+1, 5), "Wrong Small checkpoint owner")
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
                require(self.arm_root == owned, "Unexpected B04 VAL root")
                self.arm_root = routed(owned)

        def sample(tag):
            values = original_sample(tag)
            threshold = DATA_MIN + (report["state_allowance"] if tag == "checkpoint" else 0)
            require(values["data_free"] > threshold and guarded(actual, True).st_dev == report["data_dev"],
                    "B04 data reserve or mount changed")
            return values

        def journal(stream, row):
            if "projected_remaining_bytes" in row:
                remaining = (limit-row["epoch"])//5
                row["projected_remaining_bytes"] = remaining*math.ceil(row["predictions"]["bytes"]*1.35)
                row["projected_checkpoint_bytes"] = remaining*(row["checkpoint"]["bytes"]+2*MiB)
                row["data_boundary_free"] = shutil.disk_usage(actual).free
                require(row["data_boundary_free"] > DATA_MIN+row["projected_checkpoint_bytes"]
                        and row["boundary_free"] > 8*GiB+row["projected_remaining_bytes"],
                        "Independent B04 volume forecast")
            append(stream, row)

        with (patch.object(rt, "_owned_checkpoint", target), patch.object(worker, "sample", sample),
              patch.multiple(pilot, PilotIO=Guard, verify_file=checked, append_row=journal),
              patch.object(evaluation, "Validation", Validator)):
            return execute(args, policy, routed(owned), session, smoke_done, progress)
    return run


@contextmanager
def storage(server=None):
    """Enable physical B04 archive addressing in a client or Linux server for this scope."""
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
            require(locate(owned, relative) == target/relative, "Unrouted B04 checkpoint")
            return original_entry(target, relative, target.as_posix(), need_bytes)
        return original_entry(owned, relative, base, need_bytes)

    def layout(owned, expected, removed=()):
        if _stage(owned):
            require(not exists(Path(owned)/"checkpoints"), "Shadow checkpoint directory")
            require(guarded(_volume(owned), True).st_dev != guarded(owned, True).st_dev, "B04 mount collision")
        return original_layout(routed(owned), expected, removed)

    def inventory(plan, task, arm):
        return original_inventory(_normalize(plan) if task == "B04" else plan, task, arm)

    def expected(plan, task, arm):
        if task != "B04":
            return original_expected(plan, task, arm)
        normalized = _normalize(plan)
        # member.expected calls scope.inventory_check. Avoid applying the physical
        # normalization twice when validating the ephemeral single-root view.
        with patch.object(scope, "inventory_check", original_inventory):
            return original_expected(normalized, task, arm)

    def probe(owned, binding, ref):
        if _stage(owned):
            require(_stage(owned) == "formal" and binding["execution_id"] == "B04"
                    and ref["file"] == scope.weight(ref["epoch"]), "B04 probe identity")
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
        if plan["base"] == ROOT+"/formal/j0":
            result[1][2][0]["original_roots"] = plan["base"]+"|"+DATA+"/formal/j0"
        return package, result

    def physical_stat(path, directory=False):
        if Path(path).parent == Path(ROOT)/"formal/j0/checkpoints":
            path = locate(Path(ROOT)/"formal/j0", "checkpoints/"+path.name)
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
    match = re.fullmatch(r"B04/(smoke[0-9]{2})/j0", folder)
    require(match and files == expected() and pin_name == "DONE.json" and re.fullmatch("[a-f0-9]{64}", pin)
            and out == Path(os.environ["P7_ARCH"])/folder and out.resolve() == out,
            "B04 Smoke source or destination binding")
    stage = match[1]
    files = sorted([*files, "run/s01/MOUNTS.json"])
    sources = {name: (DATA if name.startswith("checkpoints/") else ROOT)+f"/{stage}/j0" for name in files}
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
                    "B04 member inventory")
            refs[name] = line[:64]
        require(refs[pin_name] == pin, "B04 Smoke receipt changed")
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
                require(archive.getnames() == todo, "Unexpected B04 Smoke membership")
                for item in archive:
                    require(item.isfile() and item.size < 384*MiB, "Unexpected B04 Smoke payload")
                    raw = archive.extractfile(item).read()
                    require(len(raw) == item.size and digest(raw) == refs[item.name], "B04 transfer mismatch")
                    save_once(out/item.name, raw)
    for name in files:
        require(digest(load_bytes(out/name)) == refs[name], "B04 member readback")
        if name.endswith((".pt", ".npz")):
            with zipfile.ZipFile(out/name) as archive:
                require(archive.testzip() is None and len(archive.namelist()) == len(set(archive.namelist())),
                        "B04 invalid archive")
    require(refs == inventory(), "B04 changed during Smoke transfer")
    save_once(out/"SHA256SUMS", "".join(f"{refs[k]}  {k}\n" for k in files).encode())
    save_once(out/"PHYSICAL_SOURCES.json", (json.dumps({k: sources[k]+"/"+k for k in files},
              sort_keys=True, indent=2)+"\n").encode())
    return refs
