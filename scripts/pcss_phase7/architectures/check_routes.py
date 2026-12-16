"""Synthetic route, acceptance and restart checks. No SSH, training, models or datasets."""
import io
import json
import math
import os
from pathlib import Path
import shlex
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from scripts.pcss_phase6b.rotation import server as old
from scripts.pcss_phase7.storage import forecast
from . import dual
from .check_dual import (FAIL, GiB, MiB, data, expected, indexing, member, p00, remote, scope)

FREE = (14*GiB, 9*GiB)


def smoke(task, root):
    arm = dual.ARM
    folder = f"{task}/smoke02/{arm}"
    files = sorted(expected()+["run/s01/MOUNTS.json"])
    content = {name: data(name) for name in files}
    sources = {name: (dual.DATA if name.startswith("checkpoints/") else dual.ROOT)
               +f"/smoke02/{arm}/"+name for name in files}
    sums = {name: p00.digest(raw) for name, raw in content.items()}
    args = (folder, root/folder, expected(), "DONE.json", sums["DONE.json"])
    sent = []

    def fake(command):
        argv = shlex.split(command.rsplit("; ", 1)[-1])
        if argv[0] == "sha256sum":
            assert argv[1:] == list(sources.values())
            return "".join(sums[n]+"  "+sources[n]+"\n" for n in files).encode()
        src, names = argv[2], argv[5:]
        assert argv[:5] == ["tar", "-C", src, "-cf", "-"]
        assert names == [name for name in files if src+"/"+name == sources[name]]
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as archive:
            for name in names:
                t = tarfile.TarInfo(name)
                t.size = len(content[name])
                archive.addfile(t, io.BytesIO(content[name]))
                sent.append(name)
        return buf.getvalue()

    with patch.object(remote, "run", fake), patch.dict(os.environ, P7_ARCH=str(root)):
        assert dual.receive_smoke(*args) == sums
        assert dual.receive_smoke(*args) == sums and sorted(sent) == files
        assert json.loads((root/folder/"PHYSICAL_SOURCES.json").read_bytes()) == sources
        with FAIL(ValueError):
            dual.receive_smoke(folder+"/other", *args[1:])
    return len(files)


def publication(task, local):
    arm, stop = dual.ARM, dual.STOP
    base = scope.address(task, arm)
    other = dual.DATA+"/formal/"+arm
    names = scope.names(task)
    rows = []
    for i, name in enumerate(names, 1):
        ckpt = name.startswith("checkpoints/")
        path = (other if ckpt else base)+"/"+name
        assert dual._physical(base, name) == path
        rows.append(dict(relative=name, server_path=path, member=path[1:], bytes=1, mode="0o600",
                         sha256="a"*64, mtime_ns=0, inode=i, device=2 if ckpt else 1, uid=0, gid=0, nlink=1))
    p = dict(initial=0, best={"MASTER": stop-10, "EMA": stop-15},
             recovery=[stop-5, stop], last=dict.fromkeys(scope.ROLES, stop))
    raw = dict(schema=scope.SCHEMA, base=base, seed=dual.SEED, claim_sha256="b"*64,
               protection=p, e2e=False, torch_cpu_epochs=scope.samples(p), members=rows)
    plan = dict(raw, type="complete", task=task, arm=arm, budget=scope.PIN)
    receipt = dict(uncompressed_bytes=len(rows), archive_bytes=1, sha256="c"*64)
    server = SimpleNamespace(send=None, regular=None,
                             assert_frozen=lambda owned, *args: owned/scope.weight(stop))
    probe = lambda root, *args: root
    with patch.object(old, "probe", probe), dual.storage(server):
        scope.inventory_check(raw, task, arm)  # before server.main adds the release envelope
        assert member.expected(plan, task, arm) == names
        assert server.assert_frozen(Path(base), plan, ()) == Path(other)/scope.weight(stop)
        binding = dict(execution_id=task, arm_id=arm)
        ref = dict(epoch=stop, file=scope.weight(stop))
        assert old.probe(Path(base), binding, ref) == Path(other)
        with FAIL(ValueError):
            old.probe(Path(base), dict(binding, arm_id="other"), ref)
        i = next(i for i, r in enumerate(rows) if r["device"] == 2)
        row = rows[i]
        alias = base+"/"+row["relative"]
        for bad in (dict(row, server_path=alias, member=alias[1:]), dict(row, device=1),
                    dict(row, device=3), rows[i+1]):
            with FAIL(ValueError):
                member.expected(dict(plan, members=rows[:i]+[bad]+rows[i+1:]), task, arm)
        subset = member.segment_names(0, 50)
        sliced = dict(plan, type="segment", members=[m for m in rows if m["relative"] in subset],
                      lo=0, hi=50, authorization="d"*64)
        assert member.expected(sliced, task, arm) == subset
        extra = [5]
        permit = dict(schema=scope.SCHEMA, base=base, dependencies_closed=True,
                      plan_sha256=p00.digest(p00.encoded(plan)), receipt_sha256="b"*64, package_sha256="c"*64,
                      index_update_sha256="d"*64, keep=extra, candidates=scope.choices(plan, extra))
        scope.check_permit(permit, plan, task, arm)
        for epoch in scope.retained(p) | set(extra):
            assert scope.weight(epoch) not in permit["candidates"]
        with FAIL(ValueError):
            scope.check_permit(dict(permit, keep=[]), plan, task, arm)
        _, records = indexing.entries(local, local/"unused", plan, receipt)
        assert records[1][2][0]["original_roots"] == base+"|"+other
        assert [m["server_path"] for m in records[0][2]] == [r["server_path"] for r in rows]
    assert server.send is server.regular is None
    with FAIL(ValueError):
        member.expected(plan, task, arm)
    return len(rows)


def capacity(task):
    stop = dual.STOP
    size = {"B04": forecast.SMALL, "B05": forecast.P2, "D01": forecast.PCSS,
            "S02": forecast.J1, "S04": forecast.J1, "F02": forecast.J1, "F04": forecast.J1}.get(task, forecast.NANO)
    gate = dict(stage="smoke", status="TRAIN_COMPLETE", TEST=0, effective_updates=105,
                arm=dual.ARM, seed=dual.SEED, prediction_bytes=forecast.PRED[1],
                endpoint=dict(checkpoint=dict(bytes=size)))
    _, limits, _, _ = forecast.downstream(task, True, True)
    n = stop//5+1
    def check(free, count):
        return dual._capacity(*free, gate["prediction_bytes"], size, count)
    with FAIL(ValueError):
        check((limits[0]-1, limits[1]), n)
    with FAIL(ValueError):
        check((limits[0], limits[1]-1), n)
    assert check(limits, n)["system_required"] == limits[0]
    assert check(limits, n)["data_required"] == limits[1]
    w = (math.ceil(size/MiB)+2)*MiB
    pred = math.ceil(gate["prediction_bytes"]*1.35/MiB)*MiB
    for left in range(n):
        r = check(limits, left)
        assert r["system_required"] == limits[0]-(n-left-1)*pred >= dual.SYSTEM_MIN+left*pred
        assert r["data_required"] == limits[1]-(n-left)*w >= dual.DATA_MIN+(left+1)*w
    return gate


def lifecycle(task, temp, gate):
    from scripts.pcss_phase6b.engine import worker
    from scripts.pcss_phase7.engine import short
    from tools.pcss_phase5 import runtime as rt
    from tools.pcss_v04 import pilot_run as pilot

    arm, stop = dual.ARM, dual.STOP
    base = temp/"system"/task
    mount = temp/"mount"
    data_root = mount/task.lower()
    mount.mkdir(exist_ok=True)
    policy = dict(task=task, config=dict(seed=dual.SEED), arm=arm, schedule="F50" if stop == 50 else "H200")
    args = SimpleNamespace(task=task, stage="smoke", arm=arm, trial="smoke02")
    resources = dict(root_free=FREE[0], data_free=FREE[1])
    original = short.sample

    def execute(args, policy, routed, session, smoke_done, progress):
        actual = data_root/routed.parent.name/arm
        assert dual._volume(routed) == actual
        if stop == 50:
            assert short.sample is worker.sample
        assert worker.sample("checkpoint") is resources
        with patch.dict(resources, data_free=dual.DATA_MIN+MiB), FAIL(ValueError):
            worker.sample("checkpoint")
        with FAIL(ValueError):
            dual.locate(routed, scope.weight(10 if args.stage == "smoke" else stop+5))
        if args.stage != "resume":
            (routed/"checkpoints").mkdir()
        stage = "smoke" if args.stage == "smoke" else "formal"
        bind = dict(execution_id=task, arm_id=arm, stage=stage)
        holder, path = rt._owned_checkpoint(routed, bind, 5)
        assert holder == actual and path == routed/scope.weight(5) == actual/"checkpoints"/"E005.pt"
        raw = b"preview"
        ref = dict(file=scope.weight(5), bytes=len(raw), epoch=5, step=105, sha256=p00.digest(raw))
        if args.stage != "resume":
            with path.open("xb") as stream:
                stream.write(raw)
            with path.with_suffix(".receipt.json").open("xb") as stream:
                stream.write(p00.encoded(ref))
            row = dict(epoch=5, checkpoint=ref, predictions={"bytes": 1024}, boundary_free=FREE[0],
                       projected_remaining_bytes=1)
            with (routed/"epochs.jsonl").open("x", encoding="utf-8") as stream:
                for i in range(1, 5):
                    pilot.append_row(stream, dict(epoch=i))
                pilot.append_row(stream, row)
            remaining = 0 if args.stage == "smoke" else stop//5-1
            assert row["projected_checkpoint_bytes"] == remaining*(2*MiB+len(raw))
            assert row["projected_remaining_bytes"] == remaining*math.ceil(1024*1.35)
        assert pilot.verify_file(routed, ref) == dual.verify_file(routed, ref) == path
        with FAIL(ValueError):
            dual.verify_file(routed, dict(ref, sha256="0"*64))
        with FAIL(ValueError):
            rt._owned_checkpoint(routed, dict(bind, execution_id="B01"), 5)
        return path

    wrapped = dual.wrap_execute(execute)
    assert dual.wrap_execute(wrapped) is wrapped
    with (patch.multiple(dual, ROOT=base.as_posix(), DATA=data_root.as_posix(), MOUNT=str(mount)),
          patch.object(dual, "_mounts", return_value=FREE), patch.object(worker, "sample", lambda tag: resources)):
        trial = base/args.trial/arm
        formal = base/"formal"/arm
        trial.mkdir(parents=True)
        smoke_path = wrapped(args, policy, trial, trial/"s01", None, {})
        assert dual.budget(gate) == forecast.downstream(task, True, True)[1][0]
        with FAIL(ValueError):
            dual.budget(dict(gate, seed=24))
        args.stage = "formal"
        formal.mkdir(parents=True)
        saved = wrapped(args, policy, formal, formal/"s01", gate, {})
        assert saved != smoke_path and not (formal/"checkpoints").exists()
        with FAIL(ValueError):
            dual.budget(gate)
        args.stage = "resume"
        assert wrapped(args, policy, formal, formal/"s02", gate, {}) == saved
        assert json.loads((formal/"s02/MOUNTS.json").read_bytes())["checkpoint_count"] == stop//5-1
    assert short.sample is original


def main():
    assert __debug__ and "torch" not in sys.modules
    tasks = sorted(set(scope.TASKS)-{"B01", "B02"}-dual.SYSTEM_ONLY)
    assert tasks == sorted(dual._ROUTES)
    for key in ("B01", "B02", "B03P", "D02AP", "D02NP", "R1", "F1", "../S01", "s02", "S05", None, []):
        assert not dual.enabled(key)
        with FAIL(ValueError):
            with dual.for_task(key):
                raise AssertionError()
    initial = (dual.ROOT, dual.DATA, dual.ARM, dual.STOP, dual.SEED)
    counts = []
    modules = {"fcntl": ModuleType("fcntl")} if os.name == "nt" else {}
    with patch.dict(sys.modules, modules), TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
        root = Path(temp)
        for task in tasks:
            assert dual.enabled(task)
            with dual.for_task(task):
                assert dual.TASK == task and dual.ROOT == scope.ROOT+"/"+task
                assert dual.DATA == f"/root/autodl-tmp/p7_{task.lower()}_20261215"
                assert (dual.ARM, dual.STOP, dual.SEED) == (
                    scope.TASKS[task]["arm"], scope.horizon(task), scope.TASKS[task]["seed"])
                with dual.for_task(task), FAIL(ValueError), dual.for_task("B05" if task == "B04" else "B04"):
                    raise AssertionError()
                counts.append(publication(task, root))
                assert smoke(task, root/"smoke") == 27
                lifecycle(task, root, capacity(task))
            assert (dual.ROOT, dual.DATA, dual.ARM, dual.STOP, dual.SEED) == initial
        assert "torch" not in sys.modules
    from ..replication.slots import SLOTS
    assert len(tasks)==11+len(SLOTS)-len(dual.SYSTEM_ONLY) and counts==[157 if scope.horizon(t)==50 else 607 for t in tasks]
    assert counts.count(157)==4+sum(r["kind"]=="F50" for r in SLOTS.values())
    assert counts.count(607)==7+sum(r["kind"]=="H200" for r in SLOTS.values())-len(dual.SYSTEM_ONLY)
    print("PASS", dict(tasks=tasks, smoke=27*len(tasks), members=sum(counts), resume=len(tasks),
                       real_mounts=False, torch=False, network=False))


if __name__ == "__main__":
    main()
