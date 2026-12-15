"""Local, synthetic D02 storage checks. No GPU, external files, remote connection or training."""

from contextlib import contextmanager, ExitStack
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import gzip
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.pcss_phase6b import distill
from scripts.pcss_phase6b.p00 import archive
from scripts.pcss_phase6b.rotation import transfer as wire
from scripts.pcss_phase7 import d02, engine
from scripts.pcss_phase7.storage import pre
from tools.exp18.common import digest, write_json_exclusive
from tools.exp18.guards import TrainOnlyGuard
from . import plan, recovery, run, volume


class Route(unittest.TestCase):
    def test_paths(self):
        for task in volume.TASKS:
            sysroot, data = volume.roots(task)
            for folder, slots in (("smoke01", volume.SMOKE), ("formal", volume.FORMAL)):
                for step in slots:
                    key = f"{folder}/s01/U{step:04d}.pt"
                    self.assertEqual(volume.physical(task, key), data+"/"+key)
                name = f"{folder}/checkpoints/U0000.json"
                self.assertEqual(volume.physical(task, name), sysroot+"/"+name)
            for key in ("smoke01/smoke_prefix_only.pt", "formal/prefix_final.pt", "l1_01/L1.json"):
                self.assertEqual(volume.physical(task, key), sysroot+"/"+key)
            for key in ("../U0000.pt", "formal/s00/U0000.pt", "formal/s02/U0000.pt", "formal/s01/U0002.pt",
                        "formal/s01/U2100.pt", "smoke01/s01/U0100.pt", "smoke01/s02/U0003.pt",
                        "smoke00/s01/U0000.pt", "formal//s01/U0100.pt", "/formal/s01/U0100.pt",
                        "formal/prefix.pt", "formal/s01/../U0100.pt"):
                with self.assertRaises(ValueError):
                    volume.physical(task, key)
        with self.assertRaises(ValueError):
            volume.physical("B03P", "formal/s01/U0000.pt")

    def test_admission(self):
        weight = volume.allowance(32_300_000)
        self.assertEqual(weight, 34*volume.MiB)
        boundary = volume.GiB + 22*weight
        system = volume.SYSTEM_MIN
        volume.capacity(system, boundary, weight, 21)
        for args in ((system-1, boundary, weight, 21), (system, boundary-1, weight, 21),
                     (system, boundary, weight, 22), (system, boundary, weight, -1)):
            with self.assertRaises(ValueError):
                volume.capacity(*args)
        with self.assertRaises(ValueError):
            volume.allowance(1)


@contextmanager
def scratch():
    """Exercise actual file identity/link operations with only device numbers and space mocked."""
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory, ExitStack() as stack:
        sysdir, mount = [Path(directory)/n for n in ("sys", "disk")]
        sysdir.mkdir()
        mount.mkdir()
        anchor = stack.enter_context
        def device(path, directory=False):
            info = archive.guarded(path, directory)
            return NS(st_dev=2 if path.is_relative_to(mount) else 1, st_size=info.st_size)
        anchor(patch.multiple(volume, SYSTEM=sysdir.as_posix(), MOUNT=mount.as_posix(),
                              DATA=(mount/"states").as_posix(), guarded=device))
        anchor(patch.object(run, "BASE", sysdir))
        anchor(patch.object(volume.shutil, "disk_usage", return_value=NS(free=20*volume.GiB)))
        anchor(patch.dict(os.environ, {"P7_TOKEN": "7"*64}))
        yield sysdir, mount


def synthetic_rows(n):
    return [dict(update=i, source=i+3, labels=[1, 0, 0, 0, 0, 0], native=digest(i), trace=digest(i),
                 receipt=digest(i), valid=2, foreground=1, empty_foreground=0, normal_slots=1, lr=pre._lr(i),
                 rois=1, loss=1., grad=1., p3_grad=1., proto_grad=1., first_grad=1., decoder_grad=1., adamw_calls=1)
            for i in range(1, n+1)]


@contextmanager
def fake_state():
    """Call the production checkpoint/restore chain with in-memory states and a JSON codec."""
    def save(path, obj):
        return write_json_exclusive(path, obj)["sha256"]

    def load(path, **kw):
        assert kw == {"map_location": "cpu", "weights_only": True}
        return json.loads(path.read_bytes())

    def bundle(model, opt, pin, step, schedule):
        return dict(update=step, protocol=pin, sample_order=schedule, student={}, optimizer={}, rng=42)

    kd = NS(save=save, tree_hash=digest, bundle=bundle, restore_rng=lambda x: None)
    train = (NS(load_state_dict=lambda *args, **kw: None), NS(load_state_dict=lambda state: None), None, "initial")
    with (patch.object(distill, "run", kd, create=True), patch.dict(sys.modules, {"torch": NS(load=load)}),
          patch.object(d02, "objective", NS(check_state=lambda *args: None), create=True)):
        yield train


class Continuation(unittest.TestCase):
    def test_charge_and_resume(self):
        task = "D02AP"
        with scratch() as (system, _):
            home = system/task
            home.mkdir()
            protocol = dict(task=task, storage=volume.route(task))
            args = NS(task=task, trial="smoke01", stage="formal", arm="pre", l1="1"*64, gate="2"*64,
                      resume_pin=None)
            initial = dict(status="PASS_L1", task=task, policy=digest(protocol), identity=digest("initial"),
                           population={}, guard={}, VAL=0, TEST=0, updates=0, document="3"*64,
                           rows=[dict(source=u, adamw_calls=0) for u in plan.L1])
            policy = dict(**protocol, l1=args.l1, identity=initial["identity"], stream={})
            smoke = dict(stage="smoke", status="PASS_D02", task=task, policy=digest(policy),
                         effective_updates=3, population=plan.PIN, VAL=0, TEST=0, guard={}, formal_updates=0,
                         document="4"*64, steps="5"*64, prefix="5"*64, transfer=dict(stage="smoke"),
                         smoke_rejected=True, first3_state="6"*64, recovery="7"*64, latest="8"*64)
            artifacts = {args.l1: initial, "3"*64: protocol, args.gate: smoke, "4"*64: policy,
                         "7"*64: dict(status="PASS", direct="6"*64, restored="6"*64)}
            charges = []
            def charge(obj, params, amount):
                self.assertEqual(amount, volume.SYSTEM_MIN)
                charges.append(amount)
                write_json_exclusive(home/"CLAIM.json", dict(budget=pre.scope.PIN, gate=obj.gate, arm="pre",
                                     policy_sha256=digest(params), task=task, trial=args.trial,
                                     assignment=pre.TASKS[task]))
            def latest(path, pin, h, *, smoke=False):
                self.assertEqual(h, digest(policy))
                self.assertEqual(pin, "8"*64 if smoke else "9"*64)
                return dict(step=3 if smoke else 1000, state="6"*64, bytes=32_300_000), None
            stub = NS(PIN=pre.scope.PIN, SLOTS=pre.TASKS, charge=charge)
            with (patch.object(engine, "downstream", stub, create=True),
                  patch.object(recovery, "pinned", side_effect=lambda p, pin: artifacts[pin]),
                  patch.object(recovery, "latest", side_effect=latest), patch.object(run, "sha256", return_value="5"*64)):
                with patch.object(volume.shutil, "disk_usage", return_value=NS(free=1)), self.assertRaises(ValueError):
                    run.gate(args, home, protocol)
                self.assertFalse(charges)
                out, cfg, _ = run.gate(args, home, protocol)
                self.assertEqual(args.mounts["remaining"], 21)
                run.session_folder(args, out, cfg)
                with self.assertRaises(ValueError):
                    run.gate(args, home, protocol)
                args.stage, args.resume_pin = "resume", "9"*64
                self.assertEqual(run.gate(args, home, protocol)[:2], (out, policy))
                self.assertEqual(args.mounts["remaining"], 10)
                self.assertEqual(charges, [volume.SYSTEM_MIN])

    def test_sessions(self):
        with scratch() as (sysdir, mount), fake_state() as train:
            task = "D02NP"
            home = sysdir/task
            home.mkdir()
            root, smoke = home/"formal", home/"smoke01"
            policy = dict(task=task, storage=volume.route(task))
            pin = digest(policy)
            rows = synthetic_rows(200)
            schedule = [dict(step=r["source"], keys=["sample"]) for r in rows]
            with patch.object(volume, "guarded", archive.guarded), self.assertRaises(ValueError):
                volume.devices(task)
            for root_here, stage, seq in ((smoke, "smoke", [0, 2, 3]), (root, "formal", [0, 100])):
                budget = volume.preflight(root_here, 34*volume.MiB)
                args = NS(task=task, stage=stage, mounts=budget, resume_pin=None)
                session = run.session_folder(args, root_here, policy)
                guard = NS(train=TrainOnlyGuard((root_here,)))
                guard.cpu = guard.train
                volume.bind_guard(guard, session)
                with self.assertRaises(PermissionError):
                    guard.train.check_write(mount/"states"/"D02AP"/stage/"s01/U0000.pt")
                with self.assertRaises(ValueError):
                    volume.preflight(root_here, 34*volume.MiB)
                previous = None
                for step in seq:
                    previous, _ = recovery.checkpoint(root_here, session, pin, train, rows[:step], schedule, previous)
                    entry, path = recovery.latest(root_here, previous, pin, smoke=stage == "smoke")
                    guard.train.check_write(path)
                    self.assertEqual(entry["step"], step)
                    self.assertFalse((root_here/entry["file"]).exists())
                    self.assertTrue(path.is_relative_to(mount))
                    self.assertEqual(rows[:step], recovery.restore(root_here, previous, pin, train, schedule,
                                                                  smoke=stage == "smoke"))
                    with self.assertRaises(ValueError):
                        volume.locate(root_here, entry["file"], step, pin, writing=True)
            # Simulate interruption before publishing U200. Resume cannot use this uncommitted payload.
            orphan = path.with_name("U0200.pt")
            orphan.write_bytes(b"incomplete")
            self.assertEqual(recovery.latest(root, previous, pin)[0]["step"], 100)
            budget = volume.preflight(root, 34*volume.MiB, 2, resume=True)
            self.assertEqual(budget["remaining"], 19)
            session = run.session_folder(NS(task=task, stage="resume", mounts=budget, resume_pin=previous), root, policy)
            current, _ = recovery.checkpoint(root, session, pin, train, rows, schedule, previous)
            self.assertEqual(orphan.read_bytes(), b"incomplete")
            self.assertEqual(recovery.restore(root, current, pin, train, schedule), rows)
            entry, data = recovery.latest(root, current, pin)
            self.assertEqual(entry["file"], "s02/U0200.pt")
            for bad_pin, bad_policy in ((previous, pin), (current, "f"*64)):
                with self.assertRaises(ValueError):
                    recovery.latest(root, bad_pin, bad_policy)
            with patch.object(volume, "devices", return_value=dict(system_dev=1, data_dev=3)), self.assertRaises(ValueError):
                recovery.latest(root, current, pin)
            shadow = root/entry["file"]
            shadow.write_bytes(b"shadow")
            with self.assertRaises(ValueError):
                recovery.latest(root, current, pin)
            shadow.unlink()
            alias = data.parent/"alias"
            os.link(data, alias)
            with self.assertRaises(ValueError):
                recovery.latest(root, current, pin)
            alias.unlink()
            data.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                recovery.latest(root, current, pin)

def inventory(task, resumed):
    """Build a stand-alone shadow ledger with synthetic blobs, never usable as a model."""
    files = {}

    def put(name, obj):
        if isinstance(obj, list):
            obj = b"".join((json.dumps(x)+"\n").encode() for x in obj)
        if not isinstance(obj, bytes):
            obj = archive.encoded(obj)
        assert name not in files
        files[name] = obj
        return sha256(obj).hexdigest()

    split = dict(native=digest("a"), overlay=digest("b"), schedule=plan.PIN)
    strategy = "A_only" if task == "D02AP" else "A_minus_stopgrad_N"
    base = dict(task=task, seed=42, assignment=pre.TASKS[task], initial=plan.INITIAL, population=plan.PIN,
                strategy=strategy, updates=2000, split="TRAIN", storage=volume.route(task))
    common = dict(task=task, identity=digest("m"), seed=42, TEST=0, VAL=0, guard={})

    def io(name):
        spec = put(name+"/SPEC.json", dict(manifest=split["native"], plan_sha=split["overlay"], seed=42,
                                         recipe="A0", arm="pcss", mode="strict"))
        worker = put(name+"/WORKER.json", dict(spec_sha256=spec, guard={}, history=[]))
        return put(name+"/STREAM.json", dict(spec_sha256=spec, worker_sha256=worker, history=[]))

    def header(folder, session, stage, cfg, resume=None):
        prefix = f"{folder}/{session}/"
        mounts = None if stage == "l1" else dict(physical=volume.roots(task)[1]+"/"+prefix.rstrip("/"),
                                              system_dev=1, data_dev=2, allowance=34*volume.MiB)
        begin = put(prefix+"START.json", dict(stage=stage, policy=digest(cfg), resume=resume, mounts=mounts))
        put(prefix+"INITIAL.json", dict(policy=digest(cfg), identity=digest("m"), model="m", population=split))
        return dict(start_sha256=begin, system_dev=1, data_dev=2)

    doc = put("l1_01/POLICY.json", base)
    header("l1_01", "s01", "l1", base)
    io("l1_01/s01/in")
    sample = [dict(source=n, adamw_calls=0) for n in (4, 21, 355, 2129)]
    l1 = put("l1_01/L1.json", dict(common, status="PASS_L1", policy=digest(base), document=doc,
                                   updates=0, rows=sample, population=split))
    policy = dict(base, l1=l1, identity=digest("m"), stream=split)
    h = digest(policy)
    rows = synthetic_rows(2000)
    for i, row in enumerate(rows):
        labels = [x//2000+int(i < x % 2000) for x in pre.HISTOGRAM]
        slots = 4+int(i < 1844)
        row.update(labels=labels, rois=sum(labels), valid=200, foreground=100, normal_slots=slots,
                   normal_used=slots if task == "D02NP" else 0)
    rows[-1]["source"] = 2174
    for n, folder in [(3, "smoke01"), (2000, "formal")]:
        f = folder+"/"
        smoke = n == 3
        phase = "smoke" if smoke else "formal"
        doc = put(f+"POLICY.json", policy)
        trace = put(f+"steps.jsonl", rows[:n])
        session = "s01"
        origin = header(folder, session, phase, policy)
        pin, boundaries = None, {}
        for i in volume.points(folder):
            if resumed and i == 1100:
                put(f+"s01/progress.jsonl", rows[:1030])
                session = "s02"
                origin = header(folder, session, "resume", policy, pin)
            name = f"{session}/U{i:04d}.pt"
            raw = f"synthetic{i}".encode()
            checksum = put(f+name, raw)
            pin = put(f+f"checkpoints/U{i:04d}.json", dict(file=name, step=i, policy=h, previous=pin, origin=origin,
                      history=digest(rows[:i]), population=pre._cohort(rows[:i]), state=digest(i),
                      sha256=checksum, bytes=len(raw)))
            boundaries[i] = pin
        if smoke:
            io(f+"s01/in")
            io(f+"s01/restart")
            proof = put(f+"RESUME.json", dict(status="PASS", checkpoint=boundaries[2], perturbed_rng=True,
                        replay_calls=1, independently_loaded_source=6, direct=digest(3), restored=digest(3)))
        else:
            proof = put(f+"FIRST3.json", dict(state=digest(3), rows=digest(rows[:3]), gate=gate))
            put(f+session+"/progress.jsonl", rows[1000:] if resumed else rows)
            workers = [io(f+session+f"/in/p{i}") for i in range(5)]
            put(f+session+"/in/POOL.json", dict(workers=5, receipts=workers, manifest=split["native"],
                                             plan_sha=split["overlay"], last_epoch=104, cancelled=False))
        prefix = put(f+("smoke_prefix_only.pt" if smoke else "prefix_final.pt"), b"synthetic")
        tr = dict(sha256=prefix, stage=phase, task=task, updates=n, source=digest(0),
                  result=digest(n), policy=h, tensors=500)
        done = put(f+"DONE.json", dict(common, status="PASS_D02", stage=phase, effective_updates=n,
                   formal_updates=0 if smoke else n, steps=trace, population=plan.PIN,
                   population_actual=pre._cohort(rows[:n]), policy=h, document=doc, smoke_rejected=smoke,
                   first3_rows=digest(rows[:3]), first3_state=digest(3), prefix=prefix, latest=pin,
                   classes=[sum(r["labels"][j] for r in rows[:n]) for j in range(6)], transfer=tr,
                   rois=sum(r["rois"] for r in rows[:n]), normal_used=sum(r["normal_used"] for r in rows[:n]),
                   recovery=proof, e0=digest(0), session=session))
        if smoke:
            gate = done
    put("CLAIM.json", dict(task=task, assignment=pre.TASKS[task], arm="pre", budget=pre.scope.PIN,
                           trial="smoke01", policy_sha256=h, gate=gate))
    return files


@contextmanager
def in_memory(task, files):
    system, data = volume.roots(task)
    def name(path):
        p = Path(path).as_posix()
        return p.removeprefix(system+"/").removeprefix(data+"/")

    def exists(path):
        n = name(path)
        return n in files and Path(path) == Path(volume.physical(task, n))

    def stamp(path, folder=False):
        dev = 2 if Path(path).as_posix().startswith(volume.MOUNT) else 1
        return NS(st_dev=dev, st_size=0 if folder else len(files[name(path)]))

    def entry(root, n, base, read=False):
        assert root == Path(base) and exists(root/n)
        s = stamp(root/n)
        key = base+"/"+n
        row = dict(relative=n, member=key[1:], server_path=key, device=s.st_dev, inode=list(files).index(n),
                   sha256=sha256(files[n]).hexdigest(), bytes=s.st_size, mode="0o600", nlink=1,
                   uid=0, gid=0, mtime_ns=1000)
        return row, files[n] if read else None

    @contextmanager
    def stable(path, row):
        assert exists(path) and row["server_path"] == Path(path).as_posix()
        yield BytesIO(files[name(path)]), row

    with (patch.object(pre.scope, "entry", entry), patch.object(pre, "guarded", stamp),
          patch.object(wire, "stable", stable), patch.object(archive, "exists", exists),
          patch.object(Path, "exists", exists), patch.multiple(volume, guarded=stamp, exists=exists,
          load_bytes=lambda path: files[name(path)], sha256=lambda path: sha256(files[name(path)]).hexdigest())):
        yield Path(system)


class Delivery(unittest.TestCase):
    def test_freeze_and_stream(self):
        for task, resumed in zip(volume.TASKS, (False, True), strict=True):
            files = inventory(task, resumed)
            with in_memory(task, files) as owner:
                package = pre.freeze(task, "smoke01", 1)
                self.assertEqual(pre.expected(package, task, "pre"), sorted(files))
                self.assertEqual(pre.original_roots(package), "|".join(volume.roots(task)))
                rows = package["members"]
                self.assertEqual(sum(m["device"] == 2 for m in rows), 24)
                self.assertEqual(sum(m["relative"].endswith(".pt") for m in rows), 26)
                self.assertFalse(package["protection"]["release_allowed"])
                self.assertEqual(len(rows), 96 if resumed else 93)
                for start in (0, len(rows)//2):
                    raw = BytesIO()
                    pre.stream(raw, owner, package, start)
                    raw.seek(0)
                    for i, row in enumerate(rows[start:], start):
                        index, n = struct.unpack("!QQ", raw.read(16))
                        self.assertEqual(index, i)
                        blob = gzip.decompress(raw.read(n))
                        self.assertEqual(blob, wire.header(row)+files[row["relative"]]+bytes(wire.padded(row["bytes"])))
                    end, n = struct.unpack("!QQ", raw.read(16))
                    self.assertEqual(end, len(rows))
                    self.assertEqual(gzip.decompress(raw.read(n)),
                                     wire.marker(sum(512+r["bytes"]+wire.padded(r["bytes"]) for r in rows)))
                    self.assertEqual(raw.read(), b"")
                for field, value in (("device", 1), ("server_path", "/wrong"), ("member", "wrong"), ("nlink", 2)):
                    bad = deepcopy(package)
                    next(r for r in bad["members"] if r["device"] == 2)[field] = value
                    with self.assertRaises(ValueError):
                        pre.expected(bad, task, "pre")
                files[package["protection"]["final"]] = b"changed"
                with self.assertRaises(ValueError):
                    pre.stream(BytesIO(), owner, package, len(rows))

    def test_kd_untouched(self):
        plan = dict(task="B03P", arm="pre", base=pre.scope.ROOT+"/B03P")
        self.assertEqual(pre.original_roots(plan), plan["base"])
        for name in ("formal/state_0000.pt", "resume01/state_2000.pt", "smoke01/state_0002.pt"):
            self.assertEqual(pre._base("B03P", name), plan["base"])


if __name__ == "__main__":
    unittest.main()
