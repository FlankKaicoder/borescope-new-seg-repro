"""No network, torch, models, data or real indexes. Exercise B04 routing and the real archive protocol."""
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import shlex
import struct
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import zipfile

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.engine.receive import expected
from scripts.pcss_phase6b.p00 import archive as p00
from scripts.pcss_phase6b.rotation import indexing, transfer
from scripts.pcss_phase7.storage import scope, member
from . import dual

FAIL = TestCase().assertRaises
GiB, MiB = dual.GiB, dual.MiB
FREE = (int(13.5*GiB), int(8.8*GiB)-270*MiB)
MOCK = dict(stage="smoke", arm="j0", effective_updates=105, TEST=0, status="TRAIN_COMPLETE",
            prediction_bytes=5141646, endpoint=dict(checkpoint=dict(bytes=184316623)))


def data(name):
    if not name.endswith((".pt", ".npz")):
        return p00.encoded(dict(synthetic=name))
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        if name.endswith(".pt"):
            keys = ("PCSS_PHASE5_FULL_CHECKPOINT_V1 bindings owner step epoch state ema optimizer "
                    "optimizer_names scheduler criterion role_state_sha256 policy scaler backend rng "
                    "training_modes ema_modes class_names model_config 0").split()
            z.writestr("archive/data.pkl", pickle.dumps(dict.fromkeys(keys), protocol=4))
            z.writestr("archive/data/0", name.encode())
            z.writestr("archive/version", "3\n")
            z.writestr("archive/byteorder", "little")
        else:
            z.writestr("receipt.npy", name.encode())
    return buf.getvalue()


def smoke_transfer(root):
    """The stub returns exact SSH payload formats, including an interrupted second TAR."""
    folder = "B04/smoke01/j0"
    out = root/folder
    files = sorted(expected()+["run/s01/MOUNTS.json"])
    bodies = {name: data(name) for name in files}
    systems = {name: (dual.DATA if name.startswith("checkpoints/") else dual.ROOT)+"/smoke01/j0"
               for name in files}
    hashes = {name: p00.digest(raw) for name, raw in bodies.items()}
    arguments = (folder, out, expected(), "DONE.json", hashes["DONE.json"])
    chunks = []

    def stub(cmd):
        command = shlex.split(cmd.rsplit("; ", 1)[1])
        if command[0] == "sha256sum":
            assert command[1:] == [systems[n]+"/"+n for n in files]
            return "".join(hashes[n]+"  "+systems[n]+"/"+n+"\n" for n in files).encode()
        src, group = command[2], command[5:]
        assert command[:5] == ["tar", "-C", src, "-cf", "-"]
        assert group == [n for n in files if systems[n] == src]
        chunks.append(src)
        if len(chunks) == 2:
            raise EOFError("synthetic drop")
        buf = BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tar:
            for n in group:
                rec = tarfile.TarInfo(n)
                rec.size = len(bodies[n])
                tar.addfile(rec, BytesIO(bodies[n]))
        return buf.getvalue()

    with patch.object(remote, "run", stub), patch.dict(os.environ, P7_ARCH=str(root)):
        with FAIL(EOFError):
            dual.receive_smoke(*arguments)
        assert not (out/"SHA256SUMS").exists()
        assert dual.receive_smoke(*arguments) == dual.receive_smoke(*arguments) == hashes
        assert len(chunks) == 3 and chunks[-1] == chunks[-2]
        assert json.loads((out/"PHYSICAL_SOURCES.json").read_bytes()) == {n: systems[n]+"/"+n for n in files}
        with FAIL(ValueError):
            dual.receive_smoke(*arguments[:-1], "0"*64)
    return len(files)


def worker_route(temp):
    """Simulate the worker's Path joins, checkpoint ownership, write scope and restart."""
    from tools.pcss_phase5 import runtime as rt
    from tools.pcss_v04 import pilot_run as pilot
    mount = temp/"workerdata"
    mount.mkdir()
    system = temp/"workersys"/"B04"
    own = system/"smoke01/j0"
    formal = system/"formal/j0"
    own.mkdir(parents=True)
    formal.mkdir(parents=True)
    trial = SimpleNamespace(stage="smoke", task="B04", arm="j0", trial="smoke01")
    modules = {"fcntl": ModuleType("fcntl")} if os.name == "nt" else {}
    with (patch.dict(sys.modules, modules), patch.multiple(dual, ROOT=system.as_posix(),
          DATA=(mount/"b04").as_posix(), MOUNT=str(mount)), patch.object(dual, "_mounts", return_value=FREE)):
        from scripts.pcss_phase6b.engine import worker
        assert dual.budget(MOCK) < FREE[0]
        for free in ((10*GiB, FREE[1]), (FREE[0], 8*GiB)):
            with FAIL(ValueError):
                dual._capacity(*free, MOCK["prediction_bytes"], MOCK["endpoint"]["checkpoint"]["bytes"], 41)
        assert dual.routed(own)/"val" == own/"val"
        for name in ("checkpoints/E009.pt", "../escape", "/absolute", "checkpoints/../bad", "checkpoints/E205.pt"):
            with FAIL(ValueError):
                dual.locate(own, name)

        def synthetic(args, policy, routed, session, gate, progress):
            stage = "smoke" if args.stage == "smoke" else "formal"
            actual = dual._volume(routed)
            guard = pilot.PilotIO(routed, dict(val_metadata=dict(val_config=dict(path=str(temp/"fake")),
                                 val_config_path=str(temp/"x"), val_metadata_path=str(temp/"y"))))
            with guard.scope():
                if args.stage != "resume":
                    (routed/"checkpoints").mkdir()
                holder, path = rt._owned_checkpoint(routed, dict(execution_id="B04", arm_id="j0", stage=stage), 5)
                assert holder == actual and path == routed/"checkpoints/E005.pt"
                assert path == routed/"checkpoints"/"E005.pt" and not (Path(routed)/"checkpoints").exists()
                body = b"sealed"
                ref = dict(file="checkpoints/E005.pt", bytes=len(body), sha256=p00.digest(body), epoch=5, step=105)
                if args.stage != "resume":
                    with path.open("xb") as f:
                        f.write(body)
                    with path.with_suffix(".receipt.json").open("xb") as f:
                        f.write(p00.encoded(ref))
                    row = dict(epoch=5, checkpoint=ref, predictions={"bytes": 1024}, boundary_free=FREE[0],
                               projected_remaining_bytes=100000)
                    with (routed/"epochs.jsonl").open("x", encoding="utf-8") as f:
                        for i in range(1, 5):
                            pilot.append_row(f, dict(epoch=i))
                        pilot.append_row(f, row)
                    assert row["projected_checkpoint_bytes"] == (0 if stage == "smoke" else 39*(2*MiB+len(body)))
                assert pilot.verify_file(routed, ref) == dual.verify_file(routed, ref) == path
                with FAIL(ValueError):
                    dual.verify_file(routed, dict(ref, sha256="0"*64))
                with FAIL(PermissionError):
                    guard.cpu.check_write(actual/"anything_else")
                with FAIL(ValueError):
                    rt._owned_checkpoint(routed, dict(execution_id="B04", arm_id="j0", stage=stage), 6)
            return path

        first = worker.sample
        wrapped = dual.wrap_execute(synthetic)
        path = wrapped(trial, {"task": "B04"}, own, own/"s01", None, {})
        assert worker.sample is first and path.parent == mount/"b04/smoke01/j0/checkpoints"
        with FAIL(FileExistsError):
            wrapped(trial, {"task": "B04"}, own, own/"s02", None, {})
        trial.stage = "formal"
        separate = wrapped(trial, {"task": "B04"}, formal, formal/"s01", MOCK, {})
        assert separate != path
        with FAIL(ValueError):
            dual.budget(MOCK)
        trial.stage = "resume"
        assert wrapped(trial, {"task": "B04"}, formal, formal/"s02", MOCK, {}) == separate
        assert json.loads((formal/"s02/MOUNTS.json").read_bytes())["checkpoint_count"] == 39


def fixture(root):
    """Single physical scratch drive. Emulate POSIX header names, then assign synthetic device IDs."""
    home = root/"sys"
    volume = root/"volume"
    arm = home/"formal/j0"
    arm.mkdir(parents=True)
    raw_send = transfer.send
    stream = BytesIO()
    other = scope.address("B04", "j0")
    names = scope.names("B04")
    rows = []
    with patch.multiple(dual, ROOT=home.as_posix(), DATA=volume.as_posix()), dual.storage():
        routed = dual.routed(arm)
        for name in names:
            path = routed/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data(name))
            row, _ = scope.entry(arm, name, arm.as_posix())
            assert row["server_path"] == path.as_posix()
            source = ("/root/autodl-tmp/p7_b04_20261215/formal/j0" if name.startswith("checkpoints/") else other)
            row.update(server_path=source+"/"+name, member=source[1:]+"/"+name)
            rows.append(row)
        with FAIL(ValueError):
            scope.layout(arm, names)  # Both fixture paths are on the same physical device.
        with FAIL(ValueError):
            transfer.send(BytesIO(), arm, rows, 0)  # Unbound path.
        raw_send(stream, routed, rows, 0)
    for row in rows:
        row["device"] = 2 if row["relative"].startswith("checkpoints/") else 1
    p = dict(initial=0, recovery=[195, 200], best=dict(MASTER=80, EMA=185), last=dict(MASTER=200, EMA=200))
    plan = dict(schema=scope.SCHEMA, base=other, seed=42, protection=p, claim_sha256="a"*64,
                e2e=False, torch_cpu_epochs=scope.samples(p), members=rows, type="complete",
                task="B04", arm="j0", budget=scope.PIN)
    return plan, stream.getvalue()


def index_journal(root, dest, plan, receipt):
    package, items = indexing.entries(root, dest, plan, receipt)
    assert items[1][2][0]["original_roots"] == plan["base"]+"|"+dual.DATA+"/formal/j0"
    assert [r["server_path"] for r in items[0][2]] == [r["server_path"] for r in plan["members"]]
    for name, _, rows in items:
        with (root/name).open("x", encoding="utf-8", newline="") as stream:
            csv.DictWriter(stream, fieldnames=list(rows[0])).writeheader()
    original = p00.replace_if_stable
    calls = []

    def stopped(path, before, after):
        calls.append(path)
        if len(calls) > 1:
            raise RuntimeError("interrupted after the first CSV")
        original(path, before, after)

    pin = p00.digest(p00.encoded(receipt))
    args = (root, dest, package, items, pin)
    with patch.object(p00, "replace_if_stable", stopped), FAIL(RuntimeError):
        p00.transaction(*args)
    assert (dest/p00.JOURNAL).is_file() and not (dest/p00.COMMITTED).exists()
    assert [a == b for a, b in p00.revisions(root, package, items).values()] == [True, False]
    assert p00.transaction(*args) == p00.transaction(*args)
    for name, key, rows in items:
        with (root/name).open(encoding="utf-8", newline="") as stream:
            assert len([r for r in csv.DictReader(stream) if r[key] == package]) == len(rows)
    with FAIL(ValueError):
        p00.transaction(*args[:-1], "f"*64)


def publication(root):
    plan, raw = fixture(root)
    dest = root/"batch"
    dest.mkdir()
    rows = plan["members"]
    assert len(rows) == 607
    assert sum(m["device"] == 2 for m in rows) == 82
    with dual.storage():
        scope.inventory_check(plan, "B04", "j0")
        names = member.expected(plan, "B04", "j0")
        for i, row in enumerate(rows):
            if row["relative"].startswith("checkpoints/"):
                break
        fake = plan["base"]+"/"+row["relative"]
        for changed in (dict(row, server_path=fake, member=fake[1:]), dict(row, device=1), rows[i+1]):
            with FAIL(ValueError):
                member.expected(dict(plan, members=rows[:i]+[changed]+rows[i+1:]), "B04", "j0")
        segment = member.segment_names(0, 50)
        partial = dict(plan, type="segment", lo=0, hi=50, authorization="b"*64,
                       members=[m for m in rows if m["relative"] in segment])
        assert member.expected(partial, "B04", "j0") == segment
        closure = dict(plan, type="closure", members=[m for m in rows if m["relative"] in scope.LOGS])
        assert member.expected(closure, "B04", "j0") == sorted(scope.LOGS)

        p00.save_once(dest/transfer.PLAN, p00.encoded(plan))
        p00.save_once(dest/transfer.SUMS, p00.sums(plan))
        wrong = [dict(rows[0], sha256="0"*64), *rows[1:]]
        with FAIL(ValueError):
            transfer.receive(BytesIO(raw), dest, wrong, 0)
        assert transfer.progress(dest) == 0
        stop = 16+struct.unpack("!QQ", raw[:16])[1]
        with FAIL(EOFError):
            transfer.receive(BytesIO(raw[:stop+8]), dest, rows, 0)
        assert transfer.progress(dest) == 1
        with FAIL(ValueError):
            transfer.receive(BytesIO(raw), dest, rows, 1)
        trailer = transfer.receive(BytesIO(raw[stop:]), dest, rows, 1)
        transfer.finish(dest, rows, trailer)
        receipt = member.verify(dest, plan, "B04", "j0")
        p00.save_once(dest/transfer.RECEIPT, p00.encoded(receipt))
        assert receipt["checkpoint_pt_members"] == 41 and receipt["npz_crc_checked"] == 80
        out = root/"recovered"
        selected = set(names)
        result = member.recover(dest, plan, receipt, out, selected)
        assert result == {m["relative"]: m["sha256"] for m in rows}
        assert member.recover(dest, plan, receipt, out, {"checkpoints/E195.pt"}) == {
            "checkpoints/E195.pt": result["checkpoints/E195.pt"]}
        with FAIL(ValueError):
            member.recover(dest, plan, dict(receipt, sha256="0"*64), out, {"checkpoints/E195.pt"})
        with FAIL(ValueError):
            p00.save_once(out/"checkpoints/E195.pt", b"changed")
        index_journal(root, dest, plan, receipt)
    with FAIL(ValueError):
        member.expected(plan, "B04", "j0")  # All scoped patches must be gone.
    return len(result)


def main():
    assert __debug__ and "torch" not in sys.modules
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        root = Path(folder)
        worker_route(root)
        count = smoke_transfer(root/"smoke")
        recovered = publication(root)
    assert "torch" not in sys.modules
    print("PASS", dict(smoke_files=count, recovered=recovered, pt=41, npz=80, interrupted=True,
                       conflicting_replays_rejected=True, index_recovered=True, torch=False, real_mounts=False))


if __name__ == "__main__":
    main()
