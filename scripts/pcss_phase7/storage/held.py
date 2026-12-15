"""Cold copy of the exact B04 U3072 HOLD. No formal completion or release path."""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import zipfile

from scripts.pcss_phase6b.p00 import archive as p00
from scripts.pcss_phase6b.p00.archive import digest, encoded, exists, guarded, load_bytes, require, save_once, stable
from scripts.pcss_phase6b.rotation import transfer as tx
from tools.exp18.common import digest as semantic
from . import member, scope

SCHEMA = "P7_B04_HOLD_U3072_V1"
TAG, SOURCE = "b04-cold01", "B04/cold01"
ROOT = "/root/p7_20261215/B04"
PREFIX = "formal/j0/"
VOLUME = "/root/autodl-tmp/p7_b04_20261215/formal/j0"
CPU = [0, 5, 115, 140, 145]
CLAIM = "0c50a067daf610c5ea6c8b4de16bb8db92db30d0cfca669e4925057d12331bda"
POLICY = "a16c8a0821d9cb91cabcca7cf01503823af2b9346b0aa0d0f1a08ce658b322f8"
BUNDLE = "899b791d645dc7f9672ea5cb5f58015da66290195f40729f88993786ef0325e2"
SMOKE = "0162ba1584bde20674362abf1629fec0bd6b3400b87375db2490943c17d71c4d"
E145 = "746c5fc0f6de80b25859273436cc2e58178bb234c6302779c5f2bc638642e2d3"
PINS = {
    "CLAIM.json": CLAIM,
    PREFIX+"POLICY.json": "3ad98ec59f0574f3a2a77984ed6444bbaba327f3b11ea9f128b970543f82fabf",
    PREFIX+"START.json": "9740a73fc8240c9428d50e14332c1c5fe7c4ab5cdcf7b27850201397e7d4b2ea",
    PREFIX+"epochs.jsonl": "ff3085128bda47dc4c8919a734c54ee65c2d5bba0b08154f1fc55e179b046804",
    PREFIX+"steps.jsonl": "2c5b7b6d26854cbfb2a11b04c157ac4b2ee3c0693f360e97c258f5daca27747d",
    PREFIX+"run/s02/HOLD.json": "3921965d1e607f98fe66a5408e4a4d861863dd57bcc2a959babb718d42fbdd0e",
    PREFIX+"checkpoints/E145.pt": E145,
}
FIRST = {"epochs.jsonl": (115, "8c2fa75ce1b23b53a00c73739dd0312293319e28efbb5f4174d7031865ca8094"),
         "steps.jsonl": (2418, "cddd7d2430e8cc8ad2bf85db1065d10ed0d092a08a59d768a6376518cf6dad31")}


def roster():
    leaves = member.segment_names(0, 145) + ["START.json", "POLICY.json", "epochs.jsonl", "steps.jsonl",
                                            "run/s02/HOLD.json", "run/s02/in/POOL.json"]
    for session in ("s01", "s02"):
        run = "run/"+session+"/"
        leaves.extend(run+n for n in ("ATTEMPT.json", "MOUNTS.json"))
        for reader in ("p0", "p1"):
            items = ["SPEC.json", "CPU.log"]
            if session == "s02":
                items.extend(["STREAM.json", "WORKER.json"])
            leaves.extend(run+"in/"+reader+"/"+n for n in items)
    return {name: (VOLUME+"/"+name[len(PREFIX):] if name.startswith(PREFIX+"checkpoints/") else ROOT+"/"+name)
            for name in sorted(["CLAIM.json"]+[PREFIX+n for n in leaves])}


PATHS = roster()


def envelope(source_sha):
    require(scope.is_sha(source_sha), "Unverified cold reader")
    return dict(schema=SCHEMA, type="held", task="B04", arm="j0", seed=42, budget=scope.PIN,
                claim_sha256=CLAIM, policy_sha256=POLICY, bundle=BUNDLE, reader_sha256=source_sha,
                training_status="HOLD", attempted=3072, logged=3071, closed_epochs=146, restore_epoch=145,
                restore_step=3045, replay_steps=26, checkpoint=E145, torch_cpu_epochs=CPU,
                formal_complete=False, release_allowed=False)


def validate(plan, pin):
    require({k:v for k,v in plan.items() if k != "members"} == envelope(pin), "Not the held B04 arm")
    require(len(PATHS) == 460 and [r["relative"] for r in plan["members"]] == list(PATHS), "Unexpected roster")
    seen, devices = set(), {}
    for r in plan["members"]:
        name = r["relative"]
        src = PATHS[name]
        data = src.startswith(VOLUME+"/")
        key = r["device"], r["inode"]
        require(r["server_path"] == "/"+r["member"] == src and r["nlink"] == 1 and
                key not in seen and devices.setdefault(data, key[0]) == key[0] and
                set(r) == {*p00.COLUMNS, "server_path", "relative", "member", "ctime_ns", "allocated_bytes"} and
                all(type(r[k]) is int and r[k] >= 0 for k in
                    ("bytes","mtime_ns","ctime_ns","inode","device","allocated_bytes","uid","gid")) and
                0 < r["bytes"] < tx.LIMIT and 0 <= int(r["mode"],8) <= 0o777 and scope.is_sha(r["sha256"]) and
                PINS.get(name,r["sha256"]) == r["sha256"], "Unexpected physical file: "+name)
        seen.add(key)
    require(len(set(devices.values())) == 2, "Expected two devices")
    return {m["relative"]:m for m in plan["members"]}


def journals(read):
    """Only four fixed artifacts. No TRAIN packet, class label or evaluation access."""
    def grab(name):
        raw = read(PREFIX+name)
        require(digest(raw) == PINS[PREFIX+name], "Unbound ledger: "+name)
        return raw

    def records(name, total):
        raw = grab(name)
        rows = raw.splitlines(keepends=True)
        count, pin = FIRST[name]
        require(len(rows) == total and raw.endswith(b"\n") and digest(b"".join(rows[:count])) == pin,
                "Changed first session or uncommitted suffix")
        return [json.loads(row) for row in rows]

    policy, start = (json.loads(grab(n)) for n in ("POLICY.json","START.json"))
    cfg, common = policy["config"], start["bindings"]
    require(semantic(policy) == POLICY and policy["assignment"] == scope.TASKS["B04"] and
            policy["implementation"]["bundle"] == BUNDLE and policy["implementation"]["protocol"] == scope.PIN
            and policy["workers"] == 2 and cfg["test_authorized"] is False and
            common == dict(arm_id="j0", stage="formal", seed=42, code_commit=policy["code_commit"],
                           source_sha256=semantic(policy["implementation"]), execution_id="B04",
                           config_sha256=semantic(cfg), approval_sha256=POLICY, prediction_view="one_to_many",
                           replay_summary_sha256=policy["manifest"], plan_sha256=None), "Policy or START mismatch")
    steps, epochs = records("steps.jsonl", 3071), records("epochs.jsonl", 146)
    for i, row in enumerate(steps, 1):
        h = row["activation_offload"]
        require((row["step"], row["epoch"], row["batch_index"], row["images"], row["adamw_calls"],
                 row["ema_updates"], row["amp_skips"], row["criterion"]["updates"]) ==
                (i, (i-1)//21+1, (i-1)%21, 28 if i%21 == 0 else 32, 1, i, 0, (i-1)//21)
                and row["selected_class_exposures"] == row["class_exposures"] == [0]*6
                and row["active_rois"] == row["decoder_updates"] == row["normal_images"] == 0
                and math.isfinite(row["loss"]) and row["loss"] == row["yolo_loss"] and h["calls"] == 1
                and h["pin_memory"] is True and h["packed"] == h["unpacked"] > 0
                and h["host_to_device_bytes"] == h["device_to_host_bytes"] > 0, "B04 update clock")
    require(semantic([(s["native_batch_sha256"],s["trace_sha256"]) for s in steps]) ==
            "40219d528ee777b780966f81a48869b613b168b0414ccb4064ea12f34c29bc05", "TRAIN prefix")
    for e, row in enumerate(epochs, 1):
        require(row["epoch"] == e and row["step"] == e*21 and
                all((k in row) == (e%5 == 0) for k in ("checkpoint","predictions","val")), "Epoch cadence")
    require(epochs[144]["checkpoint"]["sha256"] == E145 and epochs[144]["checkpoint"]["step"] == 3045,
            "Unverified latest checkpoint")
    return policy, start, epochs


def sessions(read, policy, epochs, refs):
    claim = json.loads(read("CLAIM.json"))
    require(claim["task"] == "B04" and claim["arm"] == "j0" and claim["budget"] == scope.PIN and
            claim["assignment"] == policy["assignment"] and claim["policy_sha256"] == POLICY and
            claim["gate"] == SMOKE and claim["trial"] == "smoke02", "Wrong claim")
    modules = policy["implementation"]["modules"]
    stream = modules["scripts/pcss_phase6b/replay_s/stream.py"]
    spec = dict(root=policy["root"], manifest=policy["manifest"], arm="j0", seed=42, recipe="A0",
                plan=None, plan_sha=None, probe=False, mode="native", stream=stream)
    for n, stage, pin, count in (("s01","formal",None,41), ("s02","resume",epochs[114]["checkpoint"]["sha256"],17)):
        root = PREFIX+"run/"+n+"/"
        attempt = json.loads(read(root+"ATTEMPT.json"))
        mount = json.loads(read(root+"MOUNTS.json"))
        require((attempt["task"],attempt["arm"],attempt["stage"],attempt["resume"],attempt["gate"]) ==
                ("B04","j0",stage,pin,SMOKE) and mount["stage"] == stage and mount["checkpoint_count"] == count
                and mount["system"] == ROOT+"/formal/j0" and mount["checkpoints"] == VOLUME+"/checkpoints"
                and mount["system_dev"] == refs[PREFIX+"START.json"]["device"]
                and mount["data_dev"] == refs[PREFIX+"checkpoints/E145.pt"]["device"], "Session binding")
        for i in range(2):
            require(json.loads(read(root+f"in/p{i}/SPEC.json")) == spec, "Supplier identity")
    held = json.loads(read(PREFIX+"run/s02/HOLD.json"))
    require((held["attempted_step"],held["last_committed_step"],held["adamw_calls"],held["failure"]) ==
            (3072,3071,0,"Nonfinite J1 yolo"), "Wrong stop")
    folder = PREFIX+"run/s02/in/"
    pool = json.loads(read(folder+"POOL.json"))
    require(pool["cancelled"] is True and pool["workers"] == 2 and pool["last_epoch"] == 200 and
            pool["stream_sha256"] == stream and len(pool["receipts"]) == 2 and
            pool["prefetch_sha256"] == modules["scripts/pcss_phase6b/engine/prefetch.py"] and
            all(pool[k] == spec[k] for k in ("manifest","seed","recipe","arm","plan_sha")), "Cancelled pool")
    history = pool["history"]
    require([x["epoch"] for x in history] == list(range(116,149)), "Missing CPU epoch")
    for x in history:
        e = x["epoch"]
        require(x["reader"] == (e-1)%5%2 and x["consumed"] == (21 if e <= 146 else 6 if e == 147 else 0)
                and x["received"] == 21, "Packet consumption")
    for i in range(2):
        base = folder+f"p{i}/"
        worker = json.loads(read(base+"WORKER.json"))
        journal = json.loads(read(base+"STREAM.json"))
        tickets = [[x["epoch"]-1,21,x["received"]] for x in history if x["reader"] == i and x["received"]]
        require(pool["receipts"][i] == refs[base+"STREAM.json"]["sha256"] and
                journal["worker_sha256"] == refs[base+"WORKER.json"]["sha256"] and
                journal["spec_sha256"] == worker["spec_sha256"] == refs[base+"SPEC.json"]["sha256"] and
                journal["stream"] == stream and journal["history"] == worker["history"] == tickets
                and not any(worker["guard"].values()), "Receipt continuity")


def audit(read, refs, arm):
    from scripts.pcss_phase6b.engine import evaluation
    policy, start, epochs = journals(read)
    sessions(read, policy, epochs, refs)
    binding = start["bindings"]
    saved = {0:start["e0_checkpoint"]}
    for event in epochs[4::5]:
        e = event["epoch"]
        saved[e] = event["checkpoint"]
        jobs = event["val"]
        marker = json.loads(read(PREFIX+f"val/epoch_{e:03d}.json"))
        require(set(jobs) == set(scope.JOBS) and marker == dict(epoch=e, checkpoint_sha256=saved[e]["sha256"],
                split="VAL", jobs=jobs), "Incomplete VAL marker")
        for job, item in jobs.items():
            role, mode = job.split("_")
            tail = f"{e:03d}_{job}.json"
            path = PREFIX+"val/validation_"+tail
            val = json.loads(read(path))
            b = val["binding"]
            require(item["file"] == path[len(PREFIX):] and
                    all(item[k] == refs[path][k] for k in ("bytes","sha256")) and
                    json.loads(read(PREFIX+"val/begin_"+tail)) == b and all(b[k] == v for k,v in binding.items())
                    and (b["role"],b["mode"],b["epoch"],b["step"],b["split"]) == (role,mode,e,e*21,"VAL")
                    and b["checkpoint_sha256"] == saved[e]["sha256"] and
                    b["evaluation_state_sha256"] == saved[e]["role_state_sha256"][role] and
                    b["evaluator_sha256"] == evaluation.EVALUATOR_SHA256 == semantic(val["evaluator"])
                    and b["val_files_sha256"] == evaluation.VAL_FILES_SHA and
                    val["evaluation_sha256"] == semantic(val["evaluation"]), "VAL identity mismatch")
        require(evaluation.verify_epoch(arm, e, deep=False) == event["predictions"], "Wrong prediction receipt")
    for e, state in saved.items():
        name = scope.weight(e)
        require(state["file"] == name and state["epoch"] == e and state["step"] == e*21 and
                all(refs[PREFIX+name][k] == state[k] for k in ("sha256","bytes")) and
                json.loads(read(PREFIX+name[:-3]+".receipt.json")) == state and
                set(state["role_state_sha256"]) == set(scope.ROLES) and
                all(scope.is_sha(s) for s in state["role_state_sha256"].values()) and
                all(scope.is_sha(state[k+"_sha256"]) for k in ("criterion_state","policy","payload_state")),
                "Changed checkpoint or sidecar")
    return binding, saved


def children(path, names):
    guarded(path, True)
    require({p.name for p in path.iterdir()} == set(names), "Unexpected contents of "+path.name)


def layout():
    owner = Path(ROOT)/"formal/j0"
    volume = Path(VOLUME)
    children(owner, ("POLICY.json","START.json","epochs.jsonl","steps.jsonl","predictions","val","val_runtime","run"))
    children(volume, ["checkpoints"])
    children(owner/"run", ["s01","s02"])
    children(owner/"run/s01", ["ATTEMPT.json","MOUNTS.json","in","runtime"])
    children(owner/"run/s02", ["ATTEMPT.json","MOUNTS.json","HOLD.json","in","runtime"])
    for n in ("s01","s02"):
        folder = owner/"run"/n/"in"
        children(folder, ["p0","p1"] + (["POOL.json"] if n=="s02" else []))
        for p in ("p0","p1"):
            children(folder/p, ["CPU.log","SPEC.json","ipc","scratch"] +
                     (["STREAM.json","WORKER.json"] if n=="s02" else []))
    for group in ("checkpoints","val","predictions"):
        folder = (volume if group=="checkpoints" else owner)/group
        children(folder, [PurePosixPath(n).name for n in PATHS if n.startswith(PREFIX+group+"/")])
    require(guarded(volume,True).st_dev == guarded(Path("/root/autodl-tmp"),True).st_dev !=
            guarded(owner,True).st_dev, "Changed devices")
    require(digest(load_bytes(Path(ROOT)/"smoke02/j0/DONE.json")) == SMOKE, "Changed Smoke")


def fresh(plan, pin):
    validate(plan, pin)
    layout()
    for row in plan["members"]:
        st = guarded(Path(PATHS[row["relative"]]))
        require(st.st_ctime_ns == row["ctime_ns"] and
                all(row[k] == v for k,v in p00.identity(st).items()), "Frozen member changed")


def freeze(pin):
    from scripts.pcss_phase6b.rotation.server import probe
    layout()
    records = []
    for name, address in PATHS.items():
        path = Path(address)
        row, _ = scope.entry(path.parent,path.name,path.parent.as_posix())
        records.append(dict(row, relative=name))
    plan = dict(envelope(pin), members=records)
    refs = validate(plan, pin)
    binding, saved = audit(lambda n:load_bytes(Path(PATHS[n])), refs, Path(ROOT)/"formal/j0")
    # CPU-only, owner-bound full state verification on the original data volume.
    for e in CPU:
        probe(Path(VOLUME), binding, saved[e])
    fresh(plan, pin)
    return plan


class Physical:
    def __truediv__(self, name):
        return Path(PATHS[name])


def server(action, pin):
    from scripts.pcss_phase6b.rotation.server import lock
    require(os.name == "posix" and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            digest(load_bytes(Path(__file__).resolve().parents[3]/"source.tgz")) == pin, "Cold reader source")
    owner = Path(ROOT)/"formal/j0"
    guarded(owner,True)
    with lock(owner,False), redirect_stdout(sys.stderr):
        if action == "freeze":
            payload = encoded(freeze(pin))
            sys.__stdout__.buffer.write(payload)
        else:
            req = json.loads(sys.stdin.buffer.readline(2**20))
            plan, start = req["plan"], req["start"]
            require(type(start) is int and 0 <= start <= len(PATHS), "Invalid member offset")
            fresh(plan,pin)
            tx.send(sys.__stdout__.buffer, Physical(), plan["members"], start)
            fresh(plan,pin)


def command(action, source, pin):
    from ..publish import env, PY
    require(action in ("freeze","stream") and scope.is_sha(pin), "Bound cold operation")
    return (f"set -eu; umask 077; {env(source)}; export CUDA_VISIBLE_DEVICES='' "
            "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false; "
            f"echo '{pin}  source.tgz' | sha256sum --quiet -c -; "
            f"exec {PY} -B -u -m scripts.pcss_phase7.storage.held {action} --source-sha {pin}")


def check_blob(stream, row):
    require(hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"], "Member changed")
    name = row["relative"]
    if not name.endswith((".pt",".npz")):
        return
    with zipfile.ZipFile(stream) as z:
        names = z.namelist()
        require(len(set(names)) == len(names) and z.testzip() is None, "Container CRC or member names")
        if name.endswith(".pt"):
            require(tx.pt_zip(z) > 0, "Incomplete model state")
        else:
            import numpy as np
            from scripts.pcss_phase6b.engine.evaluation import FIELDS
            keys = {"receipt.npy","ap_mask.npy","ap_box.npy"} | {
                f"{i:03d}_{k}.npy" for i in range(154) for k in FIELDS}
            require(set(names) == keys, "Incomplete dense VAL payload")
            meta = json.loads(str(np.load(io.BytesIO(z.read("receipt.npy")),allow_pickle=False)))
            return meta


def inspect_copy(home, plan, pin):
    refs = validate(plan,pin)
    allowed = {*refs, tx.PLAN, tx.SUMS}
    groups = {}
    for name in allowed:
        rel = PurePosixPath(name)
        for parent in rel.parents:
            groups.setdefault(parent, set()).add(rel.relative_to(parent).parts[0])
    for parent,names in groups.items():
        children(home/parent,names)
    require(load_bytes(home/tx.PLAN) == encoded(plan) and load_bytes(home/tx.SUMS) == p00.sums(plan),
            "Changed private inventory")
    for name, ref in refs.items():
        with stable(home/name) as (f,meta):
            require(meta["bytes"] == ref["bytes"], "Size differs from server")
            pred = check_blob(f, ref)
            if name.endswith(".npz"):
                require(pred == json.loads(load_bytes((home/name).with_suffix(".json")))["receipt"],
                        "NPZ receipt differs from sidecar")
    audit(lambda n:load_bytes(home/n),refs,home/PREFIX)


def decode(stream, members, start, save):
    """Consume P6 sealed gzip frames without a second private 5 GiB staging TAR."""
    require(0 <= start <= len(members), "Wrong offset")
    for i in range(start,len(members)+1):
        idx, size = struct.unpack("!QQ", tx.take(stream,16))
        require(i == idx and 0 < size < tx.LIMIT, "Unexpected frame")
        with gzip.GzipFile(fileobj=io.BytesIO(tx.take(stream,size))) as gz:
            if i == len(members):
                n = sum(512+r["bytes"]+tx.padded(r["bytes"]) for r in members)
                tail = tx.marker(n)
                require(gz.read(len(tail)+1) == tail and not stream.read(1), "Unexpected trailer")
                return
            row = members[i]
            require(tx.take(gz,512) == tx.header(row), "Unexpected physical TAR header")
            body = tx.take(gz,row["bytes"])
            pad = tx.padded(row["bytes"])
            require(gz.read(pad+1) == bytes(pad) and digest(body) == row["sha256"], "Broken member")
            save(row["relative"],body)
            del body


def offset(home, members):
    for i, row in enumerate(members):
        path = home/row["relative"]
        if not exists(path):
            return i
        with stable(path) as (stream, meta):
            require(meta["bytes"] == row["bytes"] and hashlib.file_digest(stream,"sha256").hexdigest() ==
                    row["sha256"], "Conflicting member in cold copy")
    return len(members)


def pull(home, plan, source, pin):
    from scripts.pcss_phase6b.rotation.windows import line, pipe
    validate(plan,pin)
    rows = plan["members"]
    total = sum(r["bytes"] for r in rows)

    def save(name, raw):
        require(name in PATHS, "Unplanned cold member")
        path = home
        for part in PurePosixPath(name).parts[:-1]:
            path = path/part
            path.mkdir(exist_ok=True)
            guarded(path, True)
        save_once(home/name,raw)

    for retry in range(5):
        start = offset(home,rows)
        require(shutil.disk_usage(home).free >= total + sum(r["bytes"] for r in rows[start:]) + 2**30,
                "Need space for remaining inputs, local archive and 1 GiB allowance")
        print("HOLD_COPY",start,len(rows),flush=True)
        try:
            with pipe(command("stream",source,pin),deadline=1800) as job:
                job.stdin.write(line(dict(plan=plan,start=start)))
                job.stdin.close()
                decode(job.stdout, rows, start, save)
            return
        except (EOFError, BrokenPipeError, subprocess.TimeoutExpired):
            if retry == 4:
                raise
            time.sleep(2**retry)


def restore_sample(dest, plan):
    """Independently recover the last resumable state from the verified local package into RAM."""
    name = SOURCE+"/"+PREFIX+"checkpoints/E145.pt"
    entry, = [r for r in plan["members"] if r["relative"] == PREFIX+"checkpoints/E145.pt"]
    with stable(dest/p00.PACKAGE) as (file, _), tarfile.open(fileobj=file, mode="r|gz") as tar:
        for record in tar:
            if record.name == name:
                require(record.isfile() and record.size == entry["bytes"] and entry["sha256"] == E145,
                        "Not the last resumable state")
                with tar.extractfile(record) as stream:
                    check_blob(io.BytesIO(tx.take(stream,record.size)),entry)
                return
    raise ValueError("E145 missing from cold archive")


def publication(private, plan, receipt_pin, *, recheck):
    from .. import local_archive as local
    from unittest.mock import patch
    root = private.parent.parent
    dest = private/p00.BATCHES/TAG
    raw = load_bytes(dest/p00.RECEIPT)
    require(scope.is_sha(receipt_pin) and digest(raw) == receipt_pin, "Cold receipt mismatch")
    with patch.multiple(p00,RUN=local.RUN,PRIVATE=local.LABEL,allowed=local.allowed):
        if recheck:
            checked, inv = p00.verify(root,TAG,receipt_pin)
        else:
            # local.seal already performed complete frame, TAR, CRC and index readback.
            checked = json.loads(raw)
            inv = p00.load_plan(dest,TAG,checked["plan_sha256"])
        require(inv["sources"] == [SOURCE] and not inv["exclusions"] and inv == p00.freeze(private,TAG,[SOURCE])
                and checked["member_count"] == len(PATHS)+2 and checked["restore_sample"]["zip_crc"] is True,
                "Cold snapshot scope")
        package, items = p00.rows(root,dest,inv,checked)
        commit = json.loads(load_bytes(dest/p00.COMMITTED))
        require(commit["status"] == "PUBLISHED" and commit["archive"] == package and
                commit["indexed_source_files"] == len(PATHS)+2 and commit["verified_receipt_sha256"] == receipt_pin
                and all(a == b for a,b in p00.revisions(root,package,items).values()), "Archive index mismatch")
    restore_sample(dest,plan)
    return dict(status="VERIFIED_COLD_HOLD", task="B04", training_status="HOLD", release_allowed=False,
                formal_complete=False, reader=plan["reader_sha256"], source=BUNDLE, claim=CLAIM, policy=POLICY,
                physical_inventory=digest(encoded(plan)), receipt=receipt_pin, archive=checked["sha256"],
                archive_bytes=checked["archive_bytes"], remote_files=len(PATHS), indexed_files=len(PATHS)+2,
                remote_bytes=sum(row["bytes"] for row in plan["members"]), epochs=146, logged_steps=3071,
                uncommitted_step=3072, replay_steps=26, restore_epoch=145, restored_sha256=E145,
                cpu_sample_epochs=CPU, states=30, val_receipts=116, predictions=58)


def client(args):
    from .. import local_archive as local
    private = Path(os.environ["P7_ARCH"])
    guarded(private,True)
    require(private == private.parent.parent/local.RUN and private.resolve(strict=True) == private,
            "Wrong private drive")
    home = private/SOURCE
    guarded(home.parent,True)
    pin = args.source_sha
    dest = private/p00.BATCHES/TAG
    if args.action == "archive":
        from ..publish import remote
        require(scope.is_sha(pin) and args.source, "Supply dedicated reader tag and SHA256")
        home.mkdir(exist_ok=True)
        guarded(home,True)
        plan = json.loads(remote(command("freeze",args.source,pin)))
        validate(plan,pin)
        save_once(home/tx.PLAN, encoded(plan))
        save_once(home/tx.SUMS, p00.sums(plan))
        if not exists(dest/p00.PACKAGE):
            pull(home,plan,args.source,pin)
        inspect_copy(home,plan,pin)
        local.seal(TAG,[SOURCE])
        return publication(private,plan,digest(load_bytes(dest/p00.RECEIPT)),recheck=False)
    require(scope.is_sha(args.receipt), "Explicit cold receipt required")
    plan = json.loads(load_bytes(home/tx.PLAN))
    inspect_copy(home,plan,plan["reader_sha256"])
    return publication(private,plan,args.receipt,recheck=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","stream","archive","verify"))
    parser.add_argument("--source")
    parser.add_argument("--source-sha")
    parser.add_argument("--receipt")
    args = parser.parse_args()
    if args.action in ("freeze","stream"):
        server(args.action,args.source_sha)
    else:
        print(json.dumps(client(args),sort_keys=True),flush=True)


if __name__ == "__main__":
    main()
