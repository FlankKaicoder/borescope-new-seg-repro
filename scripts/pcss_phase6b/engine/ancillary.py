"""Receive exactly the side logs for one uninterrupted H200 run, without visiting the replay data."""
import argparse
import ast
from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import tarfile

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.p00.archive import (RUN, allowed, digest, encoded, exclusion, exists, guarded,
                                             paths, require, save_once, stable, sums)
from scripts.pcss_phase6b.rotation import scope, transfer
from tools.exp18.common import digest as semantic

SESSION = "run/s01/"
POOL = SESSION+"in/"
LOGS = ("job.log", "start", "end", "exit", "pid")
GUARDS = dict.fromkeys(("blocked_CUDA","blocked_real_model","blocked_load","blocked_write",
                       "blocked_TEST","blocked_delete","verified_CPU_loads"), 0)


def _read(path):
    with stable(path) as (stream, _):
        return stream.read()


def inputs(args):
    """Bind the recovered journals to the exact sealed package, not to a guessed server run."""
    scope.address(args.task, args.arm)
    require(scope.is_sha(args.pin) and re.fullmatch(r"[cde][0-9]{2}", args.name)
            and re.fullmatch(r"ancillary[0-9]{2}", args.tag)
            and re.fullmatch(r"[cde][a-z0-9_]+", args.job) and "test" not in args.job,
            "Unexpected destination, supervisor or DONE pin")
    allowed(args.name+"/"+args.tag)
    base, batch = paths(args.index_root, args.batch_tag)
    folder = args.recovered_dir.absolute()
    require(not folder.is_relative_to(batch) and not any(exclusion(k) == "protected" for k in folder.parts),
            "Unexpected input path")
    guarded(folder, True)
    recovery = json.loads(_read(folder/"RECOVERY.json"))
    inventory = _read(batch/transfer.PLAN)
    plan = json.loads(inventory)
    scope.inventory_check(plan, args.task, args.arm)
    receipt = _read(batch/transfer.RECEIPT)
    seal = json.loads(receipt)
    refs = {m["relative"]:m for m in plan["members"]}
    expected = [k for k in refs if k in scope.LOGS or k.startswith(("predictions/", "val/"))]
    require(seal["status"] == "VERIFIED" and seal["stage"] == "formal" and seal["server_base"] == plan["base"]
            and seal["archive"] == scope.ARCHIVE and seal["remote_inventory_sha256"] == digest(inventory)
            and inventory == encoded(plan) and len(expected) == 525 and refs["DONE.json"]["sha256"] == args.pin
            and recovery == dict(status="PASS", task=args.task, arm=args.arm, receipt_sha256=digest(receipt),
                                 archive_sha256=seal["sha256"], files=525, bytes=sum(refs[k]["bytes"] for k in expected),
                                 checkpoint_files_extracted=0, done_sha256=args.pin), "Recovery or archive mismatch")

    logs = {k:_read(folder/k) for k in scope.LOGS}
    require(all(len(v) == refs[k]["bytes"] and digest(v) == refs[k]["sha256"] for k,v in logs.items()),
            "Restored journals differ")
    start, done, policy = (json.loads(logs[k+".json"]) for k in ("START","DONE","POLICY"))
    cfg, b = policy["config"], start["bindings"]
    seed = plan["seed"]
    require(done["status"] == "TRAIN_COMPLETE" and done["resume_sha256"] is None
            and done["seconds"] == done["seconds_this_session"] and done["effective_updates"] == 4200
            and done["val_passes"] == 160 and done["TEST"] == done["amp_skips"] == 0 and cfg["test_authorized"] is False
            and start["stage"] == done["stage"] == b["stage"] == "formal"
            and done["arm"] == start["arm"] == b["arm_id"] == policy["arm"] == args.arm
            and policy["task"] == b["execution_id"] == args.task and done["started_at"] == start["started_at"]
            and cfg["seed"] == b["seed"] == done["seed"] == start["seed"] == seed
            and policy["schedule"] == "H200" and policy["workers"] == 5 and cfg["recipe"] == start["recipe"]
            and policy["manifest"] == b["replay_summary_sha256"] and scope.is_sha(policy["manifest"])
            and policy["plan_sha"] == b["plan_sha256"] and (args.arm == "pcss") == bool(policy["plan"])
            == bool(policy["plan_sha"]) and semantic(policy["implementation"]) == b["source_sha256"]
            and semantic(cfg) == b["config_sha256"] and semantic(policy) == b["approval_sha256"] == done["policy_sha256"]
            and all(done[k+"_sha256"] == digest(logs[name])
                    for k,name in (("start","START.json"),("steps","steps.jsonl"),("epochs","epochs.jsonl"))),
            "Incomplete, recovered or unbound formal session")
    scope.verify_clock(logs["steps.jsonl"], False, policy, done)
    scope.verify_clock(logs["epochs.jsonl"], True)
    epochs = [json.loads(line) for line in logs["epochs.jsonl"].splitlines()]
    return base, dict(policy=policy, done=done, epochs=epochs, claim_sha256=plan["claim_sha256"],
                      recovery_sha256=digest(_read(folder/"RECOVERY.json")), receipt_sha256=digest(receipt))


def _mapping(args):
    base = scope.address(args.task, args.arm)[len(scope.ROOT)+1:]
    local = [SESSION+"ATTEMPT.json", SESSION+"FINISHED.json", POOL+"POOL.json"]
    local.extend(POOL+f"p{i}/"+k for i in range(5) for k in ("CPU.log", "SPEC.json", "STREAM.json", "WORKER.json"))
    pairs = {"CLAIM.json":args.task+"/CLAIM.json", **{k:base+"/"+k for k in local},
             **{"supervisor/"+k:"log_"+args.job+"/"+k for k in LOGS}}
    require(len(pairs) == 29, "Side log count")
    for k in pairs:
        allowed(args.name+"/"+args.tag+"/"+k)
    return base, pairs


def receive(args, pairs, base):
    require(os.environ["P6_REMOTE"] == scope.ROOT, "Remote scope")
    paths_arg = shlex.join(pairs.values())
    # Explicit negative checks only. Never enumerate the task, log, CPU or scratch directories.
    absent = [base+"/run/s02", base+"/run/s01/HOLD.json", base+"/HOLD.json", args.task+"/CLOSED_UNRECOVERABLE.json"]
    done = base+"/DONE.json"
    checks = (f'cd {scope.ROOT}; test "$(pwd -P)" = {scope.ROOT}; '
              f'for f in {shlex.join(absent)}; do test ! -e "$f" && test ! -L "$f" || exit 3; done; '
              f'for f in {done} {paths_arg}; do test -f "$f" && test ! -L "$f" && '
              'test "$(readlink -f "$f")" = "$PWD/$f" && test "$(stat -c %h -- "$f")" = 1 || exit 2; done; '
              f'test "$(sha256sum -- {done} | cut -c1-64)" = {args.pin}; test "$(cat log_{args.job}/exit)" = 0; ')
    query = checks+f"stat -c %s -- {paths_arg}; sha256sum -- {paths_arg}"
    before = remote.run(query)
    lines = before.decode("ascii").splitlines()
    n = len(pairs)
    require(len(lines) == 2*n, "Missing source log")
    rows = []
    for (name, path), count, line in zip(pairs.items(), lines[:n], lines[n:], strict=True):
        require(count.isdigit() and 0 < int(count) <= 16*2**20 and scope.is_sha(line[:64])
                and line[64:] == "  "+path, "Remote log identity or size")
        rows.append(dict(member=name, remote=path, bytes=int(count), sha256=line[:64]))
    require(sum(x["bytes"] for x in rows) < 64*2**20, "Excessive side logs")
    payload = remote.run(checks+"tar -cf - -- "+paths_arg)
    bodies = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as tar:
        for row, entry in zip(rows, tar, strict=True):
            require(entry.name == row["remote"] and entry.type == tarfile.REGTYPE and not entry.linkname
                    and not entry.sparse and entry.size == row["bytes"], "Unexpected member")
            with tar.extractfile(entry) as f:
                raw = f.read()
            require(len(raw) == row["bytes"] and digest(raw) == row["sha256"], "Transfer identity")
            bodies[row["member"]] = raw
    require(before == remote.run(query), "Supervisor or logs changed")
    return dict(members=rows), bodies


def _time(stamp):
    t = datetime.fromisoformat(stamp)
    require(t.tzinfo is not None, "Unzoned session timestamp")
    return t.timestamp()


def _readers(bodies, policy, pool):
    cfg = policy["config"]
    modules = policy["implementation"]["modules"]
    stream = modules["scripts/pcss_phase6b/replay_s/stream.py"]
    prefetch = modules["scripts/pcss_phase6b/engine/prefetch.py"]
    budget = 6144*2**20//5
    spec = dict(arm=policy["arm"], seed=cfg["seed"], recipe=cfg["recipe"], manifest=policy["manifest"],
                root=policy["root"], plan=policy["plan"], plan_sha=policy["plan_sha"], probe=False,
                mode="strict" if policy["arm"] == "pcss" else "native", stream=stream)
    receipts = []
    for i in range(5):
        prefix = POOL+f"p{i}/"
        source, work, flow = (bodies[prefix+k+".json"] for k in ("SPEC","WORKER","STREAM"))
        history = [[e,21,21] for e in range(i,200,5)]
        require(json.loads(source) == spec and json.loads(work) == dict(spec_sha256=digest(source),
                history=history, guard=GUARDS) and json.loads(flow) == dict(spec_sha256=digest(source),
                worker_sha256=digest(work), history=history, stream=stream), "Producer receipt or clock mismatch")
        receipts.append(digest(flow))
        log = bodies[prefix+"CPU.log"].decode("utf8")
        events = [line for line in log.splitlines() if line.startswith("TRAIN_SCOPE_EVENTS ")]
        require(len(events) == 1 and "TRAIN_SCOPE_REJECTION" not in log and "Traceback (most recent call last)" not in log,
                "Missing or rejected guard")
        marker = re.fullmatch(r"TRAIN_SCOPE_EVENTS (\{[^{}]{1,512}\}) rejections 0", events[0])
        require(marker and ast.literal_eval(marker[1]) == GUARDS, "Guard counters differ")
    history = pool["history"]
    require(pool == dict(arm=spec["arm"], seed=cfg["seed"], recipe=cfg["recipe"], manifest=spec["manifest"],
                         plan_sha=spec["plan_sha"], workers=5, last_epoch=200, per_reader_tensor_bytes=budget,
                         stream_sha256=stream, prefetch_sha256=prefetch, receipts=receipts, cancelled=False,
                         history=history) and len(history) == 200, "Pool closure mismatch")
    for i, row in enumerate(history):
        peak = row["peak_reserved_bytes"]
        require(256*2**20 <= peak <= budget and row == dict(epoch=i+1, reader=i%5, received=21,
                consumed=21, peak_reserved_bytes=peak), "Missing, cancelled or excess TRAIN packets")
    return max(row["peak_reserved_bytes"] for row in history)


def audit(args, data, facts):
    policy, done = facts["policy"], facts["done"]
    seed = done["seed"]
    claim = json.loads(data["CLAIM.json"])
    ordinal = int(args.task[1:])
    require(digest(data["CLAIM.json"]) == facts["claim_sha256"] and scope.is_sha(claim["gate"])
            and re.fullmatch(r"smoke[0-9]{2}", claim["trial"])
            and claim["free_bytes"] >= claim["minimum_bytes"] > 10*2**30 and claim["task"] == args.task
            and claim["arm"] == args.arm and claim["seed"] == seed and claim["policy_sha256"] == semantic(policy)
            and claim["formal_ordinal"] == ordinal and claim["remaining"] == 8-ordinal
            and claim["previous"] == [f"T{i:02d}" for i in range(1,ordinal)], "Mismatched formal claim")
    attempt = json.loads(data[SESSION+"ATTEMPT.json"])
    finish = json.loads(data[SESSION+"FINISHED.json"])
    raw_pool = data[POOL+"POOL.json"]
    require(attempt == dict(arm=args.arm, gate=claim["gate"], phase="INIT", resume=None, stage="formal",
                started=attempt["started"], task=args.task) and finish["pool"] == digest(raw_pool)
            and finish["seconds"] == done["seconds_this_session"] and finish["end"]["tag"] == "close"
            and finish["end"]["root_free"] > 8*2**30, "Wrong session or incomplete closure")
    peak = _readers(data, policy, json.loads(raw_pool))
    logs = {name:data["supervisor/"+name].decode("utf8").strip() for name in LOGS}
    times = [_time(s) for s in (logs["start"], attempt["started"], done["started_at"],
                                 finish["end"]["timestamp"], done["finished_at"])]
    require(times == sorted(times) and times[-1] < _time(logs["end"])+1 and logs["exit"] == "0"
            and re.fullmatch(r"[1-9][0-9]*", logs["pid"]), "Supervisor identity, status or clock mismatch")
    lines = logs["job.log"].splitlines()
    terminal = f"COMPLETE formal {args.arm} 4200 {args.pin}"
    admission = f"ADMITTED formal {args.task} {args.arm} {seed} {semantic(policy)} "
    require(lines[-1] == terminal and [k for k in lines if k.startswith("COMPLETE ")] == [terminal]
            and len([k for k in lines if k.startswith("ADMITTED ")]) == 1
            and any(k.startswith(admission) for k in lines) and "TRAIN_SCOPE_REJECTION" not in logs["job.log"],
            "Supervisor task, policy or DONE pin differs")
    credits = [k.split() for k in lines if k.startswith("CREDIT ")]
    require(len(credits) == 200, "Supervisor credit count")
    for row, credit in zip(facts["epochs"], credits, strict=True):
        e = row["epoch"]
        require(credit[:6] == ["CREDIT", args.task, "formal", args.arm, str(e), str(e*21)]
                and len(credit) == 9 and float(credit[6]) == round(row["seconds"], 2)
                and float(credit[7]) == round(row["train_seconds"], 2) and credit[8] == str(row.get("boundary_free"))
                and (e%5 != 0 or row["boundary_free"] > 8*2**30+row["projected_remaining_bytes"]),
                "Supervisor credit, timing or storage reserve drift")
    return dict(status="PASS", task=args.task, arm=args.arm, seed=seed, session="s01", job=args.job,
                done_sha256=args.pin, claim_sha256=facts["claim_sha256"], recovery_sha256=facts["recovery_sha256"],
                archive_receipt_sha256=facts["receipt_sha256"], gate_sha256=claim["gate"],
                policy_sha256=semantic(policy), manifest=policy["manifest"], plan_sha=policy["plan_sha"],
                workers=5, epochs=200, packets=4200, guard_rejections=0, peak_per_reader_bytes=peak)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-root", type=Path, required=True)
    p.add_argument("--recovered-dir", type=Path, required=True)
    for k in ("task", "arm", "pin", "job", "name", "tag", "batch-tag"):
        p.add_argument("--"+k, required=True)
    args = p.parse_args()
    root, facts = inputs(args)
    base, pairs = _mapping(args)
    dest = root/args.name/args.tag
    require(not exists(dest) and dest.resolve() == dest, "A fresh private destination is required")
    if exists(dest.parent):
        guarded(dest.parent, True)
    plan, bodies = receive(args, pairs, base)
    report = audit(args, bodies, facts)
    require(shutil.disk_usage(root).free > 2*sum(len(v) for v in bodies.values()) + 2**26, "Insufficient staging space")
    dest.parent.mkdir(exist_ok=True)
    guarded(dest.parent, True)
    dest.mkdir()
    for name, raw in bodies.items():
        path = dest/name
        path.parent.mkdir(exist_ok=True, parents=True)
        guarded(path.parent, True)
        save_once(path, raw)
    save_once(dest/"INVENTORY.json", encoded(plan))
    save_once(dest/"SHA256SUMS", sums(plan))
    require(all(_read(dest/name) == raw for name,raw in bodies.items())
            and _read(dest/"INVENTORY.json") == encoded(plan) and _read(dest/"SHA256SUMS") == sums(plan),
            "Local side log readback")
    report.update(files=len(bodies), bytes=sum(len(v) for v in bodies.values()),
                  inventory_sha256=digest(encoded(plan)))
    save_once(dest/"RECEIVED.json", encoded(report))
    require(_read(dest/"RECEIVED.json") == encoded(report), "Receipt readback")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
