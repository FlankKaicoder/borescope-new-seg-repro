"""Receive one uninterrupted, completed B05 formal run. Never starts or resumes training."""
import argparse
from datetime import datetime
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import tarfile

import numpy as np

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.p00.archive import (RUN, allowed, digest, encoded, exclusion, exists, guarded,
                                             require, save_once, stable, sums)
from scripts.pcss_phase6b.rotation.scope import ROOT, is_sha
from .inspect_state import inspect, lr_ok, state_check, tree_hash

FORMAL = "b05_distill_formal_01"
GATE = "5f59ae5aa4ea79b2570f14e4a07c60bf5d8b010c10adbc2c84bcc0a9d3652297"
TRAIN = "289848daad87bbb8601251a88305d58dd48f41963f7d6adff0c4777603b14c4e"
COCO = {"nano": "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
        "small": "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4"}
TEACHER = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
STEPS = tuple(range(0, 2001, 100))
LOGS = ("start", "end", "exit", "job.log")
MAIN = ("summary.json", "protocol.json", "gate.sha256", "trace.jsonl", "prefix_final.pt",
        *(f"state_{i:04d}.{ext}" for i in STEPS for ext in ("json", "pt")))
MEMBERS = (*MAIN, *("log/"+item for item in LOGS))
PHASE6A = "exp18/pcss-phase6a-audit-20261213/inputs04/train.json"


def _read(path):
    with stable(path) as (f, _):
        return f.read()


def _source(job, pin):
    require(os.environ["P6_REMOTE"] == ROOT and is_sha(pin) and re.fullmatch(r"b05_[a-z0-9_]+", job),
            "Unexpected job or summary SHA256")
    log = "log_"+job
    paths = [FORMAL+"/"+name for name in MAIN] + [log+"/"+name for name in LOGS]
    args = shlex.join(paths)
    cmd = (f'cd {ROOT}; test "$(pwd -P)" = {ROOT}; '
           f'for f in {args}; do test -f "$f" && test ! -L "$f" && test "$(realpath "$f")" = "$PWD/$f" '
           '&& test "$(stat -c %h -- "$f")" = 1 || exit 2; done; '
           f'test "$(cat {log}/exit)" = 0; test "$(sha256sum {FORMAL}/summary.json | cut -c1-64)" = {pin}; ')
    return cmd, paths


def _inventory(cmd, paths, pin):
    args = shlex.join(paths)
    lines = remote.run(cmd+f"stat -c %s -- {args}; sha256sum -- {args}").decode("ascii").splitlines()
    n = len(MEMBERS)
    require(len(lines) == 2*n, "Unexpected remote inventory")
    records = []
    for name, source, size, check in zip(MEMBERS, paths, lines[:n], lines[n:], strict=True):
        limit = 64 if name.endswith(".pt") else 8
        require(is_sha(check[:64]) and check[64:] == "  "+source and size.isdigit() and 0 < int(size) <= limit*2**20,
                "Unexpected member size or path")
        records.append(dict(member=name, bytes=int(size), sha256=check[:64]))
    require(records[0]["sha256"] == pin, "Summary changed")
    return dict(members=records)


def _collect(out, job, pin):
    cmd, paths = _source(job, pin)
    plan = _inventory(cmd, paths, pin)
    total = sum(r["bytes"] for r in plan["members"])
    fresh = not exists(out)
    if not fresh:
        guarded(out, True)
        require(_read(out/"INVENTORY.json") == encoded(plan), "Retry requires the same frozen inventory")
        if exists(out/"log"):
            guarded(out/"log", True)
    remaining = sum(r["bytes"] for r in plan["members"] if fresh or not exists(out/r["member"]))
    require(shutil.disk_usage(out.parent).free > remaining+total+2**28, "Reserve space for P00 archive and verification")
    if fresh:
        out.mkdir()
    guarded(out, True)
    if not exists(out/"log"):
        (out/"log").mkdir()
    guarded(out/"log", True)
    save_once(out/"INVENTORY.json", encoded(plan))
    save_once(out/"SHA256SUMS", sums(plan))
    # Small blocks, never extract a path supplied by the remote TAR.
    todo = [(path, row) for path, row in zip(paths, plan["members"], strict=True) if not exists(out/row["member"])]
    for i in range(0, len(todo), 3):
        block = todo[i:i+3]
        data = remote.run(cmd+"tar -cf - -- "+shlex.join(path for path, _ in block))
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
            for member, (path, row) in zip(tar, block, strict=True):
                require(member.name == path and member.type == tarfile.REGTYPE and member.size == row["bytes"]
                        and not member.linkname and not member.sparse, "Unexpected TAR member")
                with tar.extractfile(member) as f:
                    content = f.read()
                require(len(content) == row["bytes"] and digest(content) == row["sha256"], "Transfer mismatch")
                save_once(out/row["member"], content)
    require(_inventory(cmd, paths, pin) == plan, "Source changed while receiving")


def _verify_members(out, pin):
    plan = json.loads(_read(out/"INVENTORY.json"))
    require(_read(out/"SHA256SUMS") == sums(plan) and plan["members"][0]["sha256"] == pin,
            "Unexpected inventory")
    guarded(out/"log", True)
    names = {*MAIN, "log", "INVENTORY.json", "SHA256SUMS"}
    require({x.name for x in out.iterdir()} - {"RECEIVED.json"} == names
            and {x.name for x in (out/"log").iterdir()} == set(LOGS), "Unknown or missing local files")
    for name, row in zip(MEMBERS, plan["members"], strict=True):
        require(row["member"] == name and 0 < row["bytes"] <= (64 if name.endswith(".pt") else 8)*2**20,
                "Unknown member")
        raw = _read(out/name)
        require(len(raw) == row["bytes"] and digest(raw) == row["sha256"], "Local digest mismatch")
    return {item["member"]: item for item in plan["members"]}


def _geometry(identity):
    raw = _read(identity)
    require(digest(raw) == TRAIN, "Wrong frozen TRAIN identity")
    rows = json.loads(raw)["sources"]
    require(len(rows) == len({x["a_sha256"] for x in rows}) == 668 and len({x["group_id"] for x in rows}) == 632
            and all(x["split"] == "train" for x in rows), "Wrong TRAIN scope")
    masks = []
    for row in rows:
        w, h = row["source_size"]
        gain = 640 / max(w, h)
        def axis(n):
            extent = round(n*gain)
            start = round((640-extent)/2-.1)
            edge = np.arange(39)*16
            return (edge >= start) & (edge+17 <= start+extent)
        masks.append(axis(h)[:, None] & axis(w)[None, :])
    return np.stack(masks)


def _order():
    rng = np.random.default_rng(42)
    stream = []
    while len(stream) < 64000:
        seq = rng.permutation(668).tolist()
        rest = len(stream)%32
        if rest:
            previous = set(stream[-rest:])
            candidates = iter(j for j in range(32-rest, 668) if seq[j] not in previous)
            for i in range(32-rest):
                if seq[i] in previous:
                    j = next(candidates)
                    seq[i], seq[j] = seq[j], seq[i]
        stream.extend(seq)
    plan = np.asarray(stream[:64000], dtype=np.int64).reshape(2000,32)
    require(all(len(set(row)) == 32 for row in plan) and set(np.bincount(plan.ravel())) == {95,96},
            "Unexpected sample order")
    return plan


def _gate(folder, pin, identity):
    require(is_sha(pin) and re.fullmatch(r"distill_smoke_[a-z0-9_]+", folder.name), "Unexpected smoke evidence")
    raw = _read(folder/"summary.json")
    require(digest(raw) == pin, "Wrong smoke receipt")
    gate = json.loads(raw)
    protocol = gate["protocol"]
    transfer = gate["transfer"]
    require(gate["status"] == "SMOKE_PASS" and gate["resume_exact"] is True and gate["formal_starts"] == 0
            and gate["final_update"] == 3 and transfer["restored_p4_exact"] is True
            and transfer["smoke_excluded"] is True and transfer["retained_other_tensors"] is True,
            "Unqualified smoke receipt")
    root = Path(__file__).resolve().parents[1]
    files = ["distill/run.py","distill/prefix.py","b05/probe.py","b05/probe_backbones.py"]
    code = {Path(f).name:digest(_read(root/f).replace(b"\r\n", b"\n")) for f in files}
    expected = dict(scope="B05_V1_TRAIN", seed=42, n=668, batch=32, updates=2000, warmup=100,
                    learning_rate=.0001, final_learning_rate=1e-6, scheduler="linear_then_cosine", precision="FP32",
                    optimizer="AdamW", betas=[.9,.999], eps=1e-8, wd=.01, offset=7.5, ultralytics="8.4.117",
                    coco=COCO[protocol["arch"]], teacher=TEACHER, train_sha256=TRAIN, code=code)
    require(all(protocol[k] == value for k, value in expected.items()), "Code, scope or optimizer drift")
    order = _order()
    masks = _geometry(identity)
    support = masks.sum((1,2))
    x = protocol["inputs"]
    require(protocol["order"] == tree_hash(order) and x["teacher_frozen"] is True
            and .9999 < x["attention_cosine"] < 1.0001 and x["mask_sha256"] == tree_hash(masks)
            and (x["valid_patch_count"], x["min_per_image"], x["max_per_image"]) ==
            (int(support.sum()), int(support.min()), int(support.max()))
            and all(is_sha(x[k]) for k in ("target_sha256", "images_sha256", "teacher_buffers")),
            "Geometry, attention or TRAIN order mismatch")
    trace = _read(folder/"trace.jsonl")
    require(digest(trace) == gate["trace_sha256"] and len(trace.splitlines()) == 3, "Smoke trace")
    return gate, order, support, [json.loads(r) for r in trace.splitlines()]


def _trace(raw, order, support, smoke):
    rows = [json.loads(r) for r in raw.splitlines()]
    require(raw.endswith(b"\n") and len(rows) == 2000 and rows[:3] == smoke, "Incomplete or different first updates")
    keys = {"update", "batch_sha256", "valid_points", "lr", "loss", "backbone_grad", "projection_grad"}
    for i, (row, batch) in enumerate(zip(rows, order, strict=True), 1):
        require(set(row) == keys and row["update"] == i and row["batch_sha256"] == tree_hash(batch)
                and row["valid_points"] == int(support[batch].sum()) and lr_ok(row["lr"], i)
                and -.0001 <= row["loss"] <= 2.0001
                and all(0 < row[k] < math.inf for k in ("backbone_grad", "projection_grad")),
                "Update, batch, support, gradient or LR mismatch")
    return rows


def _resources(folder, summary, pin, rows):
    def stamp(value):
        t = datetime.fromisoformat(value)
        require(t.tzinfo is not None, "Unzoned timestamp")
        return t.timestamp()

    start, end = (stamp(_read(folder/name).decode("ascii").strip()) for name in ("start","end"))
    lines = _read(folder/"job.log").decode("utf8").splitlines()
    require(_read(folder/"exit").strip() == b"0" and lines[-1] == "FORMAL_COMPLETE "+pin,
            "Supervisor or terminal digest")
    events = [json.loads(line) for line in lines if line.startswith("{")]
    require([v for v in events if "stage" not in v] == rows[19::20], "Every twentieth logged update")
    resources = [v for v in events if "stage" in v]
    times = [stamp(v["utc"]) for v in resources]
    expected = [("start",0), ("teacher_complete",0)] + [("checkpoint",i) for i in STEPS] + [("complete",2000)]
    require([(v["stage"],v["update"]) for v in resources if v["stage"] != "pass_or_timer"] == expected
            and resources[-1] == summary["resources"] and times == sorted(times)
            and start <= times[0] <= times[-1] < end+1 and all(0 < summary[k] < math.inf
            for k in ("setup_seconds","update_loop_seconds","total_seconds"))
            and summary["setup_seconds"]+summary["update_loop_seconds"] <= summary["total_seconds"] <= end-start+1,
            "Missing or inconsistent resource or supervisor clock")
    passes = [v["update"] for v in resources if v["stage"] == "pass_or_timer"]
    require(passes == sorted(set(passes)) and set(passes) <= set(range(1,2001))
            and {i for i in range(1,2001) if i*32//668 != (i-1)*32//668} <= set(passes), "Missing pass telemetry")
    require([v["update"] for v in events] == sorted(v["update"] for v in events), "Out-of-order log")
    for r in resources:
        require(r["root_free"] > 8*2**30 and r["data_free"] >= 0 and r["cuda_free"] >= 0
                and 0 <= r["cuda_allocated"] <= r["cuda_peak"] <= r["reserved_peak"], "Resource invariant")
    for field in ("cuda_peak", "reserved_peak"):
        values = [v[field] for v in resources]
        require(values == sorted(values) and values[-1] > 0, "Peak memory clock")
    return dict(samples=len(resources), min_root_free=min(v["root_free"] for v in resources),
                min_data_free=min(v["data_free"] for v in resources), peak_allocated=resources[-1]["cuda_peak"],
                peak_reserved=resources[-1]["reserved_peak"], supervisor_seconds=end-start)


def _states(out, inventory, protocol, order, summary, gate):
    initial = None
    pins = set()
    for step in STEPS:
        stem = f"state_{step:04d}"
        item = inventory[stem+".pt"]
        obj = inspect(out/(stem+".pt"))
        meta = json.loads(_read(out/(stem+".json")))
        pin = tree_hash(obj)
        require(meta == dict(update=step, file_sha256=item["sha256"], content_sha256=pin, bytes=item["bytes"],
                             identity_sha256=tree_hash(protocol)) and pin not in pins, "Checkpoint receipt differs")
        pins.add(pin)
        prefix = state_check(obj, protocol, order, step, initial)
        if step == 0:
            initial = obj["student"]
    transfer = summary["transfer"]
    source, target = protocol["initial"], tree_hash(prefix)
    require(pin == summary["state_sha256"] and target != source
            and len(prefix) == gate["transfer"]["transferred_keys"]
            and transfer == dict(prefix_sha256=target, source_prefix_sha256=source,
                                 transfer_sha256=inventory["prefix_final.pt"]["sha256"],
                                 transferred_keys=len(prefix), retained_other_tensors=True,
                                 restored_p4_exact=True, smoke_excluded=False), "Final state or transfer")
    packed = inspect(out/"prefix_final.pt")
    values = packed.pop("state_dict")
    require(tree_hash(values) == target and set(values) == set(prefix) and packed == dict(
            format="B05_P4_v1", scope="FINAL", arch=protocol["arch"], seed=42, updates=2000,
            prefix_sha256=target, source_prefix_sha256=source, coco_sha256=protocol["coco"],
            teacher_sha256=TEACHER), "Transfer scope or tensor mismatch")


def verify(out, pin, job, gate_pin, gate_data):
    gate, order, support, smoke = gate_data
    inventory = _verify_members(out, pin)
    doc = json.loads(_read(out/"summary.json"))
    protocol = doc["protocol"]
    require(doc["status"] == "FORMAL_COMPLETE" and doc["formal_identifier"] == FORMAL
            and doc["formal_starts"] == 1 and doc["reexecuted_smoke_updates"] == doc["start_update"] == 0
            and doc["resume_exact"] is True and doc["resumed_sha256"] is None and doc["final_update"] == 2000
            and _read(out/"gate.sha256") == (gate_pin+"\n").encode() and doc["gate_sha256"] == gate_pin
            and protocol == gate["protocol"] == json.loads(_read(out/"protocol.json"))
            and doc["trace_sha256"] == inventory["trace.jsonl"]["sha256"], "Incomplete, resumed or unbound run")
    rows = _trace(_read(out/"trace.jsonl"), order, support, smoke)
    resource = _resources(out/"log", doc, pin, rows)
    _states(out, inventory, protocol, order, doc, gate)
    require(_verify_members(out, pin) == inventory, "Local artifact changed during inspection")
    report = dict(status="PASS", stage="B05_FORMAL_COMPLETE", arch=protocol["arch"], seed=42,
                  summary_sha256=pin, gate_sha256=gate_pin, trace_sha256=doc["trace_sha256"],
                  final_state_sha256=doc["state_sha256"], transfer_sha256=doc["transfer"]["transfer_sha256"],
                  steps=len(rows), exposures=64000, unique_train_images=668, first_three_updates_reproduced=True,
                  batch=32, checkpoints=len(STEPS), zip_crc_count=len(STEPS)+1, transfer_scope="model.0..6",
                  transferred_keys=doc["transfer"]["transferred_keys"], smoke_resume_exact=True,
                  formal_resume_attempted=False, windows_model_execution=False, resources=resource,
                  files=len(inventory), bytes=sum(r["bytes"] for r in inventory.values()),
                  setup_seconds=doc["setup_seconds"], update_loop_seconds=doc["update_loop_seconds"],
                  total_seconds=doc["total_seconds"])
    receipt = dict(report, job=job, inventory_sha256=digest(_read(out/"INVENTORY.json")))
    return receipt, report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index-root", type=Path, required=True)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--job", required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--smoke-tag", default="distill_smoke_01")
    cli.add_argument("--gate-sha", default=GATE)
    cli.add_argument("--offline", action="store_true", help="Verify an existing receipt with no network calls")
    args = cli.parse_args()
    root = args.index_root
    base = root/RUN/"b05"
    guarded(base, True)
    require(re.fullmatch(r"distill_formal_[a-z0-9_]+", args.tag) and is_sha(args.pin)
            and re.fullmatch(r"distill_smoke_[a-z0-9_]+", args.smoke_tag)
            and re.fullmatch(r"b05_[a-z0-9_]+", args.job), "Unexpected output, job or pin")
    allowed("b05/"+args.tag)
    allowed("b05/"+args.smoke_tag)
    out = base/args.tag
    public = args.public.absolute()
    require(not exists(public) and not public.is_relative_to(root)
            and not any(exclusion(k) == "protected" for k in public.parts), "Fresh separate public directory required")
    guarded(public.parent, True)
    gate = _gate(base/args.smoke_tag, args.gate_sha, root/PHASE6A)
    if args.offline:
        guarded(out, True)
        require(exists(out/"RECEIVED.json"), "Offline mode requires a closed local receipt")
    else:
        _collect(out, args.job, args.pin)
    receipt, report = verify(out, args.pin, args.job, args.gate_sha, gate)
    save_once(out/"RECEIVED.json", encoded(receipt))
    public.mkdir()
    save_once(public/"verification.json", encoded(report))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
