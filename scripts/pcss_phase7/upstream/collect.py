"""Collect only already closed Phase 7 upstream jobs. No launch, GPU lease, release or registry operation."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import zipfile

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.p00 import archive as arc
from scripts.pcss_phase6b.p00.archive import digest, encoded, guarded, load_bytes, require, save_once
from tools.exp18.common import digest as semantic, sha256
from .. import account, follow, local_archive
from ..d02 import audit, plan as d02, volume
from ..preflight import OUT, P7, PY
from ..receive import receive
from ..storage import client, member, pre, scope
from . import review


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=(*pre.TASKS, "D02"))
    cli.add_argument("stage", choices=("l1", "smoke", "formal", "probe"))
    cli.add_argument("job")
    cli.add_argument("pin", help="L1.json for l1, terminal DONE.json for other stages")
    cli.add_argument("--trial", default="smoke01")
    cli.add_argument("--l1", default=1, type=int)
    cli.add_argument("--number", default="01", help="Formal archive number for formal and probe")
    cli.add_argument("--source", default="src_store03", help="Already published storage source")
    a = cli.parse_args(argv)
    require(scope.is_sha(a.pin) and re.fullmatch("[a-z][a-z0-9_]{1,44}", a.job)
            and "test" not in a.job and re.fullmatch("src_store[0-9]{2}", a.source)
            and re.fullmatch("[0-9]{2}", a.number) and a.number != "00"
            and (a.task == "D02") == (a.stage == "probe"), "Unsupported upstream identity")
    if a.task == "D02":
        require(a.trial == "smoke01" and a.l1 == 1, "Probe uses formal receipts, no trial argument")
    else:
        a.probe = pre.identity(a.task, a.trial, a.l1)
    return a


def command(a, argv):
    """Bind the supervised interpreter, module, operation, task, attempts and authorization pins."""
    is_kd = a.task == "B03P"
    is_probe = a.stage == "probe"
    module = "d02.probe" if is_probe else "kd.run" if is_kd else "d02.run"
    require(argv[:5] == [PY, "-u", "-B", "-m", "scripts.pcss_phase7."+module], "Wrong module")
    step = "probe" if is_probe else argv[5]
    require(step == a.stage or (a.stage == "formal" and step == "resume"), "Wrong operation")
    tail = argv[5 if is_probe else 6:]
    keys = tail[::2]
    require(len(tail) == 2*len(set(keys)) and all(k.startswith("--") for k in keys), "Invalid arguments")
    args = dict(zip(keys, tail[1::2], strict=True))
    if is_probe:
        path = args["--out"]
        require(set(args) <= {"--out", "--a", "--n"} and re.fullmatch(P7+"/d02_probe_[0-9]{2}", path)
                and path[-2:] != "00", "Probe location")
        tasks = {task: args[key] for task, key in zip(d02.TASKS, ("--a", "--n"), strict=True) if key in args}
        require(tasks and all(scope.is_sha(v) for v in tasks.values()), "No pinned D02 upstream")
        a.folder, a.tasks = path.split("/")[-1], tasks
    elif is_kd:
        require(set(args) <= {"--decision", "--decision-sha", "--trial", "--l1", "--l1-sha", "--gate",
                              "--resume", "--resume-sha"} and args.get("--trial", "smoke01") == a.trial
                and int(args.get("--l1", "1")) == a.l1 and args["--decision"] == P7+"/b03_diag_01/DONE.json"
                and scope.is_sha(args["--decision-sha"]) and (step == "resume") == ("--resume" in args)
                and (step == "resume") == ("--resume-sha" in args), "KD authorization")
    else:
        require(set(args) <= {"--task", "--trial", "--commit", "--l1", "--gate", "--resume-pin"}
                and args["--task"] == a.task and args["--trial"] == a.trial
                and re.fullmatch("[0-9a-f]{40}", args["--commit"])
                and (step == "resume") == ("--resume-pin" in args), "D02 authorization")
    if not is_probe:
        for field, required in (("--l1-sha" if is_kd else "--l1", step != "l1"),
                                ("--gate", a.stage == "formal"), ("--resume-sha" if is_kd else "--resume-pin",
                                                                 step == "resume")):
            require((field in args) == required and (not required or scope.is_sha(args[field])), "Bad admission pin")
    a.command, a.operation = args, step


def lease(a):
    end = follow.query(a.job)
    require(end and end["status"] == "PASS" and end["exit"] == 0, "Need a closed PASS job")
    folder = "log_"+a.job
    a.log = "logs/upstream/"+folder
    account.bundle([folder+"/"+k for k in account.LOGS], a.private/a.log)
    home = a.private/a.log/folder
    summary = account.summarize(home)
    require(json.loads(load_bytes(home/"END.json")) == end and summary["seed"] == "42"
            and scope.is_sha(summary["bundle"]) and summary["total_ns"] <= 162000*10**9, "Lease drift")
    command(a, json.loads(load_bytes(home/"BEGIN.json"))["command"])
    if a.stage == "probe":
        expected = f"PASS_D02_READOUT {sorted(a.tasks)} "+a.pin
    elif a.task == "B03P":
        expected = {"l1": "PASS_L1", "smoke": "SMOKE_PASS", "formal": "FORMAL_COMPLETE"}[a.stage]+" "+a.pin
        if a.stage != "l1":
            expected += r" ([0-9a-f]{64})"
    else:
        expected = ("PASS_L1" if a.stage == "l1" else "PASS_D02")+f" {a.task} {a.operation} "+a.pin
    lines = load_bytes(home/"job.log").decode(errors="replace").splitlines()
    if a.task == "B03P" and a.stage != "l1":
        pins = [m[1] for line in lines if (m := re.fullmatch(expected, line))]
        require(len(pins) == 1, "Missing final KD export")
        a.export = pins[0]
    else:
        require(lines.count(expected) == 1, "Job output does not match receipt")
    a.lease = summary


def roster(a):
    kd = a.task == "B03P"
    session = "formal" if kd else "s01"
    execution = dict(last=session, owners=[session]*len(pre.POINTS))
    if not kd:
        execution.update(pools=[session], progress=[session])
    names, _ = pre.roster(a.task, a.trial, a.l1, execution)
    folder = a.probe if a.stage == "l1" else a.trial
    return folder, [n.removeprefix(folder+"/") for n in names if n.startswith(folder+"/")]


def data_states(a, root, names):
    """Only the three D02 Smoke states live on the data volume. All names are derived locally."""
    require(a.task in d02.TASKS and a.stage == "smoke"
            and names == [f"s01/U{n:04d}.pt" for n in volume.SMOKE], "Unexpected data member")
    sums = {}
    for name in names:
        ck = json.loads(load_bytes(root/"checkpoints"/(Path(name).stem+".json")))
        h, length = ck["sha256"], ck["bytes"]
        require(ck["file"] == name and scope.is_sha(h) and 0 < length <= 34*volume.MiB, "State identity")
        path = volume.physical(a.task, a.trial+"/"+name)
        shadow = P7+"/"+a.task+"/"+a.trial+"/"+name
        check = (f'test ! -e {shadow}; test ! -L {shadow}; test -f {path}; '
                 f'test "$(readlink -f {path})" = {path}; test "$(stat -c %h:%s {path})" = 1:{length}; '
                 f'test "$(stat -c %d {path})" = "$(stat -c %d {volume.MOUNT})"; '
                 f'test "$(stat -c %d {path})" != "$(stat -c %d {P7})"; '
                 f'test "$(sha256sum {path} | cut -c1-64)" = {h}; ')
        dest = root/name
        guarded(dest.parent, True)
        if not arc.exists(dest):
            raw = remote.run(check+f"cat {path}; "+check)
            require(len(raw) == length and digest(raw) == h, "State changed in transit")
            save_once(dest, raw)
        require(not remote.run(check) and guarded(dest).st_size == length and digest(load_bytes(dest)) == h,
                "Data state readback")
        sums[name] = h
    save_once(root/"STATES_SHA256SUMS", "".join(f"{h}  {k}\n" for k,h in sums.items()).encode())
    return sums


def fetch_gate(a):
    folder, files = roster(a)
    part = a.task.lower() if a.task == "B03P" else "d02-"+a.task[-2:].lower()
    a.rel = part+"/"+folder
    a.location = folder
    root = a.private/a.rel
    data = [k for k in files if a.task != "B03P" and k.endswith(".pt") and k.startswith("s01/")]
    refs = receive(a.task+"/"+folder, root, [f for f in files if f not in data],
                   "L1.json" if a.stage == "l1" else "DONE.json", a.pin)
    if data:
        refs.update(data_states(a, root, data))
    require(set(refs) == set(files), "Incomplete upstream gate")
    for name in files:
        if name.endswith(".pt"):
            with zipfile.ZipFile(root/name) as z:
                require(not z.testzip() and pre.pt_zip(z, a.task, folder+"/"+name) > 0, "PT container")
    return root, refs


def seal(a, rel, refs):
    tag = rel.replace("/", "-").replace("_", "-")
    files = [rel+"/"+n for n in refs]+([rel+"/SHA256SUMS"] if rel != a.log else [])
    if a.task in d02.TASKS and a.stage == "smoke":
        files.append(rel+"/STATES_SHA256SUMS")
    files += [a.log+"/SHA256SUMS"]+[a.log+"/log_"+a.job+"/"+k for k in account.LOGS]
    local_archive.seal(tag, files)
    dest = a.private/arc.BATCHES/tag
    inventory = json.loads(load_bytes(dest/arc.INVENTORY))
    checked = load_bytes(dest/arc.RECEIPT)
    pins = {r["member"]: r["sha256"] for r in inventory["members"]}
    require(set(pins) == set(files) and all(pins[rel+"/"+k] == v for k,v in refs.items())
            and pins[a.log+"/log_"+a.job+"/END.json"] == a.lease["receipt"], "Changed publication")
    return dict(package=(dest/arc.PACKAGE).relative_to(a.private).as_posix(), receipt_sha256=digest(checked),
                members=len(pins), sha256=json.loads(checked)["sha256"], bytes=json.loads(checked)["archive_bytes"])


def gate_files(task, stage, l1, trial):
    num = f"{l1:02d}" if stage == "l1" else trial[-2:]
    return OUT/task.lower()/f"{stage}_{num}.json"


def prior_gate(a, stage):
    f = gate_files(a.task, stage, a.l1, a.trial)
    obj = json.loads(load_bytes(f))
    flag = ("--l1-sha" if a.task == "B03P" else "--l1") if stage == "l1" else "--gate"
    require(obj["task"] == a.task and obj["status"] == "PASS_"+stage.upper() and obj["formal_updates"] == 0
            and obj["source"] == a.command[flag] and obj["lease"]["bundle"] == a.lease["bundle"]
            and obj["stage"] == stage and obj["seed"] == 42, "Unmatched prior gate")
    return obj


def gate(a):
    l1 = a.stage == "l1"
    previous = None if l1 else prior_gate(a, "l1")
    root, refs = fetch_gate(a)
    rows = [dict(relative=k, sha256=v, bytes=guarded(root/k).st_size) for k,v in refs.items()]
    r = review.Restored(a.task, root, rows)
    p = r.doc("POLICY.json")
    doc = r.doc("L1.json" if l1 else "DONE.json")
    review.check_receipt(a, doc, p)
    if previous:
        require(p["l1_sha256" if a.task == "B03P" else "l1"] == previous["source"], "Policy L1 binding")
    verify = review.kd_gate if a.task == "B03P" else review.d02_gate
    result = verify(a, r, p, doc, previous)
    result.update(status="PASS_"+a.stage.upper(), policy=semantic(p), source=a.pin,
                  decision=previous["source"] if previous else None, formal_updates=0, archive=seal(a,a.rel,refs),
                  gate=a.pin if not l1 else None)
    return gate_files(a.task, a.stage, a.l1, a.trial), result, {}


def population(private):
    path = Path(os.environ["P6_ARCH"])
    require(path.is_absolute() and path == private.parent/"pcss-phase6-final-20261214", "Phase 6 archive")
    strict = path/"b04/a0_seed42_01/plan"
    guarded(strict,True)
    qual = private/"a03/QUALIFICATION.json"
    guarded(qual)
    out = audit.population(strict, qual)
    require(out[-1]["positions"] == json.loads(load_bytes(OUT/"d02/metadata01.json"))["positions"],
            "Frozen population changed")
    return out


def evidence(private, task, num, pin):
    dest = private/arc.BATCHES/(task.lower()+"-formal"+num)
    plan = json.loads(load_bytes(dest/member.PLAN))
    names = pre.expected(plan,task,"pre")
    terminal = plan["execution"]["last"] if task == "B03P" else "formal"
    raw = load_bytes(dest/member.RECEIPT)
    checked = json.loads(raw)
    require(checked["status"] == "VERIFIED" and checked["schema"] == pre.SCHEMA and checked["stage"] == "pre"
            and checked["remote_inventory_sha256"] == digest(encoded(plan))
            and checked["member_count"] == len(names) and checked["checkpoint_pt_members"] == (24 if task=="B03P" else 26)
            and plan["protection"]["release_allowed"] is False, "Incomplete archive or release not locked")
    root = private/task/("input"+num)
    r = review.Restored(task, root, plan["members"])
    require(r.pin(terminal+"/DONE.json") == pin, "Terminal DONE mismatch")
    seal = dict(receipt_sha256=digest(raw), sha256=checked["sha256"], bytes=checked["archive_bytes"],
                package=(dest/member.ARCHIVE).relative_to(private).as_posix(), members=len(names),
                inventory=checked["remote_inventory_sha256"], states=checked["checkpoint_pt_members"],
                index=digest(load_bytes(dest/arc.COMMITTED)), release_allowed=False)
    return plan, r, terminal, seal


def formal(a):
    first, smoke = prior_gate(a, "l1"), prior_gate(a, "smoke")
    require(first["source"] == smoke["decision"] and smoke["gate"] == smoke["source"], "Unpaired admission")
    args = SimpleNamespace(task=a.task, trial=a.trial, l1=a.l1, source=a.source, number=a.number, action="archive")
    report = client.execute(args)
    plan, r, terminal, archive = evidence(a.private, a.task, a.number, a.pin)
    require(plan["l1"] == a.l1 and plan["trial"] == a.trial and report["receipt_sha256"] == archive["receipt_sha256"]
            and report["restored"] == archive["members"]-archive["states"] and report["sha256"] == archive["sha256"],
            "Unexpected restoration")
    doc, p = r.doc(terminal+"/DONE.json"), r.doc(terminal+"/POLICY.json")
    review.check_receipt(a, doc, p)
    claim = r.doc("CLAIM.json")
    require(claim["task"] == a.task and claim["arm"] == "pre" and claim["assignment"] == pre.TASKS[a.task]
            and claim["budget"] == scope.PIN and claim["trial"] == a.trial
            and claim["gate"] == smoke["gate"] == r.pin(a.trial+"/DONE.json")
            and claim["policy_sha256"] == semantic(p) == smoke["policy"] and p == r.doc(a.trial+"/POLICY.json")
            and r.pin(a.probe+"/L1.json") == first["source"] and r.pin("CLAIM.json") == plan["claim_sha256"]
            and claim["free_bytes"] >= claim["minimum_bytes"], "Formal authorization")
    execution = plan["execution"]
    if a.task == "B03P":
        result, windows = review.kd_formal(a,r,execution,claim,p,doc)
    else:
        result, windows = review.d02_formal(a,r,execution,claim,p,doc,smoke,population(a.private))
    require(result["prefix"] == r.pin(plan["protection"]["prefix"]) and len(windows) == 20, "Formal transfer")
    result.update(status="PASS_UPSTREAM_ARCHIVE", source=a.pin, policy=semantic(p), formal_updates=2000,
                  decision=first["source"], gate=smoke["gate"], claim=plan["claim_sha256"], archive=archive,
                  terminal=terminal+"/DONE.json", transfer=plan["protection"]["prefix"], checkpoints=21,
                  sessions=len(pre.folders(a.task, execution["last"])), restored=report["restored"],
                  log_archive=seal(a, a.log, {}))
    return OUT/a.task.lower()/("formal"+a.number)/"AUDIT.json", result, {"windows": windows}


class Upstream:
    """Resolve the logical paths in d02.audit without symlinks, copying or overwriting an arm."""

    def __init__(self, a):
        self.paths = {}
        for task, pin in a.tasks.items():
            raw = load_bytes(OUT/task.lower()/("formal"+a.number)/"AUDIT.json")
            report = json.loads(raw)
            require(report["status"] == "PASS_UPSTREAM_ARCHIVE" and report["source"] == pin
                    and report["task"] == task and report["formal_updates"] == 2000, "Missing upstream result")
            _, r, _, archive = evidence(a.private, task, a.number, pin)
            require(archive == report["archive"] and r.pin("formal/prefix_final.pt") == report["prefix"],
                    "Changed upstream archive")
            self.paths[task] = r.root

    def __truediv__(self, task):
        return self.paths[task]


def probe(a):
    upstream = Upstream(a)
    files = ["DONE.json","private_split.csv","private_coverage.csv"]
    for k in ("COCO","T02_E000",*a.tasks):
        files.extend([k+".json","private_"+k+".csv"])
    rel = "d02/probe"+a.folder[-2:]
    home = a.private/rel
    refs = receive(a.folder, home, files, "DONE.json", a.pin)
    doc = json.loads(load_bytes(home/"DONE.json"))
    here = Path(__file__).resolve().parents[1]
    teacher = doc["teacher"]
    require(doc["completed"] == a.tasks and doc["seed"] == 42 and doc["lease"] == a.lease["begin"]
            and doc["source"] == sha256(here/"d02/probe.py") and doc["readout"] == sha256(here/"a01/probe.py")
            and teacher["valid_patch_count"] == 731991 and teacher["teacher_buffers"] == review.BUFFER
            and teacher["images_sha256"] == review.IMAGES and teacher["target_sha256"] == review.TARGET,
            "Single-A diagnostic implementation or lease")
    result, tables = audit.readouts(home, a.pin, upstream, population(a.private))
    require(result["analyses"] == 8*(len(a.tasks)+2) and len(tables["paired"]) == result["pairs"]*8*6
            and all(scope.is_sha(s["state"]) and all(-1 <= s[k] <= 1 for k in
                    ("held_cosine","held_group_cosine","all_cosine")) for s in tables["states"]), "Readout coverage")
    result.update(upstream_updates=result.pop("updates"), formal_updates=0, split="TRAIN",
                  peak_allocated=doc["peak_allocated"], peak_reserved=doc["peak_reserved"],
                  archive=seal(a,rel,refs), audit_source=sha256(Path(audit.__file__)))
    return OUT/rel/"AUDIT.json", result, tables


def public(raw):
    require(not re.search(rb"(?i)(?:[a-z]:[\\/]|\\\\|/root/|/home/|/mnt/|private_|(?:inf|nan)(?:,|\n|$))",
                         raw), "Private path or invalid value")
    return raw


def publish(path, result, tables):
    require(path.is_relative_to(OUT) and path.resolve() == path, "Publication location")
    material = {}
    for k, rows in tables.items():
        require(k in {"upstream","windows","states","probes","subsets","paired"} and rows, "Unknown table")
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        material[k+".csv"] = public(buf.getvalue().encode())
    result["tables"] = {k:digest(v) for k,v in material.items()}
    json.dumps(result, allow_nan=False)
    raw = public(encoded(result))
    path.parent.mkdir(parents=True, exist_ok=True)
    guarded(path.parent, True)
    if arc.exists(path):
        require(load_bytes(path) == raw, "Conflicting public result")
    for name, content in material.items():
        save_once(path.parent/name, content)
        require(load_bytes(path.parent/name) == content, "CSV readback")
    save_once(path, raw)
    require(load_bytes(path) == raw, "Audit readback")
    print("VERIFIED", path.relative_to(OUT).as_posix(), digest(raw), flush=True)


def main(argv=None):
    a = parse(argv)
    a.private = Path(os.environ["P7_ARCH"])
    require(a.private.is_absolute() and a.private == a.private.parent.parent/local_archive.RUN, "P7 archive root")
    guarded(a.private, True)
    lease(a)
    handler = {"l1": gate, "smoke": gate, "formal": formal, "probe": probe}[a.stage]
    path, result, tables = handler(a)
    result.update(task=a.task, stage=a.stage, lease=a.lease, seed=42, VAL=0, TEST=0,
                  budget=scope.PIN, collector=sha256(Path(__file__)), reviewer=sha256(Path(review.__file__)))
    publish(path, result, tables)
