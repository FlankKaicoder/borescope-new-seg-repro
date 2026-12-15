"""Meter a single approved upstream stage and collect it. No resume, replacement claim or cleanup."""

import argparse
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import time

from scripts.pcss_phase6b.p00.archive import (BATCHES, COMMITTED, INVENTORY, PACKAGE, RECEIPT, digest,
                                             encoded, exists, guarded, load_bytes, require, save_once)
from tools.exp18.common import digest as semantic, sha256
from .. import runner as core
from ..a03 import identity
from ..d02 import plan, volume
from ..preflight import HERE, OUT, P7, PY
from ..storage import pre, scope
from . import collect, review

DECISION = "278e18215d7664bcba0cc8c9a44d4d91abbf46e9fd602a2cbdadc7b7990d3fd3"
STORE = "src_store03"
TAGS = {"B03P":"src_kd02", "D02AP":"src_d0202", "D02NP":"src_d0202", "D02":"src_d0202"}
FORMAL = {"B03P":4000, "D02AP":6400, "D02NP":9000}
LIMITS = dict(l1=600, smoke=900, probe=900)
GIB = 2**30


def private():
    root = Path(os.environ["P7_ARCH"])
    require(root.is_absolute() and root == root.parent.parent/collect.local_archive.RUN, "Archive root")
    guarded(root, True)
    return root


def manifest(tag):
    folder = private()/"logs/deploy02"/tag
    raw = load_bytes(folder/"source.tgz")
    require(digest(raw)==core.SOURCES[tag], "Archived deployment changed")
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as tar:
        body = tar.extractfile("SOURCE.SHA256").read()
    require(body == load_bytes(folder/"SOURCE.SHA256"), "Deployment checksum mismatch")
    return digest(body)


def sources(task):
    root = private()
    require(core.budget()["sha256"] == scope.PIN == core.account.PIN and set(FORMAL) == set(pre.TASKS),
            "Unexpected budget")
    for tag in (TAGS[task], STORE):
        manifest(tag)
    docs = HERE/"docs"
    refs = [docs/(name+".md") for name in ("PROJECT_STATE","DECISION_LOG","HISTORICAL_METHODS")]
    methods = ("B03_PROTOCOL","B03_DIAG") if task=="B03P" else (
        "A03_PROTOCOL","A03_SPATIAL","A01_PROTOCOL","A01_RESULT","D02_PROTOCOL")
    refs += [docs/"pcss_phase7"/(k+".md") for k in ("EXECUTION","HANDOFF","UPSTREAM_AUDIT",*methods)]
    require(all(load_bytes(f).decode("utf-8-sig").strip() for f in refs), "Missing operating protocol")
    if task == "B03P":
        raw = load_bytes(root/"b03/diag01/DONE.json")
        doc, public = json.loads(raw), core.read(OUT/"b03/diag01/DECISION.json")
        require(digest(raw) == DECISION == public["proof"] and doc["status"] == "PASS_DIAGNOSTIC"
                and doc["task"] == task and doc["decision"] == public["decision"]
                and doc["decision"]["selected"] == 560 and doc["updates"] == doc["VAL"] == doc["TEST"] == 0,
                "B03P teacher decision")
    else:
        schedule = core.read(OUT/"d02/schedule01.json")
        meta = core.read(OUT/"d02/metadata01.json")
        require(schedule["status"] == "PASS_Q1_SCHEDULE" and meta["status"] == "PASS_D02_METADATA"
                and schedule["metadata"] == meta["positions"] and meta["positions"]["schedule"] == plan.PIN
                and meta["positions"]["qualification"] == identity.PIN == digest(load_bytes(root/"a03/QUALIFICATION.json"))
                and meta["independent_match"] and (meta["A"],meta["potential_N"]) == (63640,9844)
                and schedule["initial"] == plan.INITIAL and schedule["weights"] == plan.WEIGHTS, "Q1 admission")


@dataclass(frozen=True)
class Job:
    task: str
    stage: str
    number: int = 1
    only: str | None = None

    def __post_init__(self):
        require(self.task in TAGS and type(self.number) is int and 1 <= self.number <= 99 and
                ((self.task == "D02" and self.stage == "probe" and self.only in (None,*plan.TASKS))
                 or (self.task in FORMAL and self.stage in ("l1","smoke","formal") and self.only is None)),
                "Not a Phase 7 upstream operation")

    @property
    def num(self):
        return f"{self.number:02d}"

    @property
    def trial(self):
        return "smoke"+self.num

    @property
    def tag(self):
        return TAGS[self.task]

    @property
    def limit(self):
        return FORMAL[self.task] if self.stage == "formal" else LIMITS[self.stage]

    @property
    def name(self):
        if self.stage == "probe":
            return "d02_probe_"+self.num
        return self.task.lower()+"_"+self.stage+("01" if self.stage == "formal" else self.num)

    @property
    def target(self):
        if self.stage == "probe":
            return self.name
        folder = {"l1":"l1_"+self.num, "smoke":self.trial, "formal":"formal"}[self.stage]
        return self.task+"/"+folder

    @property
    def result(self):
        if self.stage in ("l1","smoke"):
            return collect.gate_files(self.task,self.stage,self.number,self.trial)
        return OUT/self.task.lower()/("formal01" if self.stage=="formal" else "probe"+self.num)/"AUDIT.json"

    @property
    def module(self):
        return "d02.probe" if self.stage=="probe" else "kd.run" if self.task=="B03P" else "d02.run"

    def collection(self, pin):
        args = [self.task,self.stage,self.name,pin,"--number","01","--source",STORE]
        if self.stage != "probe":
            args += ["--l1",str(self.number),"--trial",self.trial]
        return args


def command(j, first=None, smoke=None, trained=None):
    if j.stage == "probe":
        argv = ["--out", P7+"/"+j.target]
        tasks = (j.only,) if j.only else plan.TASKS
        require(set(trained) == set(tasks), "Probe inputs")
        for task in tasks:
            argv += ["--a" if task=="D02AP" else "--n",trained[task]["source"]]
    else:
        kd = j.task=="B03P"
        argv = [j.stage,"--trial",j.trial]
        if kd:
            argv += ["--decision",P7+"/b03_diag_01/DONE.json","--decision-sha",DECISION,"--l1",str(j.number)]
        else:
            argv += ["--task",j.task,"--commit",core.COMMIT]
        if j.stage != "l1":
            argv += ["--l1-sha" if kd else "--l1",first["source"]]
        if j.stage == "formal":
            require(smoke["decision"] == first["source"] and smoke["gate"] == smoke["source"], "Mixed gates")
            argv += ["--gate",smoke["source"]]
    cmd = [PY,"-u","-B","-m","scripts.pcss_phase7."+j.module,*argv]
    collect.command(collect.parse(j.collection("0"*64)),cmd)
    return cmd


def validate_report(report, task, stage, receipts):
    status = dict(l1="PASS_L1", smoke="PASS_SMOKE", formal="PASS_UPSTREAM_ARCHIVE", probe="PASS_D02_TRAIN_AUDIT")
    lease = report["lease"]
    require(report["task"] == task and report["stage"] == stage and report["status"] == status[stage]
            and report["budget"] == scope.PIN and report["seed"] == 42 and report["VAL"] == report["TEST"] == 0
            and report["formal_updates"] == (2000 if stage=="formal" else 0) and scope.is_sha(report["source"])
            and lease["bundle"] == core.SOURCES[TAGS[task]] and lease["seed"] == "42"
            and lease["status"] == "PASS" and lease["exit"] == 0 and receipts.get(lease["job"]) == lease,
            "Unverified previous job")


def gate(j, receipts, previous=None):
    report = core.read(j.result)
    validate_report(report,j.task,j.stage,receipts)
    require(report["lease"]["job"] == j.name and report["lease"]["limit"] == j.limit, "Wrong gate attempt")
    part = "b03p" if j.task=="B03P" else "d02-"+j.task[-2:].lower()
    rel = part+"/"+j.target.split("/")[1]
    base = private()
    dest = base/BATCHES/rel.replace("/","-").replace("_","-")
    record = report["archive"]
    checked = load_bytes(dest/RECEIPT)
    index = core.read(dest/COMMITTED)
    inventory = load_bytes(dest/INVENTORY)
    require(digest(checked) == record["receipt_sha256"] == index["verified_receipt_sha256"]
            and index["status"] == "PUBLISHED" and digest(inventory) == json.loads(checked)["plan_sha256"]
            and (dest/PACKAGE).relative_to(base).as_posix() == record["package"]
            and guarded(dest/PACKAGE).st_size == record["bytes"]
            and record["sha256"] == sha256(dest/PACKAGE) == json.loads(checked)["sha256"], "Gate archive")
    refs = {m["member"]:m for m in json.loads(inventory)["members"]}
    a = collect.parse(j.collection(report["source"]))
    a.lease, a.export = report["lease"], report.get("prefix")
    first = previous if j.stage=="smoke" else None
    cmd = command(j,first)
    collect.command(a,cmd)
    log = "logs/upstream/log_"+j.name+"/log_"+j.name+"/BEGIN.json"
    raw = load_bytes(base/log)
    require(digest(raw) == refs[log]["sha256"] == report["lease"]["begin"] and json.loads(raw)["command"] == cmd,
            "Gate supervised command")
    _, names = collect.roster(a)
    rows = [dict(refs[rel+"/"+k],relative=k) for k in names]
    root = base/rel
    for row in rows:
        if row["relative"].endswith(".pt"):
            path = root/row["relative"]
            require(guarded(path).st_size == row["bytes"] and sha256(path) == row["sha256"], "Changed Smoke weight")
    r = review.Restored(j.task,root,rows)
    p, file = r.doc("POLICY.json"), "L1.json" if j.stage=="l1" else "DONE.json"
    doc = r.doc(file)
    review.check_receipt(a,doc,p)
    check = review.kd_gate if j.task=="B03P" else review.d02_gate
    fields = check(a,r,p,doc,first)
    require(report["source"] == r.pin(file) and report["policy"] == semantic(p)
            and all(report[k]==v for k,v in fields.items()), "Changed gate summary")
    if first:
        require(report["decision"] == first["source"] == p["l1_sha256" if j.task=="B03P" else "l1"]
                and report["gate"] == report["source"] and report["replayed"] == 1
                and report["disposable_steps"] == 3, "Smoke not tied to L1")
    return report


def trained_arm(task, receipts):
    report = core.read(Job(task,"formal").result)
    validate_report(report,task,"formal",receipts)
    spec,r,terminal,archive = collect.evidence(private(),task,"01",report["source"])
    doc = r.doc(terminal+"/DONE.json")
    claim = r.doc("CLAIM.json")
    prefix = spec["protection"]["prefix"]
    program = r.doc(terminal+"/POLICY.json")
    require(report["archive"] == archive and report["claim"] == spec["claim_sha256"]
            and report["prefix"] == r.pin(prefix) == doc["prefix"] and doc["task"] == task == claim["task"]
            and claim["gate"] == report["gate"] == r.pin(spec["trial"]+"/DONE.json")
            and claim["policy_sha256"] == report["policy"] == doc["policy"] == semantic(program)
            and claim["budget"] == scope.PIN and claim["assignment"] == pre.TASKS[task]
            and program["implementation"]["bundle"] == core.SOURCES[TAGS[task]]
            and report["decision"] == r.pin(f"l1_{spec['l1']:02d}/L1.json")
            and doc["status"] == "PASS_D02" and doc["formal_updates"] == doc["effective_updates"] == 2000
            and doc["lease"] == report["lease"]["begin"] and doc["population"] == plan.PIN
            and doc["population_actual"] == report["population"] and doc["identity"] == report["identity"]
            and doc["normal_used"] == (9844 if task=="D02NP" else 0) and doc["classes"] == plan.TOTAL,
            "Incomplete D02 pretraining")
    return report


def inputs(j, receipts):
    pins = {}
    if j.stage=="probe":
        arms = {t:trained_arm(t,receipts) for t in ((j.only,) if j.only else plan.TASKS)}
        require(len({(r["population"],r["identity"]) for r in arms.values()}) == 1,"Different Q1 or initial state")
        for t,r in arms.items():
            pins[t+"/formal/DONE.json"] = r["source"]
            pins[t+"/formal/prefix_final.pt"] = r["prefix"]
            pins[t+"/CLAIM.json"] = r["claim"]
        return command(j,trained=arms),pins,None
    if j.task=="B03P":
        pins["b03_diag_01/DONE.json"] = DECISION
    else:
        pins["a03_input/QUALIFICATION.json"] = identity.PIN
    first = smoke = None
    if j.stage in ("smoke","formal"):
        first = gate(Job(j.task,"l1",j.number),receipts)
        pins[f"{j.task}/l1_{j.num}/L1.json"] = first["source"]
    if j.stage=="formal":
        smoke = gate(Job(j.task,"smoke",j.number),receipts,first)
        pins[f"{j.task}/{j.trial}/DONE.json"] = smoke["source"]
        pins[f"{j.task}/{j.trial}/smoke_prefix_only.pt"] = smoke["prefix"]
    return command(j,first,smoke),pins,smoke


def capacity(j, smoke):
    if j.stage=="formal":
        size = smoke["checkpoint_bytes"]
        require(type(size) is int and size > 0, "Missing state size")
        if j.task=="B03P":
            system,data = 9*GIB+24*(size+volume.MiB),GIB
        else:
            system,data = volume.SYSTEM_MIN,volume.DATA_MIN+22*volume.allowance(size)
        require(smoke["system_required"] == system and smoke.get("data_required",data) == data, "Wrong Smoke capacity")
    elif j.stage=="smoke" and j.task in plan.TASKS:
        system,data = volume.SYSTEM_MIN,volume.DATA_MIN+4*34*volume.MiB
    else:
        system,data = 9*GIB+(128*volume.MiB if j.stage=="smoke" else 0),GIB
    return dict(system_required=system,data_required=data)


def clock(j, used):
    require(type(used) is int and used >= 0 and used+(j.limit+30)*10**9 <= 162000*10**9,
            "Supervision reservation")


def begin(j, cmd, raw, receipts, used):
    require(raw,"Missing BEGIN after dispatch. Do not launch again")
    b = json.loads(raw)
    recorded = receipts.get(j.name)
    spent = recorded["total_ns"]-recorded["elapsed_ns"] if recorded else used
    require(b["job"] == j.name and b["command"] == cmd and b["source"] == core.SOURCES[j.tag]
            and b["budget"] == scope.PIN and b["seed"] == "42" and b["limit_s"] == j.limit
            and b["used_ns"] == spent and type(b["utc_ns"]) is int and b["utc_ns"] > 0
            and (not recorded or recorded["begin"] == digest(raw)), "Cannot attach to another execution")
    clock(j,spent)


def read_begin(j):
    home = P7+"/log_"+j.name
    return core.remote(f"""set -eu
test ! -L {home}
if test -e {home}; then
  cd {home}
  test "$(pwd -P)" = {home}
  test -f BEGIN.json
  test ! -L BEGIN.json
  test -s BEGIN.json
  cat BEGIN.json
fi""")


def precheck(j,pins,smoke,used):
    clock(j,used)
    windows = 2*GIB if j.stage == "formal" else 512*volume.MiB
    require(shutil.disk_usage(private()).free >= windows, "Windows archive space")
    if (j.task in plan.TASKS and j.stage=="formal") or j.stage=="probe":
        require(Path(os.environ["P6_ARCH"]) == private().parent/"pcss-phase6-final-20261214", "Metadata location")
        guarded(private().parent/"pcss-phase6-final-20261214/b04/a0_seed42_01/plan",True)
    # core.precheck is scoped to downstream paths. Retain its independent disk and closed-lease checks.
    need = capacity(j,smoke)
    checks = ["set -eu",f"cd {P7}",f'test "$(pwd -P)" = {P7}',
              'gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)', 'test -z "$gpu"']
    for tag in (j.tag,STORE):
        checks.append(f'test "$(readlink -f {tag})" = {P7}/{tag}')
        pins[tag+"/source.tgz"] = core.SOURCES[tag]
        pins[tag+"/SOURCE.SHA256"] = manifest(tag)
    for name,pin in pins.items():
        require(scope.is_sha(pin) and re.fullmatch("[A-Za-z0-9_./]+",name)
                and all(p not in ("",".","..") for p in name.split("/")),"Admission source")
        checks.extend([f'test "$(readlink -f {name})" = {P7}/{name}',f'test -f {name}',
                       f'test "$(sha256sum {name} | cut -c1-64)" = {pin}'])
    absent = [j.target,"log_"+j.name]
    if j.stage!="probe":
        absent += [j.task+"/CLAIM.json",j.task+"/formal",j.task+"/TRANSFER.json"]
        checks.append(f'if test -e {j.task}; then test "$(readlink -f {j.task})" = {P7}/{j.task}; fi')
    if j.task in plan.TASKS and j.stage in ("smoke","formal"):
        absent.append(volume.DATA+"/"+j.target)
        checks.append(f'test "$(stat -c %d .)" != "$(stat -c %d {volume.MOUNT})"')
    for name in absent:
        checks.append(f"test ! -e {name}; test ! -L {name}")
    checks.extend([f'(cd {tag} && sha256sum --quiet -c SOURCE.SHA256)' for tag in (j.tag,STORE)])
    checks.extend(['df -B1 --output=avail . /root/autodl-tmp | tail -2',
                   'for i in log_*/BEGIN.json; do d=${i%/*}; test -f "$d/END.json"; '
                   'test ! -L "$d/END.json"; sha256sum "$d/END.json"; done'])
    lines = core.remote("\n".join(checks)).decode().splitlines()
    rows,current = core.latest()
    validate_capacity(need,lines,rows,used,current)
    print("READY",j.name,"free",*map(int,lines[:2]),"spent_s",used/1e9,flush=True)


def validate_capacity(need,lines,rows,used,current):
    require(len(lines)==2+len(rows) and used==current and used==sum(row["elapsed_ns"] for row in rows),
            "Unreconciled supervision")
    free,data = map(int,lines[:2])
    require(need["system_required"] <= free and need["data_required"] <= data, "Upstream capacity")
    require(sorted(lines[2:]) == sorted(r["receipt"]+"  log_"+r["job"]+"/END.json" for r in rows),
            "Awaiting unsynchronized supervision receipts")


def dispatch(j, cmd, pins, smoke, receipts, used):
    folder = private()/"logs/upstream_dispatch"
    folder.mkdir(exist_ok=True)
    guarded(folder,True)
    intent, proof = folder/(j.name+".json"),folder/(j.name+".begin")
    raw = read_begin(j)
    record = dict(job=j.name,source=core.SOURCES[j.tag],budget=scope.PIN,seed="42",command=cmd,limit_s=j.limit)
    if exists(intent):
        require(core.read(intent) == record and raw, "An earlier launch may have reached the host. No retry")
    if not raw:
        require(j.name not in receipts and not exists(j.result) and not exists(proof), "Job already recorded")
        if j.stage=="formal":
            no_prior_charge(j,receipts)
            require(not exists(private()/BATCHES/(j.task.lower()+"-formal01"))
                    and not exists(private()/j.task/"input01"),"Existing formal archive or recovery")
        precheck(j,pins,smoke,used)
        # Exclusive open is the single decision to launch. Never retry this write or launch on exceptions.
        with intent.open("xb") as f:
            f.write(encoded(record))
            f.flush()
            os.fsync(f.fileno())
        core.launch(j.tag,j.name,42,j.limit,j.module,cmd[5:])
        time.sleep(5)
        raw = read_begin(j)
    begin(j,cmd,raw,receipts,used)
    save_once(proof,raw)
    return digest(raw)


def collect_closed(j, token, last):
    lease = core.record_job(j.name)
    require(last["job"] == lease["job"] == j.name and last["begin"] == lease["begin"] == token
            and last["status"] == lease["status"] == "PASS" and last["exit"] == lease["exit"] == 0
            and last["total_ns"] == lease["total_ns"] and last["elapsed_ns"] == lease["elapsed_ns"]
            and lease["bundle"] == core.SOURCES[j.tag] and lease["limit"] == j.limit,
            "Job not successful or unbound, already charged")
    file = "L1.json" if j.stage=="l1" else "DONE.json"
    target = P7+"/"+j.target+"/"+file
    pin = core.remote(f'set -eu; test "$(readlink -f {target})" = {target}; sha256sum {target}').decode().split()[0]
    require(scope.is_sha(pin),"Missing terminal SHA")
    collect.main(j.collection(pin))
    report = core.read(j.result)
    validate_report(report,j.task,j.stage,{j.name:lease})
    require(report["source"] == pin, "Result is from another lease")
    print("SEALED",j.name,pin,j.result.relative_to(OUT).as_posix(),flush=True)


def call(j):
    sources(j.task)
    jobs,used = core.latest()
    receipts = {r["job"]:r for r in jobs}
    cmd,pins,smoke = inputs(j,receipts)
    token = dispatch(j,cmd,pins,smoke,receipts,used)
    last = core.follow.follow(j.name,j.limit+120)
    collect_closed(j,token,last)



def check_history(j, argv):
    require(len(argv) >= 5 and argv[0] == PY, "Invalid prior BEGIN")
    if argv[4] != "scripts.pcss_phase7."+j.module:
        return
    stages = [k for k in argv[5:] if k in ("l1","smoke","formal","resume")]
    require(len(stages)==1,"Unrecognized upstream operation")
    if stages[0] in ("l1","smoke"):
        return
    if j.task == "B03P":
        raise ValueError("Earlier KD launch or continuation")
    selected = [k.split("=",1)[1] for k in argv[5:] if k.startswith("--task=")]
    selected.extend(argv[i+1] for i,k in enumerate(argv[:-1]) if k=="--task")
    require(len(selected)==1 and selected[0] in plan.TASKS and selected[0] != j.task,
            "Earlier or unrecognized D02 launch")


def no_prior_charge(j, receipts):
    """Catch an earlier attempt under a different job ID even if the server no longer has its CLAIM."""
    root = private()/"logs"
    seen = set()
    for batch in root.iterdir():
        if not re.fullmatch("batch[0-9]{3}",batch.name):
            continue
        guarded(batch,True)
        require(exists(batch/"SHA256SUMS") and exists(OUT/"resources"/(batch.name+".csv"))
                and exists(private()/BATCHES/("logs-"+batch.name)/COMMITTED), "Pending accounting")
        for folder in batch.iterdir():
            if not re.fullmatch("log_[a-z][a-z0-9_]{1,44}",folder.name):
                continue
            name = folder.name[4:]
            raw = load_bytes(folder/"BEGIN.json")
            require(name not in seen and name in receipts and receipts[name]["begin"] == digest(raw),
                    "Missing prior job identity")
            check_history(j,json.loads(raw)["command"])
            seen.add(name)
    require(seen==set(receipts),"Unreconciled prior operations")


def selfcheck():
    """Offline fault injection. All network, launches, publications and receipt getters are replaced."""
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import sys

    def reject(fn,*args):
        try:
            fn(*args)
        except (ValueError,RuntimeError,FileExistsError):
            return
        raise AssertionError("Unexpected admission")
    me = sys.modules[__name__]
    pin = "a"*64
    first = dict(source=pin)
    smoke = dict(gate="b"*64,source="b"*64,decision=pin)
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        (root/"logs").mkdir()
        stack.enter_context(patch.object(me,"private",return_value=root))
        stack.enter_context(patch.object(me,"OUT",root/"results"))
        stack.enter_context(patch.object(collect,"OUT",root/"results"))
        launch = stack.enter_context(patch.object(core,"launch",side_effect=RuntimeError("Ambiguous SSH")))
        network = stack.enter_context(patch.object(core,"remote",side_effect=AssertionError("Forbidden network")))
        stack.enter_context(patch.object(core.follow,"follow",side_effect=AssertionError("No live jobs")))
        publish = stack.enter_context(patch.object(collect,"main",side_effect=AssertionError("No publication")))
        for task in FORMAL:
            j = Job(task,"formal")
            for stage in ("l1","smoke","formal"):
                op = Job(task,stage)
                cmd = command(op,first,smoke)
                require(cmd[5] == stage and cmd[4].endswith("."+op.module), "Command routing")
                require(collect.parse(op.collection(pin)).number=="01","Wrong archive slot")
            require(Job(task,"formal",2).name == j.name and Job(task,"formal",2).target==j.target,
                    "Replacing a gate must not replace a formal slot")
            reject(command,j,first,dict(smoke,decision="c"*64))
            reject(check_history,j,cmd)
            reject(check_history,j,cmd[:5]+["resume"]+cmd[6:])
            reject(check_history,j,cmd[:5]+cmd[6:]+["formal"])
            check_history(j,command(Job(task,"smoke"),first))
            info = dict(job=j.name,source=core.SOURCES[j.tag],seed="42",limit_s=j.limit,budget=scope.PIN,
                        command=cmd,used_ns=10,utc_ns=100)
            begin(j,cmd,encoded(info),{},10)
            for key,bad in (("job","wrong"),("budget","0"*64),("limit_s",1),("source",pin),("seed","142"),
                            ("used_ns",13),("command",cmd[:-1]+[pin]),("command",["python"]+cmd[1:])):
                reject(begin,j,cmd,encoded(dict(info,**{key:bad})),{},10)
            reject(begin,j,cmd,encoded(info),{j.name:dict(total_ns=20,elapsed_ns=10,begin=pin)},20)
            clock(j,(162000-j.limit-30)*10**9)
            reject(clock,j,(162000-j.limit-30)*10**9+1)
            size = 32*volume.MiB
            sys_need = 9*GIB+24*(size+volume.MiB) if task=="B03P" else volume.SYSTEM_MIN
            data_need = GIB if task=="B03P" else GIB+22*volume.allowance(size)
            manifest = dict(checkpoint_bytes=size,system_required=sys_need,data_required=data_need)
            need = capacity(j,manifest)
            reject(capacity,j,dict(manifest,system_required=0))
            rows = [dict(job="a1",receipt=pin,elapsed_ns=10)]
            lines = [str(sys_need),str(data_need),pin+"  log_a1/END.json"]
            validate_capacity(need,lines,rows,10,10)
            for i,sub in enumerate((str(sys_need-1),str(data_need-1),pin+"  log_a2/END.json")):
                reject(validate_capacity,need,lines[:i]+[sub]+lines[i+1:],rows,10,10)
            reject(validate_capacity,need,lines,rows,10,11)
            reject(validate_capacity,need,lines[:2],rows,10,10)
        j = Job("D02NP","formal")
        cmd = command(j,first,smoke)
        with patch.object(me,"read_begin",return_value=b"") as lookup,patch.object(me,"precheck") as checks:
            reject(dispatch,j,cmd,{},smoke,{j.name:{}},10)
            reject(dispatch,j,cmd,{},smoke,{"other":{}},10)
            require(launch.call_count==0, "Unreconciled lease launched")
            reject(dispatch,j,cmd,{},smoke,{},10)
            reject(dispatch,j,cmd,{},smoke,{},10)
            require(launch.call_count == checks.call_count == 1, "Ambiguous launch duplicated")
            lookup.return_value = encoded(info)
            token = dispatch(j,cmd,{},smoke,{},10)
            require(token==digest(encoded(info)) and launch.call_count==1, "Existing BEGIN relaunched")
            reject(dispatch,Job(j.task,"formal",2),command(Job(j.task,"formal",2),first,smoke),{},smoke,{},10)
            lookup.return_value = encoded(dict(info,utc_ns=101))
            reject(dispatch,j,cmd,{},smoke,{},10)
            require(launch.call_count==1,"Paid job was replaced")
        failure = dict(job=j.name,begin=token,status="HOLD",exit=1)
        with patch.object(core,"record_job",return_value=failure) as record:
            reject(collect_closed,j,token,failure)
            record.assert_called_once_with(j.name)
        with patch.object(me,"trained_arm",side_effect=[dict(source=pin,prefix=pin,claim=pin,population=pin,
            identity=pin),dict(source=pin,prefix=pin,claim=pin,population="c"*64,identity=pin)]):
            reject(inputs,Job("D02","probe"),{})
        reject(Job,"D02NP","probe")
        reject(Job,"D02","formal")
        reject(Job,"B03P","formal",1,"D02AP")
        reject(Job,"D02AP","resume")
        command(Job("D02","probe"),trained={task:first for task in plan.TASKS})
        command(Job("D02","probe",2,"D02NP"),trained={"D02NP":first})
        network.assert_not_called()
        publish.assert_not_called()
    print("PASS synthetic admission, billing, command and reattachment checks")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task",choices=(*TAGS,"selfcheck"))
    cli.add_argument("stage",nargs="?",choices=("l1","smoke","gates","formal","probe"))
    cli.add_argument("--number",type=int,default=1,help="L1/Smoke or probe attempt only, formal always 01")
    cli.add_argument("--only",choices=plan.TASKS,help="Single upstream for D02 probe only")
    args = cli.parse_args(argv)
    if args.task=="selfcheck":
        require(args.stage is None and args.number==1 and args.only is None,"Standalone offline check")
        return selfcheck()
    for stage in (("l1","smoke") if args.stage=="gates" else (args.stage,)):
        call(Job(args.task,stage,args.number,args.only))


if __name__=="__main__":
    main()
