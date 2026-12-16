"""Windows coordinator for one approved X downstream arm, with separate gate and formal commands.

Never relaunch a job after an ambiguous SSH reply. Reattach to its immutable BEGIN receipt or
return to the operator. No independent restart, deletion, conditional trial or AP selection.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import re
import time
import uuid
from types import SimpleNamespace

from scripts.pcss_phase6b.p00.archive import digest,encoded,exists,load_bytes,require,save_once
from . import account,follow,gates,gate_record
from .architectures import dual
from .preflight import HERE,OUT,PLAN,P7,budget
from .publish import PY,launch,remote
from .receive import SLOTS
from .replication import slots

COMMIT="d091e5378e5a953b07927f3a10115fd671d82639"
# First immutable releases after A01, A02 and the physical route change.
SOURCES={
    "src_final02":"bb8e834267d415e535a0cd506ef1785b2a321743ba9a74eb91f04c5da86eca1c",
    "src_store07":"fad43108f794b6f699cae71dfdff5b639b5d3b2f1c9baeb602f4f2f4d6c7ce81",
    "src_store05":"701860f629fb015aee0d0de43aad06d7cbfdc6027b6f84c3c301bfb381e117a4",
    "src_repair01":"4b3c93104fbc0ec0347cad0753dbe5c285b2578b52b651fe4286732ea41d5ab9",
    "src_r0101":"458e36cabc60329e4a8f3ebf4531a774462ad607e70af60be99962fa1a57ca38",
    "src_r0201":"ee21976e00c26b685af725a19d047103567e91c18bb7607ea9632016025d03ea",
    "src_store04":"e2627e622115dc89b82ae9fbcb9365bc62dfa914df6aec4d22fb4e46912fd86c",
    "src_p202":"641fd48af99e9098f48d83aa7130bbbbdb2bf8e39e66463546f4784adadbf456",
    "src_arch03":"899b791d645dc7f9672ea5cb5f58015da66290195f40729f88993786ef0325e2",
    "src_s02":"6eb9909d38b3cf7e61bce007aeae8256bd6be2cb84a64e1834a5031dea2b3575",
    "src_pair02":"e90bf0a332150564eedefdfe574f55159b3c764dcd6ad0a7667fd583c303c42f",
    "src_kd02":"d8df40513a95092febdc15f304587bc6f2eb54470052accd043c1ac1a7eea3ad",
    "src_d0202":"9356f4fdf372e6cb03a41c7197c873d265f6ef6ad04afe28f70fa72388612af1",
    "src_store03":"9ff98abca39d57552ae1168658392ffa6572d82cfcb6c5c46b552462f2c86513"}
MODULES={
    "src_final02":("R03","R04","F01","F02","F03","F04"),
    "src_r0101":("R01",),"src_r0201":("R02",),
    "src_arch03":("B04",),"src_p202":("B05",),"src_s02":("S01","S02","S03","S04"),
    "src_pair02":("D01","D03"),"src_kd02":("B03",),"src_d0202":("D02A","D02N")}
RELEASES={"src_p202":("deploy06","f1317c70744261bee1cb75f796d43d50904f37d7"),
          "src_arch03":("deploy03","516dda5d0f228988548dd74f45873f6696965c23")}
RELEASES.update({t:("deploy04","0c01d169cd922b2ac87ec50a18e273b0ab2dc4c2") for t in ("src_r0101","src_r0201","src_store04")})
RELEASES.update({t:("deploy07","c5088b2729aea93d615e3df90dab3d0192422f2e") for t in ("src_repair01","src_store05")})
RELEASES.update({t:("deploy09","b3838ba55a0fc7bb70a078961cf8c18b6667adc3") for t in ("src_final02","src_store07")})
TAGS={task:tag for tag,tasks in MODULES.items() for task in tasks}
LIMITS={
    "R03":(540,780,8200),"R04":(540,780,8200),
    **{t:(500,810,3600) for t in ("F01","F02","F03","F04")},
    "R01":(600,1100,9700),"R02":(550,900,8200),
    "B04":(1100,2300,31500),"B05":(1300,2400,32200),"D01":(1400,1200,11000),
    "D03":(850,1500,18000), "B03":(540,780,8200),"D02A":(540,780,8200),"D02N":(540,780,8200),
    **{t:(500,810,3600) for t in MODULES["src_s02"]}}
RESEARCH={**{t:["POOL_02","D02_PROTOCOL","D02A_RESULT","D02N_RESULT","REPLICATION_EVAL"]
             for t in ("R03","R04")},
          **{t:["POOL_02","S_PROTOCOL","A02_CAL","S02_RESULT","S04_RESULT","B02_RESULT","R01_RESULT"]
             for t in ("F01","F02","F03","F04")},
          "R01":["POOL_01","OFFICIAL142","B02_RESULT","REPLICATION_EVAL"],
          "R02":["POOL_01","BRIDGE","B02_RESULT","REPLICATION_EVAL"],
          "B04":["B04_SMALL","ARCH_COST","B01_RESULT"],"B05":["B05_P2","ARCH_COST","B01_RESULT","B04_RECOVERY01"],
          "D01":["D01_PROTOCOL","A02_HISTORY","A03_Q2","A03_SPATIAL"],
          "D03":["D03_PROTOCOL","A03_Q2","A03_SPATIAL"],"B03":["B03_PROTOCOL","B03_DIAG"],
          "D02A":["D02_PROTOCOL","A03_SPATIAL"],"D02N":["D02_PROTOCOL","A03_SPATIAL"],
          **{t:["S_PROTOCOL","A02_CAL","A01_RESULT"] for t in MODULES["src_s02"]}}


def read(path):
    return json.loads(load_bytes(path))


def local(task):
    return OUT/task.lower()


def storage_tag(task):
    if task in MODULES["src_final02"]:
        return "src_store07"
    if task=="B04":
        return "src_store05"
    return "src_store04" if task in slots.SLOTS else "src_store03"


def sources(task):
    tag=TAGS[task]
    private=Path(os.environ["P7_ARCH"])
    if task in slots.SLOTS:
        slots.verify_evidence(task)
    for k in (tag,storage_tag(task)):
        require(digest(load_bytes(private/"logs"/RELEASES.get(k,("deploy02",COMMIT))[0]/k/"source.tgz"))==SOURCES[k],"Unarchived bundle")
    require(task in SLOTS and (dual.enabled(task) or task in slots.SYSTEM_ONLY) and budget()["sha256"]==account.PIN,"Unknown slot")
    docs=HERE/"docs"
    refs=[docs/(name+".md") for name in ["PROJECT_STATE","DECISION_LOG","HISTORICAL_METHODS"]]
    refs.extend(docs/"pcss_phase7"/(name+".md") for name in ("EXECUTION","HANDOFF",*RESEARCH[task]))
    require(all(load_bytes(p).decode("utf-8-sig").strip() for p in refs),"Missing protocol")
    if task.startswith(("S","F")):
        require(read(OUT/"a02/calibration01/S_GATE.json")["lambda"]==1.1145641293988857,"Unbound S gate")
    if task=="D01":
        from .paired.window_review import validate
        validate(read(OUT/"a02/history01/D01_REVIEW.json"))
    if task=="D03":
        from .paired.receipts import d03
        d03(read(private/"d03/cal01/GATE.json"))
    if task in ("B03","D02A","D02N"):
        require(exists(OUT/(task.lower()+"p")/"formal01/AUDIT.json"),"Upstream closure required")
    return tag


def latest():
    base=Path(os.environ["P7_ARCH"])/"logs"
    rows=account.report(base)
    return rows,rows[-1]["total_ns"] if rows else 0


def record_job(job):
    from scripts.pcss_phase6b.p00.archive import BATCHES,COMMITTED
    root=Path(os.environ["P7_ARCH"])
    folders=sorted(p for p in (root/"logs").iterdir() if re.fullmatch(r"batch[0-9]{3}",p.name))
    require([p.name for p in folders]==[f"batch{i:03d}" for i in range(1,len(folders)+1)],"Missing batch")
    found=[p for p in folders if exists(p/("log_"+job))]
    require(len(found)<=1,"Duplicate log folder")
    batch=found[0].name if found else f"batch{len(folders)+1:03d}"
    for p in folders:
        if not all(exists(f) for f in (p/"SHA256SUMS", OUT/"resources"/(p.name+".csv"),
                                      root/BATCHES/("logs-"+p.name)/COMMITTED)):
            require(p.name==batch and p==folders[-1] and
                    [n.name for n in p.iterdir() if n.name.startswith("log_")]==["log_"+job],
                    "Resolve the interrupted accounting publication first")
            found=[]
    if not found:
        account.collect(batch,[job])
    records=[r for r in latest()[0] if r["job"]==job]
    require(len(records)==1,"Missing supervision receipt")
    return records[0]


def remote_gate(task):
    path=None
    if task.startswith(("S","F")):
        path=OUT/"a02/calibration01/S_GATE.json"
    elif task=="D01":
        path=OUT/"a02/history01/D01_REVIEW.json"
    elif task=="D03":
        path=Path(os.environ["P7_ARCH"])/"d03/cal01/GATE.json"
    if path is not None:
        target=P7+"/"+("D03_GATE.json" if task=="D03" else path.name)
        data=remote(f'set -eu; test "$(readlink -f {target})" = {target}; sha256sum {target}')
        require(data.decode().split()[0]==digest(load_bytes(path)),"Deployment decision differs")


def precheck(task,stage,job,target,tag,limit,gate=None):
    require(re.fullmatch("[a-z0-9_]+",job) and stage in ("l1","smoke","formal") and
            task in TAGS and tag==TAGS[task] and re.fullmatch(task+"/[a-z0-9_]+(?:/[a-z0-9_]+)?",target),
            "Bound operation only")
    remote_gate(task)
    data_check=""
    if stage!="l1" and dual.enabled(task):
        with dual.for_task(task):
            vol=dual.DATA+"/"+target.split("/")[1]
            data_check=(f"test ! -L {dual.DATA} && test ! -e {vol} && test ! -L {vol} || exit 1")
    raw=remote(f"""set -eu
cd {P7}
test ! -e {task}/CLAIM.json
test ! -e {task}/formal
test ! -e {target}
test ! -L {target}
{data_check}
test ! -e log_{job}
test ! -L log_{job}
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
sha256sum {tag}/source.tgz
df -B1 --output=avail . /root/autodl-tmp|tail -2
for i in log_*/BEGIN.json; do test -f "${{i%/*}}/END.json";sha256sum "${{i%/*}}/END.json";done""").decode().splitlines()
    require(raw[0].split()[0]==SOURCES[tag],"Deployment changed")
    free,data=map(int,raw[1:3])
    jobs,used=latest()
    require(sorted(r.split()[0] for r in raw[3:])==sorted(r["receipt"] for r in jobs),
            "Awaiting unsynchronized leases")
    require(used+(limit+30)*10**9<=162000*10**9,"Supervision time remaining")
    if gate:
        require(gate["system_required"]<=free and gate["data_required"]<=data,"Insufficient capacity")
    elif stage=="smoke" and dual.enabled(task):
        with dual.for_task(task):
            dual._capacity(free,data,32*dual.MiB,184316623 if task=="B04" else 64*dual.MiB,2,smoke=True)
    else:
        require(free>9*2**30 and data>2**30,"Headroom for disposable check")
    print("READY",task,stage,"free",free,data,"spent_s",used/1e9,flush=True)


def arch_cost(task,number,publish):
    from .architectures.estimate import build
    report=build(Path(os.environ["P7_ARCH"]),task,number)
    identity=encoded(report)
    prefix=f"cost_{number:02d}"
    for n in range(1,100):
        name=prefix+("" if n==1 else f"_{n:02d}")+".json"
        path=local(task)/name
        if exists(path):
            if load_bytes(path)!=identity:
                continue
        else:
            require(publish,"Recalculate and record the revised estimate before formal launch")
            save_once(path,identity)
        print("COST",name,report["formal"]["projected_h"],report["two_seed_three_arm"]["six_formal_h"],
              report["accounting"]["headroom_h_by_cost"],flush=True)
        return report
    raise ValueError("Estimate revision limit")


def verify_f50(task,trial,pin):
    """Use the published TRAIN gate, smoke prefix and the full matched control before claiming treatment."""
    from tools.exp18.common import digest as identity
    from .paired import arm_audit as audit
    from .stages.inputs import PREFIX,REPLAY
    gate_path=OUT/"a02/calibration01/S_GATE.json"
    gate=read(gate_path)
    require(identity(gate)==audit.S_GATE,"Calibration changed")
    home=Path(os.environ["P7_ARCH"])
    def check(slot,folder,stamp,n):
        spec=SLOTS[slot]
        seed=spec["seed"]
        done=read(folder/"DONE.json")
        policy=read(folder/"POLICY.json")
        cfg=policy["config"]
        start=read(folder/"START.json")
        raw=load_bytes(folder/"steps.jsonl")
        rows=[json.loads(s) for s in raw.splitlines()]
        require(stamp==digest(load_bytes(folder/"DONE.json")) and done["steps_sha256"]==digest(raw)
                and done["start_sha256"]==digest(load_bytes(folder/"START.json"))
                and done["stage"]==("formal" if n==1050 else "smoke")
                and done["policy_sha256"]==identity(policy)==start["bindings"]["approval_sha256"]
                and done["status"]=="TRAIN_COMPLETE" and done["TEST"]==done["amp_skips"]==0
                and cfg["seed"]==done["seed"]==seed and done["effective_updates"]==len(rows)==n
                and policy["manifest"]==REPLAY[seed][0] and cfg["recipe"]=="A0"
                and cfg["prefix"]==dict(PREFIX,path=Path(PREFIX["path"]).as_posix())
                and cfg["p7_task"]==policy["task"]==slot and spec==policy["assignment"]
                and policy["native_sha256"]==audit.stage.SUPPLY[seed][1050],"Unverified stage evidence")
        a=SimpleNamespace(task=slot,seed=seed,n=50,rows=rows,policy=policy,start=start,cfg=cfg,done=done)
        audit.verify_s(a,gate_path,gate)
        return a
    candidate=check(task,home/task/trial/SLOTS[task]["arm"],pin,105)
    if task in audit.CONTROL:
        other=audit.CONTROL[task]
        result=read(local(other)/"formal01/RESULT.json")
        ledger=read(local(other)/"aux01/AUDIT.json")
        require(result["status"]=="COMPLETE" and result["task"]==ledger["task"]==other and
                ledger["status"]=="PASS_AUX_LEDGER","Control ledger missing")
        control=check(other,home/other/"input01",result["done"],1050)
        control.rows=control.rows[:105]
        audit.verify_pair(control,candidate,gate_path,gate)
    print("PASS_F50_PRECLAIM",task,trial,flush=True)


def compare(task,pin,home,private):
    from .a04.contrast import execute
    destination=home/"contrast01"
    source=destination
    if not exists(destination):
        source=home/("contrast_stage_"+uuid.uuid4().hex)
        execute(task,None,source,private,2)
    contrast=read(source/"CONTRAST.json")
    require(contrast["task"]==task and contrast["status"]=="PASS_CONTRAST" and
            contrast["sources"][task]["done"]==pin and contrast["split"]=="VAL" and contrast["TEST"]==0 and
            set(contrast["tables"])=={"metrics","summary","operating","paired","changes"} and
            all(digest(load_bytes(source/(key+".csv")))==row["sha256"] for key,row in contrast["tables"].items()),
            "Comparison incomplete")
    if source!=destination:
        require(source.parent==destination.parent==local(task) and source.resolve(strict=True)==source and
                destination.resolve()==destination and not exists(destination),"Publication target changed")
        source.rename(destination)
    if task in ("D01","D03") or task.startswith("S"):
        from .paired import arm_audit
        aux=home/"aux01"
        stage=aux
        if not exists(aux):
            stage=home/("aux"+str(uuid.uuid4().int))
            arm_audit.execute(task,private,stage)
        audit=read(stage/"AUDIT.json")
        require(audit["task"]==task and audit["status"]=="PASS_AUX_LEDGER" and
                audit["sources"][task]["done"]==pin and
                all(re.fullmatch("[a-z0-9_]+",key) and digest(load_bytes(stage/(key+".csv")))==row["sha256"]
                    for key,row in audit["tables"].items()),"Unresolved pairing")
        if stage!=aux:
            require(stage.parent==aux.parent==local(task) and stage.resolve(strict=True)==stage and
                    aux.resolve()==aux and not exists(aux),"Pair publication target changed")
            stage.rename(aux)


def treatment(task,trial,pin,smoke):
    path=Path(os.environ["P7_ARCH"])/task
    root=path/trial/SLOTS[task]["arm"] if smoke else path/"input01"
    policy=read(root/"POLICY.json")
    require(policy["replication_sha256"]==slots.PINS[task] and policy["assignment"]==slots.SLOTS[task]
            and digest(load_bytes(root/"DONE.json"))==pin,"Conditional slot identity")
    if task=="R01":
        from .replication import official
        result=official.compare(smoke=smoke)
        require(result["candidate"]==pin and result["updates_each"]==(105 if smoke else 4200),"U32 repeat")
    elif task=="R02":
        from .replication import bridge
        result=bridge.audit(root,pin)
        require(result["updates"]==(105 if smoke else 4200),"R02 exposure")
    else:
        from .replication import matched
        result=matched.audit(task,root,pin,smoke)
    if not smoke:
        save_once(local(task)/"formal01/TREATMENT.json",encoded(result))
    return result


def call(task,stage,number=1,*,attach_only=False):
    tag=sources(task)
    commit=RELEASES.get(tag,("deploy02",COMMIT))[1]
    spec=SLOTS[task]
    home=local(task)
    num=f"{number:02d}"
    trial="smoke"+num
    gate=None
    if stage=="l1":
        module="paired.probe" if task in ("D01","D03") else "engine.probe"
        argv=[task,str(number)]
        target=f"{task}/l1_{num}"
        file="L1.json"
    else:
        require(stage in ("smoke","formal"),"Invalid stage")
        first=read(home/f"l1_{num}.json")
        require(first["status"]=="PASS_L1" and first["lease"]["source"]==SOURCES[tag] and
                first["task"]==task and first["seed"]==spec["seed"],"L1 mismatch")
        module="engine.downstream"
        argv=[stage,"--task",task,"--trial",trial,"--l1",str(number),"--commit",commit,"--decision",first["sha256"]]
        target=f"{task}/{trial if stage=='smoke' else 'formal'}/{spec['arm']}"
        file="DONE.json"
        if stage=="formal":
            gate=read(home/f"smoke_{num}.json")
            require(gate["status"]=="PASS_SMOKE" and gate["source_commit"]==commit and
                    gate["decision"]==first["sha256"] and gate["lease"]["source"]==SOURCES[tag] and
                    gate["task"]==task and gate["seed"]==spec["seed"] and gate["steps"]==105 and
                    gate["amp_skips"]==gate["TEST"]==0 and gate["val_passes"]==4,"No admitted Smoke")
            argv+=["--gate",gate["gate"]]
    job=task.lower()+"_"+stage+(num if stage!="formal" else "01")
    limit=LIMITS[task][("l1","smoke","formal").index(stage)]
    ready=remote(f"set -eu;cd {P7}; if test -e log_{job};then cat log_{job}/BEGIN.json;fi")
    if not ready:
        require(not attach_only,"No confirmed BEGIN. Attach-only mode never starts a process.")
        if stage=="formal":
            require(gate["identical_u1"] is True,"Review L1/Smoke first-step discrepancy")
            if task in slots.SLOTS:
                treatment(task,trial,gate["gate"],True)
            if task.startswith("S"):
                verify_f50(task,trial,gate["gate"])
        if stage=="formal" and task in ("B04","B05"):
            report=arch_cost(task,number,False)
            require(not report["accounting"]["stress_exceeds_X_ceiling"] and
                    not report["accounting"]["stress_exceeds_committed_ceiling"] and
                    report["accounting"]["candidate_high_within_lease_ceiling"] and
                    math.ceil(report["formal"]["projected_h"]["high"]*3600)<=limit,
                    "Architecture estimate needs review")
        precheck(task,stage,job,target,tag,limit,gate)
        launch(tag,job,spec["seed"],limit,module,argv)
        time.sleep(5)
        ready=remote(f"cat {P7}/log_{job}/BEGIN.json")
    start=json.loads(ready)
    require(start["job"]==job and start["source"]==SOURCES[tag] and start["seed"]==str(spec["seed"]) and
            start["limit_s"]==limit and start["budget"]==account.PIN and
            start["command"]==[PY,"-u","-B","-m","scripts.pcss_phase7."+module,*argv],"Do not replace or duplicate this job")
    last=follow.follow(job,limit+120)
    receipt=record_job(job)
    require(last["status"]=="PASS" and last["exit"]==0 and receipt["begin"]==digest(ready),"Inspect failure")
    pin=remote(f"sha256sum {P7}/{target}/{file}").decode().split()[0]
    if stage=="formal":
        from .storage import close
        close.close(SimpleNamespace(task=task,source=storage_tag(task),number="01",archive_only=False,done=pin))
        if task in slots.SLOTS:
            from .replication.eval import activate
            treatment(task,trial,pin,False)
            with activate(slots.SLOTS[task]):
                compare(task,pin,home,Path(os.environ["P7_ARCH"]))
        else:
            compare(task,pin,home,Path(os.environ["P7_ARCH"]))
        return
    with redirect_stdout(io.StringIO()):
        gates.verify(task,stage,job,pin,number,number)
    gate_record.write(task,stage,number,commit)
    require((f"PCSS-P7-{task}-{stage.upper()}{num},").encode() in load_bytes(HERE/"results/experiment_registry.csv"),
            "Missing gate record")
    print("SEALED",task,stage,pin,flush=True)
    if task in ("B04","B05") and stage=="smoke":
        arch_cost(task,number,True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("task",choices=sorted(TAGS))
    cli.add_argument("stage",choices=("gates","l1","smoke","formal","cost"))
    cli.add_argument("--number",type=int,choices=range(1,100),default=1)
    cli.add_argument("--attach-only",action="store_true")
    args=cli.parse_args()
    for stage in (("l1","smoke") if args.stage=="gates" else (args.stage,)):
        if stage=="cost":
            arch_cost(args.task,args.number,True)
        else:
            call(args.task,stage,args.number,attach_only=args.attach_only)
