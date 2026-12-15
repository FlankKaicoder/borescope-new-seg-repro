"""Close a named zero-update diagnostic and lock the single predeclared decision if verified."""
import argparse
import json
from pathlib import Path
import os
import re

from tools.exp18.common import digest as semantic,sha256
from scripts.pcss_phase6b.p00.archive import digest,encoded,load_bytes,save_once,require
from .publish import P7,remote
from .preflight import OUT
from .receive import receive
from .follow import query
from .local_archive import seal


def lock(name,data):
    require(name in ("S_GATE","D01_GATE","D03_GATE","D01_REVIEW"),"Unknown decision")
    target=f"{P7}/{name}.json"
    pin=digest(data)
    out=remote(f"set -euC; umask 077; test ! -L {target}; if ! test -e {target}; then cat > {target}; fi; "
               f"sha256sum {target}",data)
    require(out.decode().split()[0]==pin,"Conflicting decision")
    print("BOUND",name,pin,flush=True)


def specification(job):
    if job.startswith("a01_probe_"):
        manifest=json.loads(load_bytes(Path(__file__).with_name("a01")/"manifest.json"))
        states=["COCO"]+[k.removesuffix(".pt").replace("/","_") for k in manifest["checkpoints"]]
        names=["DONE.json","private_split.csv","private_coverage.csv"]
        for state in states:
            names.extend((state+".json","private_"+state+".csv"))
        return "a01/probe"+job[-2:],names
    if job.startswith("a02_"):
        return "a02/"+job[4:],["A02.json","START.json","probes.jsonl"]
    if job.startswith("a03_spatial"):
        return "a03/spatial"+job[-2:],["SPATIAL.json","measurements.jsonl"]
    if job.startswith("d03_cal_"):
        return "d03/cal"+job[-2:],["GATE.json"]
    if job.startswith("b03_diag_"):
        return "b03/diag"+job[-2:],["DONE.json","private_groups.json"]
    raise ValueError("Unexpected diagnosis")


def collect(job):
    require(re.fullmatch(r"(a01_probe_|a02_(cal|hist)(42|142)_|a03_spatial|d03_cal_|b03_diag_)[0-9]{2}",job),
            "No unscoped job")
    lease=query(job)
    require(lease and lease["status"]=="PASS" and lease["exit"]==0,"Diagnostic not complete")
    rel,files=specification(job)
    home=Path(os.environ["P7_ARCH"])/rel
    raw=remote(f"set -eu; cd {P7}/{job}; sha256sum {files[0]}")
    pin=raw.decode().split()[0]
    receive(job,home,files,files[0],pin)
    report=json.loads(load_bytes(home/files[0]))
    require(report["status"].startswith("PASS") and not any(report.get("guard",{}).values()) and
            all(report.get(k,0)==0 for k in ("updates","formal_updates","VAL","TEST","val","test")),"Bad scope")
    if job.startswith("a01_"):
        require(report["lease"]==lease["begin"] and len(report["states"])==30,"A01 execution")
        from .a01.reduce import reduce
        target=OUT/rel
        if not target.exists():
            reduce(home,pin,target,Path(os.environ["P6_ARCH"])/"b05/probe01")
        require(json.loads(load_bytes(target/"AUDIT.json"))["source"]==pin,"A01 publication")
    if job.startswith("a02_"):
        from .stages.reduce import read
        info,rows=read(home/files[0],"calibration" if "cal" in job else "history")
        print(report["seed"],report["mode"],len(rows),report["seconds"],flush=True)
    if job.startswith("a03_"):
        require(report["measurements"]==sha256(home/files[1]) and report["roster"]>0,"Measurements")
    if job.startswith("d03_"):
        from .paired.receipts import d03
        print("D03 coefficient",d03(report),flush=True)
    if job.startswith("b03_"):
        from .kd.diagnose import decide,ROSTER
        dec=report["decision"]
        require(report["lease"]==lease["begin"] and report["roster_sha256"]==ROSTER
                and report["group_scores_sha256"]==sha256(home/files[1]) and dec==decide(report["diagnostic"],
                json.loads(load_bytes(home/files[1])),dec["available_ram"]),"KD decision")
        print("KD",dec["selected"],dec["benefit"],dec["resources"],flush=True)
    seal(rel.replace("/","-").replace("_","-"),[rel])
    print("SEALED",job,pin,flush=True)
    if job.startswith("d03_"):
        lock("D03_GATE",load_bytes(home/files[0]))


def decide_a02(kind,nums):
    from .stages import reduce,summary
    from tools.exp18.common import write_json_exclusive
    cal=kind=="calibration"
    name="S_GATE" if cal else "D01_GATE"
    root=Path(os.environ["P7_ARCH"])/"a02"
    prefix="cal" if cal else "hist"
    inputs=[root/f"{prefix}{s}_{v:02d}"/"A02.json" for s,v in zip((42,142),nums,strict=True)]
    out=OUT/"a02"/(kind+"01")
    decision=reduce.reduce(inputs,kind)
    gate=out/(name+".json")
    if not out.exists():
        summary.publish(inputs,kind,out)
    report=json.loads(load_bytes(out/"SUMMARY.json"))
    require(report["status"]=="PASS_A02_READOUT" and report["gate_digest"]==semantic(decision),"Summary changed")
    if not gate.exists():
        write_json_exclusive(gate,decision)
    require(json.loads(load_bytes(gate))==decision,"Conflicting decision")
    print(kind,decision["status"],decision.get("lambda"),decision.get("window"),sha256(gate),flush=True)
    if cal:
        reduce.verify_gate(decision)
        lock(name,load_bytes(gate))
    elif decision["status"]=="D01_WINDOW":
        lock(name,load_bytes(gate))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("job")
    cli.add_argument("--attempts",type=int,nargs=2,default=(1,1))
    args=cli.parse_args()
    if args.job in ("calibration","history"):
        decide_a02(args.job,args.attempts)
    else:
        collect(args.job)
