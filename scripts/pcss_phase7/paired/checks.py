"""P7 paired CPU-only synthetic checks and Windows historical ledger audit. No model or image read."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from tools.exp18.common import digest,require,sha256,write_json_exclusive
from scripts.pcss_phase7.a03.identity import PIN,validate as roster
from scripts.pcss_phase7.a03.cohort import PINS
from scripts.pcss_phase7.a03.d03 import summarize
from scripts.pcss_phase7.a03.consume import Qualification
from scripts.pcss_phase7.stages.inputs import REPLAY
from scripts.pcss_phase6b.b04.adapter import read_plan_epoch
from . import calibrate,receipts,semantic
from .install import census,coefficient,dormant


def reject(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("Invalid fixture passed")


def synthetic():
    import torch
    from tools.pcss_phase2.runtime import branch_exposures
    for window in ([1,80],[41,120]):
        first,last=window
        sequence=[coefficient(window,e) for e in range(1,201)]
        require(sequence[:first-1]==[0.]*(first-1) and sequence[first-1:first+59]==[24.]*60
                and all(abs(sequence[e-1]-24*(last-e)/20)<1e-12 for e in range(first+60,last))
                and sequence[last-1:]==[0.]*(201-last),"Wrong D01 schedule")
    zeros=[0]*6
    native=dict(auxiliary=None,regions=object(),selected_class_exposures=zeros,evidence={})
    p=dormant(native)
    require(branch_exposures(p["auxiliary"],p["evidence"],zeros)==zeros,"Empty decoder exposure")
    reject(lambda: dormant(p))
    x=torch.zeros(2,7,80,80,requires_grad=True)
    local=[dict(n=3,cls=0,pixels=[0],changed=1),dict(n=7,cls=6,pixels=[1,2,3],changed=3)]
    meta=dict(local=local,n_slots=[3,7],n_count=2,keys=["a","b"])
    loss,record=semantic.local_term(x,meta)
    loss.backward()
    require(abs(float(loss.detach())-.69314718)<1e-6 and record["single"]==1 and
            x.grad.count_nonzero()==4 and float(x.grad[0,0,0,0])==.25 and
            abs(float(x.grad[1,6,0,1:4].sum())-.25)<1e-6,"D03 support or reduction")
    for invalid in (dict(local=[local[0],local[0]]),dict(local=[dict(local[0],pixels=[],changed=0),local[1]])):
        reject(lambda:semantic.local_term(x,dict(meta,**invalid)))
    rows=[dict(step=i,clock=c,domains={k:dict(native_norm=2.,unit_norm=None if k=="p3" else
               .5 if k=="backbone" else 1.) for k in calibrate.GROUPS})
          for c in calibrate.CLOCKS for i in calibrate.PROBES]
    require(calibrate.aggregate(rows)["coefficient"]==.2,"D03 scale formula")
    rows[-1]["domains"]["p3"]["unit_norm"]=.1
    reject(lambda:calibrate.aggregate(rows))
    for r in rows:
        r["domains"]["p3"]["unit_norm"]=.1
    rows[0]["domains"]["backbone"]["unit_norm"]=rows[1]["domains"]["backbone"]["unit_norm"]=0.
    rows[2]["domains"]["backbone"]["unit_norm"]=rows[3]["domains"]["backbone"]["unit_norm"]=0.
    reject(lambda:calibrate.aggregate(rows))
    return "PASS_P7_PAIRED_SYNTHETIC"


class Historical(Qualification):
    """Offline metadata reader. Never supplies tensors, never authorizes a training packet."""
    def __init__(self,archive,qual,proof):
        p=archive/"d05/input01"
        require(sha256(qual)==PIN and sha256(p/"DONE.json")==PINS[42][1] and
                sha256(proof)==calibrate.SUPPORT_SHA,"Private audit source")
        self.rows=roster(json.loads(qual.read_bytes()))
        d=json.loads((p/"DONE.json").read_bytes())
        require(d["steps_sha256"]==sha256(p/"steps.jsonl") and d["start_sha256"]==sha256(p/"START.json")
                and json.loads((p/"START.json").read_bytes())["initial_native_state_sha256"]==receipts.START,
                "T05 archive")
        steps=[json.loads(line) for line in (p/"steps.jsonl").read_bytes().splitlines()]
        records=[[r[k] for k in receipts.FIELDS] for r in steps]
        require(len(records)==4200 and all(digest(records[(a-1)*21:b*21])==pin
                for (a,b),pin in receipts.UPSTREAM.items()) and
                digest([records[i-1][:2] for i in calibrate.PROBES])==receipts.FIXED,"T05 receipts")
        self.seed=42
        self.support_sha=calibrate.SUPPORT_SHA
        self.cache={e:read_plan_epoch(archive/"b04/a0_seed42_01/plan",REPLAY[42][1],e) for e in range(200)}
        doc=json.loads(proof.read_bytes())
        grid=proof.with_name("support.jsonl.gz")
        require(sha256(grid)==doc["support"] and doc["qualification"]==PIN and
                doc["plan"]==REPLAY[42][1],"Q2 ledger")
        with gzip.open(grid,"rb") as f:
            self.local=[json.loads(line) for line in f]
        require(len(self.local)==4200 and all(e["native"]==s[0] and e["trace"]==s[1]
                for e,s in zip(self.local,records,strict=True)) and
                summarize(self.local,self.rows)==doc["summary"],"A0 ledger and local support")
        self.index=SimpleNamespace(by_polygon={v["key"]:{"record_sha256":v["record"]}
                                               for row in self.local for v in row["instances"]})
        calibrate.packet_ids(self)

    def bind(self,*args,**kwargs):
        raise ValueError("Offline metadata cannot supply training tensors")


def audit(archive,qual,proof):
    data=Historical(archive,qual,proof)
    windows=[]
    for window in ([1,80],[41,120]):
        spec=dict(task="D01",level="Q0",window=window)
        budget=census(spec,data,4200)
        risk=0
        ids=[]
        for i in range(1,4201):
            if coefficient(window,(i-1)//21+1):
                keys=data.plan(i)["selected"]
                ids.extend(keys)
                risk+=sum(bool(data.rows[k]["risk"]) for k in keys)
        require(budget["rois"]==len(ids),"Nonzero D01 support")
        windows.append(dict(**spec,**budget,flagged_exposures=risk,polygons=len(set(ids)),
                            groups=len({data.rows[k]["group"] for k in ids})))
    local=census(dict(task="D03",level="Q2",coefficient=1.),data,4200)
    stratified={}
    for r in data.local:
        for v in r["instances"]:
            q=data.rows[v["key"]]
            row=stratified.setdefault(q["label"],{}).setdefault(q["scale"],Counter())
            row.update(candidates=1,active=int(v["changed"]>0),single=int(v["changed"]==1),cells=v["changed"])
    return dict(status="PASS_P7_PAIRED_LEDGER",qualification=PIN,support=calibrate.SUPPORT_SHA,
                formal_updates=0,TEST=0,VAL=0,windows=windows,d03_unit_scale=local,d03_by_scale=stratified)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("archive","qual","proof","out"):
        p.add_argument("--"+name,type=Path)
    args=p.parse_args()
    if args.archive:
        require(args.qual and args.proof and args.out,"Need private Windows inputs and a fresh summary path")
        print(write_json_exclusive(args.out,audit(args.archive,args.qual,args.proof))["sha256"])
    else:
        require(not any(vars(args).values()),"Synthetic check takes no input")
        print(synthetic())
