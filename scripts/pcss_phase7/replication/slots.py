"""Append-only Phase 7 replication decisions. The original X budget and claims are immutable."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from scripts.pcss_phase6b.p00.archive import load_bytes,require

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"configs/pcss_phase7/budget.json"
BUDGET="055ae705f55e749162e58d2ab07390618b8314bcfb40c2a767649edf1f304dca"
PIN="2d89ddfa98fea6f73bf4114c1ab6d640d985603c3670f2e2d7aa821a8380f553"
ROUNDS={"round01.json":PIN,"round02.json":"858a481d8dc9de378629eda9d238946605ea6b239d14305958eaefdc81f074fb"}
PINS={}
SLOTS={}
EVIDENCE={}


def read(path,pin):
    raw=load_bytes(path)
    require(sha256(raw).hexdigest()==pin,"Decision digest changed")
    return json.loads(raw)


CORE=read(BASE,BUDGET)
X={r["id"]:r for r in CORE["slots"]}
for filename,pin in ROUNDS.items():
    spec=read(Path(__file__).with_name(filename),pin)
    require(spec["budget"]==BUDGET and spec["version"]==1,"Mismatched source budget")
    for row in spec["slots"]:
        t=row["id"]
        require(re.fullmatch("[RF]0[1-4]",t) and t not in X and t not in SLOTS and
                row["kind"]==("H200" if t.startswith("R") else "F50") and row["seed"] in (42,142)
                and row["arm"] in ("j0","j1","pcss") and row["control"],"Unexpected conditional identity")
        PINS[t]=pin
        SLOTS[t]=row
        EVIDENCE[t]=spec


SYSTEM_ONLY=frozenset(("R03","R04"))


def nano_capacity(done):
    """A full single-volume allocation for the two matched Nano repeats only."""
    import math
    mib=2**20
    size=done["endpoint"]["checkpoint"]["bytes"]
    predictions=done["prediction_bytes"]
    require(done["arm"]=="j0" and done["seed"]==142 and done["stage"]=="smoke"
            and 0<size<=51*mib and predictions>0,"Unexpected D02 repeat footprint")
    weight=(math.ceil(size/mib)+2)*mib
    pred=max(13,math.ceil(predictions*1.35/mib))*mib
    return dict(system_required=8*2**30+512*mib+44*weight+40*pred,data_required=2**30)


class Matched(dict):
    """A later control is identified before training and bound to its completed receipts when read."""
    def __init__(self,controls,target):
        super().__init__(controls)
        self.target=target

    def __missing__(self,key):
        require(key==self.target and key in ("R03","F01","F03"),"Undefined paired control")
        folder=ROOT/"results/pcss_phase7"/key.lower()/"formal01"
        result,archive,replay,audit=[json.loads(load_bytes(folder/(n+".json")))
                                     for n in ("RESULT","ARCHIVE","REPLAY","TREATMENT")]
        pin=result["done"]
        require(result["status"]=="COMPLETE" and result["task"]==archive["task"]==key
                and result["assignment"]==SLOTS[key] and result["archive"]==archive["archive_sha256"]
                and result["effective_updates"]==CORE["updates"][SLOTS[key]["kind"]]
                and replay["replication"]["replication_sha256"]==PINS[key]
                and pin==archive["done_sha256"]==replay["done"][key]==audit["candidate"]
                and result["TEST"]==result["amp_skips"]==0,"Paired control incomplete")
        return pin


for task in ("R04","F02","F04"):
    spec=EVIDENCE[task]
    control=spec["paired"][task]
    require(SLOTS[task]["control"].split("/")[0]==control and
            SLOTS[control]["seed"]==SLOTS[task]["seed"] and SLOTS[control]["arm"]=="j0","Pair identity")
    EVIDENCE[task]=dict(spec,controls=Matched(spec["controls"],control))



def capacity(tasks):
    chosen=list(tasks)
    require(len(set(chosen))==len(chosen) and set(chosen)<=set(X)|set(SLOTS),"Duplicate or unknown slot")
    def count(ids):
        kinds=[(X|SLOTS)[slot]["kind"] for slot in ids]
        return dict({kind:kinds.count(kind) for kind in CORE["updates"]},
                    updates=sum(CORE["updates"][kind] for kind in kinds))
    target=CORE["target"]
    limit=CORE["limit"]
    total=count(chosen)
    pool=count(set(chosen)&set(SLOTS))
    require(count(X)==target and all(target[k]+pool[k]<=limit[k] and total[k]<=limit[k] for k in total)
            and pool["P2000"]==0,"Preserve every unclaimed X arm and all limits")
    return total


def verify_evidence(task):
    spec=EVIDENCE[task]
    root=Path(os.environ["P7_ARCH"])
    sealed={name:read(ROOT/"results/pcss_phase7"/name,pin) for name,pin in spec["evidence"].items()}
    for key,pin in spec["controls"].items():
        path={"T02":root.parent/"pcss-phase6-final-20261214/c02/input01",
              "T06":root.parent/"pcss-phase6-final-20261214/d06/input01"}.get(key,root/key/"input01")
        done=read(path/"DONE.json",pin)
        require(done["stage"]=="formal" and done["effective_updates"]==4200 and done["status"]=="TRAIN_COMPLETE"
                and done["TEST"]==done["amp_skips"]==0 and done["val_passes"]==160,"Incomplete control")
    if PINS[task]==PIN:
        row,=sealed["b02/contrast01/CONTRAST.json"]["review"]
        require(row["reference"]=="T02" and row["best_pp"]>=.5 and row["last_pp"]>0 and row["tail6_pp"]>0 and
                row["best_no_tip_pp"]>0 and row["group_interval"]["q025_pp"]>0 and
                sealed["b02/formal01/U32.json"]["status"]=="PASS_U32_FULL_BUDGET" and
                sealed["b02/formal01/RESULT.json"]["done"]==spec["controls"]["B02"],"No full-arm evidence")
    else:
        require(spec["trigger"]=="D02_MATCHED_NET_AND_U32_TWO_SEED","Unexpected trigger")
        for key in ("B02","R01","D02A","D02N"):
            require(sealed[key.lower()+"/formal01/RESULT.json"]["done"]==spec["controls"][key],"Control changed")
        for name,ref in (("b02","T02"),("r01","T06"),("d02n","D02A")):
            r=sealed[name+"/contrast01/CONTRAST.json"]["review"][0]
            require(r["reference"]==ref and r["best_pp"]>=.5 and r["last_pp"]>0 and r["tail6_pp"]>0
                    and r["best_no_tip_pp"]>0,"Missing full matched signal")
        if task in spec["paired"]:
            key=spec["paired"][task]
            done=read(root/key/"input01"/"DONE.json",spec["controls"][key])
            n=CORE["updates"][SLOTS[key]["kind"]]
            require(done["status"]=="TRAIN_COMPLETE" and done["stage"]=="formal" and done["seed"]==SLOTS[task]["seed"]
                    and done["TEST"]==done["amp_skips"]==0 and done["effective_updates"]==n
                    and done["val_passes"]==4*(n//105),"Incomplete matched arm")
        if task in SYSTEM_ONLY:
            for key in ("d02ap","d02np"):
                r=sealed[key+"/formal01/AUDIT.json"]
                require(r["status"]=="PASS_UPSTREAM_ARCHIVE" and r["formal_updates"]==2000
                        and r["transferred_keys"]==500 and not r["VAL"] and not r["TEST"],"Incomplete D02")
        else:
            require(sealed["a02/calibration01/S_GATE.json"]["lambda"]==1.1145641293988857,"Coefficient")
    return PINS[task]


capacity([*X,*SLOTS])
