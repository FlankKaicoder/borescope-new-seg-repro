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
ROUNDS={"round01.json":PIN}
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
    return PINS[task]


capacity([*X,*SLOTS])
