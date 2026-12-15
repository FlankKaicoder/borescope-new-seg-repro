"""Verify and export fixed TRAIN-only resolution and teacher diagnostics without per-group records."""
import json
import os
from pathlib import Path

from scripts.pcss_phase6b.p00.archive import digest,encoded,load_bytes,save_once,require
from ..preflight import OUT
from .diagnose import decide,ROSTER


def summary():
    parent=Path(os.environ["P7_ARCH"])/"b03/diag01"
    d=load_bytes(parent/"DONE.json")
    q=json.loads(d)
    raw=load_bytes(parent/"private_groups.json")
    require(digest(d)=="278e18215d7664bcba0cc8c9a44d4d91abbf46e9fd602a2cbdadc7b7990d3fd3" and
            digest(raw)==q["group_scores_sha256"] and q["roster_sha256"]==ROSTER and
            q["decision"]==decide(q["diagnostic"],json.loads(raw),q["decision"]["available_ram"]) and
            q["updates"]==q["TEST"]==q["VAL"]==0,"Unexpected diagnostic")
    q["proof"]=digest(d)
    for name,r in q["diagnostic"].items():
        checks=r.pop("per_group_checks")
        stats={}
        for method in ("explicit","phase6"):
            group=[v["comparisons"][method] for v in checks if method in v["comparisons"]]
            if group:
                require(len(group)==8 and all(t["passed"] for t in group),"Teacher check")
                stats[method]=dict(n=len(group),min_cosine=min(x["cosine"] for x in group),
                                   max_error=max(x["max_abs"] for x in group))
        require("explicit" in stats and ("phase6" in stats)==(name=="canvas560"),"Teacher comparisons")
        r["verification"]=stats
    p=OUT/"b03/diag01"
    p.mkdir(parents=True,exist_ok=True)
    save_once(p/"DECISION.json",encoded(q))
    print(q["decision"]["selected"],digest(encoded(q)))


if __name__=="__main__":
    summary()
