"""A03 public summaries from private spatial and/or D03 CPU proofs. No model execution."""
import argparse
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median

from tools.exp18.common import digest,require,sha256,write_json_exclusive
from .identity import PIN,validate
from .spatial import MODELS,CONDITIONS

PUBLIC = Path(__file__).resolve().parents[3]/"results/pcss_phase7/a03"


def table(path,items):
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(items)
    return sha256(path)


def spatial(path,roster):
    doc=json.loads(path.read_bytes())
    data=path.with_name("measurements.jsonl")
    require(doc["status"]=="PASS_A03_SPATIAL" and doc["qualification"]==PIN and doc["roster"]==521
            and all(st["bn_unchanged"] for st in doc["states"].values())
            and not any(doc["guard"].values()) and set(doc["states"])==set(MODELS)
            and doc["formal_updates"]==doc["VAL"]==doc["TEST"]==0 and sha256(data)==doc["measurements"],
            "A03 proof scope")
    results=defaultdict(dict)
    for line in data.read_bytes().splitlines():
        r=json.loads(line)
        x,y=roster[r["key"]],roster[r["donor"]]
        require(x["group"]!=y["group"] and x["n_sha256"]!=y["n_sha256"]
                and x["cls"]==y["cls"]==r["cls"] and r["fg_n"] and r["bg_n"],"Donor or support drift")
        group=(r["model"],r["layer"],r["condition"])
        require(r["key"] not in results[group],"Duplicate target")
        results[group][r["key"]]=r
        if r["decoder"]:
            require(r["model"]=="T05" and r["layer"]=="proto_cv2","Unexpected decoder")
            results["T05","decoder",r["condition"]][r["key"]]=r["decoder"]
    required=[("raw","rgb"),*((m,l) for m in MODELS for l in ("p2","p3","proto_cv2")),("T05","decoder")]
    require(set(results)=={(m,l,c) for m,l in required for c in CONDITIONS},"Incomplete spatial grid")
    summary=[]
    for m,l in required:
        by={c:results[m,l,c] for c in CONDITIONS}
        same=by["same_source"]
        require(all(rows.keys()==same.keys() for rows in by.values()),"Unmatched grid")
        for q in ("Q0","Q1","Q2_candidate","risk"):
            for cls in ("ALL","Burn","Crack","Dent","Material missing","Tears","corrosion"):
                keys=sorted(k for k in same if roster[k][q] and cls in ("ALL",roster[k]["label"]))
                if not keys:
                    continue
                for c,rows in by.items():
                    out=dict(model=m,layer=l,level=q,label=cls,condition=c,polygons=len(keys),
                             groups=len({roster[k]["group"] for k in keys}))
                    for metric in ("fg","bg","gap","auc"):
                        out[metric]=round(median(rows[k][metric] for k in keys),6)
                        out["same_minus_"+metric]=round(median(same[k][metric]-rows[k][metric] for k in keys),6)
                    if l=="decoder":
                        out["centroid_accuracy"]=None
                    else:
                        out["centroid_accuracy"]=round(sum(rows[k]["centroid"]["correct"] for k in keys)/len(keys),6)
                    summary.append(out)
    csv_sha=table(PUBLIC/"spatial.csv",summary)
    receipt={k:doc[k] for k in ("status","seconds","roster","matched","measurements","qualification",
                                "formal_updates","VAL","TEST","assets")}
    receipt.update(proof=sha256(path),csv=csv_sha,models={m:r["source_master"] for m,r in doc["states"].items()})
    write_json_exclusive(PUBLIC/"SPATIAL.json",receipt)
    print(receipt["status"],receipt["matched"],receipt["seconds"])


def support(path,roster):
    from .d03 import NATIVE,PLAN,summarize
    doc=json.loads(path.read_bytes())
    data=path.with_name("support.jsonl.gz")
    require(doc["status"]=="PASS_D03_CPU_GEOMETRY" and doc["qualification"]==PIN
            and doc["native"]==NATIVE and doc["plan"]==PLAN and doc["model_updates"]==doc["VAL"]==doc["TEST"]==0
            and not any(doc["guard"].values()) and sha256(data)==doc["support"],"D03 identity")
    with gzip.open(data,"rb") as f:
        rows=[json.loads(r) for r in f]
    require(len(rows)==4200 and len(doc["epochs"])==200
            and all(e["epoch"]==i+1 and digest(rows[i*21:i*21+21])==e["digest"]
                    for i,e in enumerate(doc["epochs"])) and summarize(rows,roster)==doc["summary"],
            "D03 support content")
    observed=set()
    for i,row in enumerate(rows,1):
        require(row["step"]==i,"D03 order")
        for item in row["instances"]:
            key=item["key"]
            require(roster[key]["Q2_candidate"] and roster[key]["cls"]==item["cls"]
                    and len(set(item["pixels"]))==len(item["pixels"])==item["changed"]<=item["geometric"]
                    <=item["inside"]<=item["common"]<=item["owned"]<=item["native80"]<=item["native160"]
                    and all(0<=j<6400 for j in item["pixels"]) and item["n"]==row["slots"].index(item["a"]),
                    "Invalid D03 evidence")
            observed.add(key)
    require(len(observed)==403,"D03 population")
    receipt={k:doc[k] for k in ("status","seconds","cpu_seconds","asset_seconds","assets","qualification",
                                "summary","steps","support","model_updates","formal_authorized","VAL","TEST")}
    receipt.update(proof=sha256(path),code=doc["code"])
    write_json_exclusive(PUBLIC/"SUPPORT.json",receipt)
    print(receipt["status"],receipt["seconds"],receipt["summary"]["overall"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--qual",type=Path,required=True)
    p.add_argument("--spatial",type=Path)
    p.add_argument("--support",type=Path)
    args=p.parse_args()
    require(sha256(args.qual)==PIN and (args.spatial or args.support),"A03 evidence")
    roster=validate(json.loads(args.qual.read_bytes()))
    if args.spatial:
        spatial(args.spatial,roster)
    if args.support:
        support(args.support,roster)
