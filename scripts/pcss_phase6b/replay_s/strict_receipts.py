"""Second TRAIN-only replay of both frozen A0 strict schedules. No model or optimizer."""
import argparse
import json
from pathlib import Path
import shutil
import time

from tools.exp18.common import digest, require, sha256, write_json_exclusive

KEYS = ("step","native_batch_sha256","trace_sha256","matching_sha256","roi_target_sha256",
        "n_replay_sha256","active_rois","normal_images","class_exposures")
COUNTS = {42:(22437,20470,3901),142:(22618,20681,3930)}


def projection(raw):
    aux = raw["auxiliary_evidence"]
    cls = [aux["active_exposure_by_class"][str(i)] for i in (0,1,2,3,4,6)]
    k = aux["matched_roi_count"]
    require(raw["mode"]=="strict" and raw["matching_sha256"]==aux["matching_sha256"]
            and sum(cls)==k==aux["valid_roi_count"]==aux["foreground_roi_count"]
            and aux["active_exposure_by_class"]==aux["frozen_exposure_by_class"]
            and len(aux["true_pairs"])==k and all(x["has_supervision"] for x in aux["true_pairs"]),
            "Unmatched supervision")
    return [raw["native"]["step"],raw["native"]["augmented_tensors_sha256"],raw["trace_sha256"],
            aux["matching_sha256"],aux["roi_target_sha256"],aux["n_replay_sha256"],k,aux["normal_images"],cls]


def capture(args):
    from .produce import BASE, packets, fresh, check_environment
    from .runtime import worker
    from .ledger import read_manifest
    import resource
    src = read_manifest(args.root,args.manifest)
    seed = src["seed"]
    check_environment(seed)
    require(args.root==BASE/f"rs_a0_{seed}_merged01" and args.plan==BASE/f"rs_plan_a0_{seed}_01"
            and src["recipe"]=="A0" and 1<=args.first<=args.last<=200, "A0-only range")
    out = fresh(args.out)
    started = time.monotonic()
    rows = []
    with worker(out,seed,"A0",auxiliary=True) as state:
        for epoch in range(args.first,args.last+1):
            require(shutil.disk_usage(out).free>9*2**30,"Low space")
            before = time.monotonic()
            batch = [projection(raw) for raw in packets(state,args.root,args.manifest,epoch-1,
                     "strict",plan=args.plan,plan_sha=args.plan_sha)]
            require([r[0] for r in batch]==list(range(21*epoch-20,21*epoch+1)), "Step roster")
            rows.extend(batch)
            print("CLOSED",epoch,digest(batch),round(time.monotonic()-before,2),
                  resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    verify_rows(rows,21*(args.first-1)+1,21*args.last)
    info=dict(seed=seed,stage="A0_STRICT_CPU",manifest=args.manifest,plan=args.plan_sha,
              first=args.first,last=args.last,code=sha256(__file__),guard=dict(state.guard.events),
              seconds=time.monotonic()-started,keys=list(KEYS),rows=rows)
    receipt=write_json_exclusive(out/"VERIFIED.json", info)
    print("VERIFIED",len(rows),receipt["sha256"],flush=True)


def verify_rows(rows,lo,hi):
    require([r[0] for r in rows]==list(range(lo,hi+1)), "Step identity")
    for row in rows:
        require(len(row)==len(KEYS) and all(isinstance(v,str) and len(v)==64 and set(v)<=set("0123456789abcdef")
                for v in row[1:6]) and len(row[8])==6 and sum(row[8])==row[6]
                and 0<=row[7]<=row[6] and bool(row[6])==bool(row[7]), "Bad stream record")


def check(args):
    from .ledger import read_epoch, read_manifest
    from scripts.pcss_phase6b.b04.adapter import read_plan_epoch
    src = read_manifest(args.root,args.manifest)
    seed = src["seed"]
    rows,shards = [],[]
    for name,pin in args.shard:
        path=Path(name)
        require(path.name=="VERIFIED.json" and path.resolve(strict=True)==path.absolute()
                and sha256(path)==pin,"Shard pin")
        doc=json.loads(path.read_bytes())
        require(doc["seed"]==seed and doc["manifest"]==args.manifest and doc["plan"]==args.plan_sha
                and doc["stage"]=="A0_STRICT_CPU" and doc["keys"]==list(KEYS)
                and doc["code"]==sha256(__file__) and doc["guard"] and not any(doc["guard"].values()),
                "Unbound receipt")
        verify_rows(doc["rows"],21*(doc["first"]-1)+1,21*doc["last"])
        shards.append(pin)
        rows.extend(doc["rows"])
    verify_rows(rows,1,4200)
    for e in range(200):
        native=read_epoch(args.root,args.manifest,e)
        strict=read_plan_epoch(args.plan,args.plan_sha,e)
        for a,p,row in zip(native,strict,rows[e*21:(e+1)*21],strict=True):
            require(p["source_manifest_sha256"]==args.manifest and a["b04_sha256"]==p["b04_sha256"]
                    and row[:3]==[p["step"],a["native"]["augmented_tensors_sha256"],a["trace_sha256"]]
                    and row[6:]==[len(p["selected"]),a["b04"]["slots"],p["classes"][:5]+p["classes"][6:]],
                    "Input or budget drift")
    totals=tuple(sum(f(x) for x in rows) for f in (lambda x:x[6],lambda x:x[7],lambda x:bool(x[6])))
    require(src["recipe"]=="A0" and totals==COUNTS[seed], "Totals differ")
    payload=dict(seed=seed,manifest=args.manifest,plan=args.plan_sha,code=sha256(__file__),
                 roi=totals[0],slots=totals[1],active=totals[2],rows_sha256=digest(rows),shards=shards,
                 checked=len(rows),status="CPU_REPLAY_VERIFIED")
    if args.recovered:
        d=args.recovered
        rec=json.loads((d/"RECOVERY.json").read_bytes())
        done=json.loads((d/"DONE.json").read_bytes())
        policy=json.loads((d/"POLICY.json").read_bytes())
        require(rec["receipt_sha256"]==args.receipt_sha and rec["status"]=="PASS" and done["seed"]==seed
                and sha256(d/"DONE.json")==rec["done_sha256"] and sha256(d/"steps.jsonl")==done["steps_sha256"]
                and done["status"]=="TRAIN_COMPLETE" and done["arm"]=="pcss" and done["stage"]=="formal"
                and digest(policy)==done["policy_sha256"] and policy["plan_sha"]==args.plan_sha
                and policy["manifest"]==args.manifest, "Not the same formal arm")
        with (d/"steps.jsonl").open("rb") as f:
            for row,line in zip(rows,f,strict=True):
                actual=json.loads(line)
                require(row==[actual[k] for k in KEYS],f"Mismatch at U{row[0]}")
        payload.update(status="PASS_FORMAL_STEP_IDENTITIES",done=rec["done_sha256"],receipt=args.receipt_sha)
    write_json_exclusive(args.out,payload)
    print(json.dumps(payload))


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    sub=q.add_subparsers(dest="mode",required=True)
    one=sub.add_parser("capture")
    two=sub.add_parser("check")
    for p in (one,two):
        for key in ("root","plan","out"):
            p.add_argument("--"+key,required=True,type=Path)
        for key in ("manifest","plan-sha"):
            p.add_argument("--"+key,required=True)
    one.add_argument("--first",type=int,required=True)
    one.add_argument("--last",type=int,required=True)
    two.add_argument("--shard",nargs=2,action="append",required=True)
    two.add_argument("--recovered",type=Path)
    two.add_argument("--receipt-sha")
    a=q.parse_args()
    if a.mode=="capture":
        capture(a)
    else:
        require(bool(a.recovered)==bool(a.receipt_sha),"Recovery binding")
        check(a)
