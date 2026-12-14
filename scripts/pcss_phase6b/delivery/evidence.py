"""Assemble authenticated arm endpoints and the two-seed thesis contrasts. No model execution."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import re

from scripts.pcss_phase6b.analysis import compare, native_order
from scripts.pcss_phase6b.analysis.common import (
    ARMS, LABELS, ROLES, csv_out, digest, load_gt_rows, outdir, read, require, safe,
    save_json, sha256, spans)
from scripts.pcss_phase6b.analysis.reduce import inputs, summarize_metrics
from tools.pcss_v04 import pilot_report as pilot
from scripts.pcss_phase6b.p00.archive import RUN
from scripts.pcss_phase6b.rotation.scope import is_sha

PUBLIC = Path(__file__).resolve().parents[3]/"results/pcss_phase6b"
SLOTS = {1:(42,"j0"),2:(42,"j0"),3:(42,"j0"),4:(42,"j1"),5:(42,"pcss"),
         6:(142,"j0"),7:(142,"j1"),8:(142,"pcss")}
PREFIX = "e485da55701013052c6a8c248e216355d73a5e4c7e1178510deb944eeb4baad6"


def equal_csv(file, rows):
    with safe(file).open(encoding="utf-8-sig", newline="") as stream:
        actual = list(csv.DictReader(stream, strict=True))
    expect = [{k:"" if v is None else str(v) for k,v in row.items()} for row in rows]
    require(actual == expect and rows, "Public CSV drift at "+file.name)


def arm(root, task, pin):
    require(re.fullmatch(r"T0[1-8]",task) and is_sha(pin), "Unbound formal task")
    number = int(task[1:])
    seed, branch = SLOTS[number]
    label = ("c" if number<=3 else "d")+task[1:]
    directory, public = root/label, PUBLIC/label/"formal01"
    source = directory/"input01"
    batch = root/"_packages"/(label+"-formal-01")
    attested = read(batch/"VERIFIED.json")
    rec = read(source/"RECOVERY.json")
    require(sha256(safe(batch/"VERIFIED.json"))==rec["receipt_sha256"]==pin and
            attested["status"]=="VERIFIED" and attested["member_count"]==607 and
            attested["checkpoint_pt_members"]==41 and attested["npz_crc_checked"]==80 and
            rec["task"]==task and rec["files"]==525 and rec["archive_sha256"]==attested["sha256"],
            "Wrong archive or recovery")
    data = compare.load_summary(directory/"summary01")
    proof = data["proof"]
    require(read(public/"verification.json")==dict(proof,private_payload_sha256=digest(data))
            and proof["done_sha256"]==rec["done_sha256"] and proof["arm"]==branch and proof["seed"]==seed,
            "Reduction or task differs")
    start,done,epochs,checked = inputs(source,False,rec["done_sha256"])
    policy = read(source/"POLICY.json")
    arch = compare.architecture(proof)
    expected = {**checked,**native_order.validate(directory/"order01",rec["done_sha256"],40)}
    require(policy["task"]==task and policy["architecture"]==arch and policy["arm"]==branch
            and all(proof[k]==v for k,v in expected.items() if k!="architecture")
            and (start["prefix"] is None if number==1 else start["prefix"]["transfer_sha256"]==PREFIX)
            and proof["recipe"]==("S" if number==1 else "A0"), "Study protocol or order changed")
    logs = directory/"ancillary01"
    log = read(logs/"RECEIVED.json")
    claim = read(logs/"CLAIM.json")
    require(re.fullmatch("smoke[0-9]{2}",claim["trial"]), "Unknown engineering run")
    require(log["task"]==task and log["status"]=="PASS" and log["guard_rejections"]==0 and
            log["packets"]==4200 and log["done_sha256"]==rec["done_sha256"] and
            log["archive_receipt_sha256"]==pin and log["policy_sha256"]==done["policy_sha256"] and
            sha256(safe(logs/"CLAIM.json"))==log["claim_sha256"] and claim["formal_ordinal"]==number and
            claim["gate"]==log["gate_sha256"]==sha256(safe(directory/claim["trial"]/branch/"DONE.json")),
            "Supervisor or admission differs")
    begin, end = [safe(logs/"supervisor"/k).read_text("ascii").strip() for k in ("start","end")]
    clock = (datetime.fromisoformat(end)-datetime.fromisoformat(begin)).total_seconds()
    require(clock >= int(done["seconds"]), "Non-monotone supervisor")
    trajectory, classes, files = [], [], []
    for ev in epochs[4::5]:
        e,ck = ev["epoch"], ev["checkpoint"]
        for job in pilot.JOBS:
            role,mode = job.split("_")
            file = safe(source/"val"/f"validation_{e:03d}_{job}.json")
            document = read(file)
            require(sha256(file)==ev["val"][job]["sha256"], "Unsealed evaluation")
            summary = pilot.validate_val(document,ck,e,job,start["bindings"])
            overall, per_class = summarize_metrics(summary, role, mode, e)
            trajectory.append(overall)
            classes.extend(per_class)
            files.append(dict(epoch=e,job=job,checkpoint=ck["sha256"],state=ck["role_state_sha256"][role],
                         document=ev["val"][job]["sha256"],metrics=document["evaluation_sha256"],
                         archive=ev["predictions"]["roles"][role]["npz"]["sha256"] if mode=="STANDARD" else None))
    derived, best = spans(trajectory)
    require(derived==data["spans"] and best=={k:v["epoch"] for k,v in done["endpoint"]["best"].items()},
            "Endpoint selection drift")
    equal_csv(public/"trajectory.csv",trajectory)
    equal_csv(public/"classes.csv",classes)
    equal_csv(public/"spans.csv",derived)
    equal_csv(public/"receipts.csv",files)
    ops, groups = [], []
    for key, field, destination in (("points","points",ops),("strata","subsets",groups)):
        ordered = []
        for e in range(5,201,5):
            for role in ROLES:
                for name, ep in (("BEST",best[role]),("LAST",200)):
                    if ep == e:
                        ordered.extend(dict(role=role,span=name,epoch=e,**r)
                                       for r in data["cases"][role+"_"+name][field])
        equal_csv(public/(key+".csv"),ordered)
        destination.extend(ordered)
    endpoints, by_class = [], []
    for row in derived:
        if row["mode"]!="STANDARD":
            continue
        endpoints.append(row)
        for cl in LABELS:
            subset = [x for x in classes if x["mode"]=="STANDARD" and x["role"]==row["role"]
                      and x["label"]==cl and (x["epoch"]==row["epoch"] if row["epoch"] else x["epoch"]>=175)]
            require(len(subset)==row["points"],"Endpoint class count")
            by_class.append(dict(role=row["role"],span=row["span"],epoch=row["epoch"],label=cl,
                **{k:sum(v[k] for v in subset)/len(subset) for k in subset[0]
                   if k not in ("role","mode","epoch","label")}))
    identities = []
    for role in ROLES:
        for name in ("BEST","LAST"):
            e = best[role] if name=="BEST" else 200
            receipt, = [f for f in files if f["epoch"]==e and f["job"]==role+"_STANDARD"]
            identities.append(dict(role=role,span=name,**receipt))
    identity = dict(task=task,seed=seed,arm=branch,architecture=arch,recipe=proof["recipe"],init=proof["init"])
    budget = dict(**identity,start=begin,end=end,wall_seconds=clock,worker_seconds=done["seconds"],
        train_seconds=done["train_seconds"],val_seconds=sum(x["val_seconds"] for x in epochs[4::5]),
        allocated=proof["peak_allocated"],reserved=proof["peak_reserved"],predictions=proof["prediction_bytes"],
        state_bytes=done["endpoint"]["checkpoint"]["bytes"],archive_bytes=attested["archive_bytes"],
        members_bytes=attested["uncompressed_bytes"],updates=4200,active=proof["active"],roi=sum(proof["roi"]),
        slots=proof["normal_slots"],manifest=policy["manifest"],plan=policy["plan_sha"],
        gate=claim["gate"],policy_sha256=done["policy_sha256"],decision_sha256=policy["decision_sha256"],
        done_sha256=rec["done_sha256"],receipt_sha256=pin,archive_sha256=rec["archive_sha256"],
        reduction_sha256=sha256(public/"verification.json"))
    tables = {"endpoints":endpoints, "per_class":by_class, "operating":ops, "subsets":groups, "weights":identities}
    return budget, data, {k:[dict(**identity,**x) for x in rows] for k,rows in tables.items()}


def ensure_final(items, evidence, audit_path):
    report = read(evidence)
    require(report["status"] in ("PASS_DENSE_H200_FAIRNESS","PASS_FORMAL_FAIRNESS")
            and report["receipt_hashes_resupplied"] and [r["seed"] for r in report["seeds"]]==[42,142],
            "Need both authenticated trios")
    dense = report["status"]=="PASS_DENSE_H200_FAIRNESS"
    tasks = (["T03"] if dense else ["T02"])+["T04","T05","T06","T07","T08"]
    arch = "yolo26n-seg-dense" if dense else "yolo26n-seg"
    active = [a for t in report["seeds"] for a in t["arms"]]
    require([a["task"] for a in active]==tasks and len({a["receipt_sha256"] for a in active})==6
            and len({a["done_sha256"] for a in active})==6, "Changed task set")
    for group in report["seeds"]:
        require(group["recipe"]=="A0" and group["initialization"]=="B05" and group["prefix_sha256"]==PREFIX
                and group["clock_steps"]==4200 and group["val_jobs_per_arm"]==160
                and [a["arm"] for a in group["arms"]]==list(ARMS), "Unmatched frozen baseline")
        for r in group["arms"]:
            budget,data,_ = items[r["task"]]
            require(budget["seed"]==group["seed"] and budget["architecture"]==arch
                    and budget["manifest"]==group["manifest"] and data["proof"]["native_batches_and_traces"]==group["native_inputs"]
                    and all(budget[k]==r[k] for k in ("arm","done_sha256","receipt_sha256","policy_sha256",
                                                "decision_sha256","archive_sha256","slots","active"))
                    and data["proof"]["roi"]==r["roi"], "Trio and formal summary differ")
    audit = read(audit_path)
    require(audit["status"]=="BUDGET_MATCH_PARTIAL_STATIC_PROVENANCE" and audit["architecture"]==arch
            and [r["task"] for r in audit["logs"]]==["T05","T08"], "Static audit does not cover these J2 arms")
    rows = []
    for log in audit["logs"]:
        t = log["task"]
        static = items[t][0]
        replay = PUBLIC/("d"+t[1:])/"formal_replay01.json"
        check = read(replay)
        require(check["status"]=="PASS_FORMAL_STEP_IDENTITIES" and log["budget_steps_checked"]==check["checked"]==4200
                and check["seed"]==log["seed"]==static["seed"] and check["plan"]==log["plan_sha256"]==static["plan"]
                and check["manifest"]==log["native_sha256"]==static["manifest"]
                and check["receipt"]==log["receipt_sha256"]==static["receipt_sha256"]
                and check["done"]==log["done_sha256"]==static["done_sha256"]
                and check["rows_sha256"]==log["rows_sha256"]
                and all(check[k]==static[k] for k in ("active","roi","slots")), "Independent replay mismatch")
        rows.append(sha256(replay))
    return tasks, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-root", type=Path, required=True)
    p.add_argument("--arm", action="append", nargs=2, required=True, metavar=("TASK","RECEIPT"))
    p.add_argument("--out",type=Path)
    p.add_argument("--fairness",type=Path)
    p.add_argument("--audit",type=Path)
    p.add_argument("--gt",type=Path)
    args = p.parse_args()
    root = safe(args.index_root/RUN)
    items = {}
    for t,pin in args.arm:
        require(t not in items, "Repeated formal arm")
        items[t] = arm(root,t,pin)
        print("BOUND",t,items[t][0]["wall_seconds"],flush=True)
    if not args.out:
        require(not any((args.fairness,args.audit,args.gt)),"Check-only cannot claim joint evidence")
        return
    require(list(items)==[f"T{i:02}" for i in SLOTS] and args.fairness and args.audit and args.gt,
            "Final release needs all eight tasks and both audits")
    tasks, replay = ensure_final(items, safe(args.fairness), safe(args.audit))
    pairs = [(k,tasks[i+x],tasks[i+y]) for i in (0,3)
             for k,x,y in (("supcon",0,1),("pcss",1,2),("full",0,2))]
    table = load_gt_rows(safe(args.gt))
    dest = outdir(args.out)
    compare.compare({t:items[t][1] for t in tasks},pairs,table,dest/"contrasts")
    csv_out(dest/"costs.csv",[v[0] for v in items.values()])
    for name in items[tasks[0]][2]:
        csv_out(dest/(name+".csv"),[r for _,_,tables in items.values() for r in tables[name]])
    proof = dict(status="PASS_8_FORMAL_6_PAIRED",final=tasks,excluded_from_trio=sorted(set(items)-set(tasks)),
                 updates=8*4200, validation_receipts=8*160, prediction_archives=8*80,
                 windows_receipts={k:v[0]["receipt_sha256"] for k,v in items.items()},
                 fairness=sha256(args.fairness), exposure=sha256(args.audit), independent_replay=replay,
                 tables={f.relative_to(dest).as_posix():sha256(f) for f in sorted(dest.rglob("*.csv"))})
    save_json(dest/"EVIDENCE.json",proof)
    print(proof["status"],tasks)


if __name__=="__main__":
    main()
