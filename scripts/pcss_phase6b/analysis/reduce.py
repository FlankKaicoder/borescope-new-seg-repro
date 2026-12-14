"""Offline Phase 6 formal arm reduction. All inputs are existing Windows VAL receipts and step journals."""
import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from scripts.pcss_phase6b.engine import evaluation as val
from tools.pcss_v04 import pilot_report as pilot

from . import packed, native_order
from .common import (AP, ARMS, COUNTS, GT_SHA, LABELS, ROLES, PR, check_ap, csv_out, digest, gt_check, hit_stats,
                     label, load_gt_rows, outdir, point_rows, read, require, safe, save_json, sha256, spans)


def inputs(root, smoke, pin):
    if (root/"RECOVERY.json").is_file():
        recovered = read(root/"RECOVERY.json")
        require(recovered["status"]=="PASS" and (not pin or pin==recovered["done_sha256"]),
                "Recovery identity")
        pin = recovered["done_sha256"]
    start = read(root/"START.json")
    done = read(root/"DONE.json")
    if pin:
        require(sha256(root/"DONE.json")==pin, "External DONE binding")
    b = start["bindings"]
    n = 5 if smoke else 200
    require(start["arm"]==b["arm_id"]==done["arm"] in ARMS and start["seed"]==b["seed"]==done["seed"] in (42,142)
            and start["stage"]==b["stage"]==done["stage"]==("smoke" if smoke else "formal")
            and start["evaluator_sha256"]==val.EVALUATOR_SHA256 and done["status"]=="TRAIN_COMPLETE"
            and done["effective_updates"]==21*n and done["amp_skips"]==done["TEST"]==0
            and b["prediction_view"]=="one_to_many" and b["approval_sha256"]==done["policy_sha256"]
            and start["config_sha256"]==b["config_sha256"] and start["started_at"]==done["started_at"]
            and done["val_passes"]==4*n//5 and sha256(root/"START.json")==done["start_sha256"], "Ownership or stage")
    files = []
    for name in ("steps","epochs"):
        path = safe(root/(name+".jsonl"))
        require(sha256(path)==done[name+"_sha256"], "Journal digest")
        files.append([json.loads(line) for line in path.read_bytes().splitlines()])
    steps,epochs = files
    require(len(epochs)==n and len(steps)==n*21 and all(r["epoch"]==i and r["step"]==21*i
            for i,r in enumerate(epochs,1)), "Journal coverage")
    active = 0
    for i,r in enumerate(steps,1):
        active += int(r["active_rois"]>0)
        require(r["step"]==r["ema_updates"]==i and r["adamw_calls"]==1 and r["amp_skips"]==0
                and r["images"]==(28 if i%21==0 else 32) and r["class_exposures"]==r["selected_class_exposures"]
                and active==r["decoder_updates"] and pilot.is_sha(r["trace_sha256"])
                and pilot.is_sha(r["native_batch_sha256"]), "Step alignment")
    totals = [sum(r["class_exposures"][i] for r in steps) for i in range(6)]
    require(done["normal_slots"]==sum(r["normal_images"] for r in steps) and done["active"]==active
            and done["frozen_class_exposures"]==done["actual_class_exposures"]==totals, "Auxiliary coverage")
    pairs = digest([(r["native_batch_sha256"],r["trace_sha256"]) for r in steps])
    policy_checked = False
    architecture = None
    if (root/"POLICY.json").is_file():
        policy = read(root/"POLICY.json")
        require(digest(policy)==done["policy_sha256"] and digest(policy["config"])==start["config_sha256"]
                and (smoke or policy["native_sha256"]==pairs), "Policy mismatch")
        architecture = policy["architecture"]
        objective = "P6_DENSE_V8SEG_V1" if architecture == "yolo26n-seg-dense" else None
        require(architecture in ("yolo26n-seg", "yolo26n-seg-dense") and
                start.get("objective") == b.get("objective") == objective, "Unknown objective or topology")
        policy_checked = True
    if smoke:
        proof = read(root/"RESUME.json")
        require(sha256(root/"RESUME.json")==done["resume_sha256"] and proof["status"]=="PASS"
                and proof["continuous"]==proof["reloaded"] and proof["TEST"]==0, "Smoke resume evidence")
    return start, done, epochs, dict(stage=start["stage"], arm=start["arm"], seed=start["seed"], architecture=architecture,
        recipe=label(start["recipe"]), init="COCO" if start["from_fresh_coco"] else "B05", updates=n*21,
        native_state=start["initial_native_state_sha256"], native_batches_and_traces=pairs,
        adamw_signature=start["native_adamw_signature_sha256"], projection=start["initial_projection_sha256"],
        supcon=start["supcon_weight"], pcss=start["pcss_weight"], policy_checked=policy_checked,
        done_sha256=sha256(root/"DONE.json"), pinned=bool(pin), roi=totals, normal_slots=done["normal_slots"],
        active=active, prediction_bytes=done["prediction_bytes"], seconds=done["seconds"],
        train_seconds=done["train_seconds"], peak_allocated=done["peak_allocated_bytes"],
        peak_reserved=done["peak_reserved_bytes"], val_sha256=val.VAL_FILES_SHA, gt_sha256=GT_SHA)


def summarize_metrics(m, role, mode, epoch):
    fixed = m["fixed_counts"]["overall"]
    overall = dict(epoch=epoch,role=role,mode=mode)
    for field in AP:
        vals = [r[field] for r in m["per_class"]]
        avg = m[field.split("_")[0]+("_map50" if field.endswith("50") else "_map")]
        require(abs(sum(vals)/7-avg)<=1e-12, "Per-class AP mean")
        overall[field] = avg
        overall["no_tip_"+field] = sum(vals[:5]+vals[6:])/6
        for name,i in (("burn",0),("corrosion",6),("tip",5)):
            overall[name+"_"+field] = vals[i]
    overall.update({k:fixed[k] for k in COUNTS})
    overall.update({k:m[k] for k in PR})
    classes = []
    for i,r in enumerate(m["per_class"]):
        item = m["fixed_counts"]["per_class"][i]
        require(item["id"]==i==r["id"] and item["class"]==r["class"]==LABELS[i] and item["gt"]==r["support"],
                "Per-class identity")
        classes.append(dict(role=role,mode=mode,epoch=epoch,label=LABELS[i],
                            **{k:r[k] for k in AP+PR},**{k:item[k] for k in COUNTS}))
    require(all(sum(t[k] for t in classes)==overall[k] for k in COUNTS), "Per-class totals")
    return overall, classes


def prediction(root, epoch, role, m, table, deep=False, orders=None):
    directory = root/"predictions"
    stem = f"{epoch:03d}_{role}"
    side = read(directory/(stem+".json"))
    path = safe(directory/(stem+".npz"))
    # verify_epoch has just checked file hashes, role, checkpoint, native receipts, and sidecar.
    with zipfile.ZipFile(path) as z:
        schema = {"ap_box","ap_mask","receipt"} | {f"{i:03d}_"+k for i in range(154) for k in val.FIELDS}
        require(len(z.namelist())==len(schema) and set(z.namelist())=={k+".npy" for k in schema},
                "Private NPZ membership")
        def get(k):
            return np.lib.format.read_array(io.BytesIO(z.read(k+".npy")),allow_pickle=False)
        require(json.loads(str(get("receipt")))==side["receipt"], "Embedded receipt")
        rows = [{k:get(f"{i:03d}_"+k) for k in val.FIELDS} for i in range(154)]
        require(val._index(rows,deep=False)==side["images"], "Per-image SHA256 or coverage")
        if deep:
            for row in rows:
                packed.check(row)
        order=native_order.order_for(orders,stem,rows,path) if orders else None
        for domain in ("mask","box"):
            ap = check_ap(rows,m,domain,order)
            require(np.allclose(get("ap_"+domain),ap,atol=1e-12,rtol=0), "Stored 7x10 AP matrix")
    records = {str(r["image_id"]):r for r in rows}
    gt_check(records,table)
    counts,_ = hit_stats(records,.25)
    require(all(counts[k]==m["fixed_counts"]["overall"][k] for k in COUNTS), "Fixed point rematch")
    return records

def _verify_one(item):
    root,epoch,role,metrics,table,deep,chosen,orders = item
    records = prediction(root,epoch,role,metrics,table,deep,orders)
    return (epoch,role,chosen,point_rows(records,table) if chosen else None)


def reduce(root, table, out, private, smoke=False, pin=None, deep=False, workers=1, orders=None):
    require(not out.exists() and not private.exists() and not out.is_relative_to(root)
            and not private.is_relative_to(root) and not private.is_relative_to(out)
            and not out.is_relative_to(private) and out.resolve()==out and private.resolve()==private,
            "Need separate new public and private destinations")
    start,done,epochs,proof = inputs(root,smoke,pin)
    if orders:
        proof.update(native_order.validate(safe(orders),proof['done_sha256'],len(epochs)//5))
    bindings = start["bindings"]
    overview,classes,receipts = [],[],[]
    best = {}
    jobs = {}
    for event in epochs[4::5]:
        epoch,checkpoint = event["epoch"],event["checkpoint"]
        require(checkpoint["epoch"]==epoch and set(event["val"])==set(pilot.JOBS), "Boundary coverage")
        check = val.verify_epoch(root,epoch,deep=False)
        require(check==event["predictions"] and check["checkpoint_sha256"]==checkpoint["sha256"],
                "Prediction journal")
        marker = read(root/"val"/f"epoch_{epoch:03d}.json")
        require(marker["jobs"]==event["val"], "Boundary jobs")
        for job in pilot.JOBS:
            role,mode = job.split("_")
            ref = event["val"][job]
            path = safe(root/"val"/f"validation_{epoch:03d}_{job}.json")
            require(ref["file"]=="val/"+path.name and ref["bytes"]==path.stat().st_size and sha256(path)==ref["sha256"],
                    "Native VAL file")
            doc = read(path)
            require(doc["binding"]==read(root/"val"/f"begin_{epoch:03d}_{job}.json") and
                    doc["binding"]["val_files_sha256"]==val.VAL_FILES_SHA
                    and doc["binding"]["evaluator_sha256"]==val.EVALUATOR_SHA256, "Evaluator identity")
            m = pilot.validate_val(doc,checkpoint,epoch,job,bindings)
            overview_row,cls = summarize_metrics(m,role,mode,epoch)
            overview.append(overview_row)
            classes.extend(cls)
            jobs[epoch,role,mode] = m
            receipts.append(dict(epoch=epoch,job=job,checkpoint=checkpoint["sha256"],state=checkpoint["role_state_sha256"][role],
                                 document=ref["sha256"],metrics=doc["evaluation_sha256"],
                                 archive=check["roles"][role]["npz"]["sha256"] if mode=="STANDARD" else None))
            if mode=="STANDARD":
                fitness = m["box_map"] + m["mask_map"]
                if role not in best or best[role]["fitness"] <= fitness:
                    best[role] = dict(epoch=epoch,checkpoint=checkpoint,val_receipt=ref,fitness=fitness)
    require(done["endpoint"]["best"]==best and done["endpoint"]["checkpoint"]==epochs[-1]["checkpoint"]
            and done["endpoint"]["val"]==epochs[-1]["val"] and
            done["prediction_bytes"]==sum(x["predictions"]["bytes"] for x in epochs[4::5]), "Sealed endpoints")
    proof.update(jobs=len(overview),archives=len(overview)//2,all_archives_raster_checked=deep,
                 reduction="SMOKE_VERIFIED" if smoke else "FORMAL_VERIFIED")
    summaries, selections = ([],{}) if smoke else spans(overview)
    operating, strata, cases = [], [], {}
    work = []
    for event in epochs[4::5]:
        epoch = event["epoch"]
        for role in ROLES:
            chosen = [] if smoke else [name for name,v in (("BEST",selections[role]),("LAST",200)) if epoch==v]
            m = jobs[epoch,role,"STANDARD"]
            work.append((root,epoch,role,m,table,deep or smoke or bool(chosen),chosen,orders))
    from contextlib import nullcontext
    from concurrent.futures import ProcessPoolExecutor
    require(1<=workers<=6,"Bounded worker count")
    with (ProcessPoolExecutor(max_workers=workers) if workers>1 else nullcontext()) as pool:
        results = pool.map(_verify_one,work) if pool else map(_verify_one,work)
        for item,(epoch,role,chosen,evidence) in zip(work,results,strict=True):
            require((epoch,role,chosen)==(item[1],item[2],item[6]),"Prediction task mismatch")
            for name in chosen:
                head = dict(role=role,span=name,epoch=epoch)
                operating.extend(dict(**head,**x) for x in evidence["points"])
                strata.extend(dict(**head,**x) for x in evidence["subsets"])
                cases[role+"_"+name] = evidence
            if role == ROLES[-1]:
                print("VERIFIED",epoch,flush=True)
    outdir(private)
    outdir(out)
    if not smoke:
        bundle=dict(proof=dict(proof),spans=summaries,cases=cases)
        save_json(private/"summary.json",dict(payload=bundle,sha256=digest(bundle)))
        csv_out(out/"trajectory.csv",overview)
        csv_out(out/"classes.csv",classes)
        csv_out(out/"spans.csv",summaries)
        csv_out(out/"points.csv",operating)
        csv_out(out/"strata.csv",strata)
        proof["private_payload_sha256"] = digest(bundle)
    csv_out(out/"receipts.csv",receipts)
    save_json(out/"verification.json",proof)
    print(proof["reduction"],len(overview),"jobs",flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("arm-root","gt","out","private"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--done-sha")
    cli.add_argument("--orders",type=Path)
    cli.add_argument("--workers", type=int, choices=range(1,7), default=1)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--deep",action="store_true",help="Also reconstruct masks and TP in all intermediate epochs")
    args = cli.parse_args()
    reduce(safe(args.arm_root), load_gt_rows(args.gt), args.out.absolute(), args.private.absolute(),
           args.smoke,args.done_sha,args.deep,args.workers,args.orders)


if __name__=="__main__":
    main()

