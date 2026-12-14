"""Offline descriptive comparisons across named, paired formal arms. NumPy only."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256 as hasher
import io
from pathlib import Path
from statistics import mean, median

import numpy as np

from scripts.pcss_phase6b.engine.evaluation import EVALUATOR_SHA256, VAL_FILES_SHA
from .common import (AP, ARMS, BASE, COUNTS, FIELDS, PR, GT_SHA, HIST, SUBSETS, ap_matrix, b01, csv_out,
                     digest, label, load_gt_rows, membership, outdir, point_rows, read, require, safe,
                     save_json, spans)

REF_PIN = "f15624283f377a0e4ad6d5a99c07c400b46b96da48700823fd95ce8058396c4b"
KINDS = dict(baseline=("j0","j0"), supcon=("j0","j1"), pcss=("j1","pcss"), full=("j0","pcss"))
COLUMNS = ("mask_ap50_95","no_tip_mask_ap50_95","burn_mask_ap50_95","corrosion_mask_ap50_95",
           "tip_mask_ap50_95","box_ap50_95","mask_ap50","mask_tp","mask_fp")


def architecture(proof):
    # These two verified immutable summaries predate the architecture field.
    prior = {"6ac7a79b42f45425100d9cc28c25e0e35f64e00b35adc23b5e39db6a471417f6",
             "70aa8e42b0f7061213eab98e308ab9eaa9e8b1bdbd65071bd12f8363e80b1bb5"}
    if proof.get("legacy") or proof["done_sha256"] in prior:
        require(proof.get("architecture","yolo26n-seg")=="yolo26n-seg", "Contradictory prior identity")
        return "yolo26n-seg"
    require(proof.get("architecture") in ("yolo26n-seg", "yolo26n-seg-dense"), "Unknown topology")
    return proof["architecture"]


def eligible(point, before, after):
    """Retain both rows for audit. Only pool exact matched TP targets."""
    if not point.startswith("nearest_"):
        return True
    target = int(point.removeprefix("nearest_"))
    for record in (before, after):
        require(record["exact_target"] is (record["mask_tp"] == target), "Invalid exact-match marker")
    return before["exact_target"] and after["exact_target"]


def ref_spans(arm):
    data = (HIST/"val_overall_by_epoch.csv").read_bytes().replace(b"\r\n",b"\n")
    require(hasher(data).hexdigest()==REF_PIN, "Historical table changed")
    rows = []
    for s in csv.DictReader(io.StringIO(data.decode())):
        if s["architecture"]!="yolo26" or s["arm"]!=arm:
            continue
        require(s["prediction_view"]=="one_to_many" and s["evaluator_sha256"]==EVALUATOR_SHA256
                and s["val_files_sha256"]==VAL_FILES_SHA, "Historical evaluation mismatch")
        r = dict(role=s["role"],mode=s["mode"],epoch=int(s["epoch"]))
        for prefix, historical in (("","native_"),("no_tip_","macro6_without_tip_curl_"),("burn_","burn_"),
                                   ("corrosion_","corrosion_"),("tip_","tip_curl_")):
            r.update({prefix+k:float(s[historical+k]) for k in AP})
        r.update({k:int(s["fixed_"+k]) for k in COUNTS})
        r.update({k:float(s["native_"+k]) for k in PR})
        rows.append(r)
    return spans(rows)


def reference(root, table, arm):
    summary, best = ref_spans(arm)
    records, meta = b01.load_one(root,arm,*table[:2])
    require(meta["epoch"]==best["MASTER"], "Unexpected historical endpoint")
    with np.load(root/(arm+".npz"), allow_pickle=False) as z:
        for domain in ("mask","box"):
            require(np.allclose(ap_matrix(list(records.values()),domain),z["ap_"+domain],rtol=0,atol=1e-12),
                    "B01 AP mismatch")
    checks = point_rows(records,table)
    target = BASE/"results/pcss_phase6b/b01/analysis01/operating.csv"
    with target.open(encoding="utf8",newline="") as f:
        old = [r for r in csv.DictReader(f) if r["arm"]==arm]
    require(len(old)==7, "B01 coverage")
    for row in old:
        pt, = [x for x in checks["points"] if x["point"]==row["point"]]
        require(all(pt[k]==int(row[src]) for k,src in (("mask_tp","tp"),("mask_fp","fp"),("box_tp","box_tp"),
                ("burn_fp","burn_fp"),("corrosion_fp","corrosion_fp"))) and pt["conf_ge"]==float(row["conf_ge"]),
                "B01 operating point drift")
    return dict(proof=dict(seed=42,arm=arm,recipe="A0",init="COCO",legacy=True,gt_sha256=GT_SHA,
                val_sha256=VAL_FILES_SHA, done_sha256=meta["sha256"]),spans=summary,cases={"MASTER_BEST":checks})


def load_summary(folder):
    data = read(safe(folder)/"summary.json")
    item = data["payload"]
    proof = item["proof"]
    require(digest(item)==data["sha256"] and proof["stage"]=="formal" and proof["reduction"]=="FORMAL_VERIFIED"
            and proof["gt_sha256"]==GT_SHA and proof["val_sha256"]==VAL_FILES_SHA and proof["jobs"]==160
            and proof["archives"]==80 and proof["arm"] in ARMS and proof["seed"] in (42,142)
            and len(item["spans"])==12 and len(item["cases"])==4, "Incomplete or unverified formal arm")
    require(not proof.get("legacy") and proof["policy_checked"] and proof["pinned"] and
            proof["all_archives_raster_checked"] and len(proof["orders_sha256"]) == 64, "Incomplete deep reduction")
    architecture(proof)
    return item


def paired_groups(a,b,table):
    require(len(a)==len(b)==296 and set(a+b)<=set("01"), "Expected paired binary outcomes")
    for cl,sz in SUBSETS:
        indices = membership(table,cl,sz)
        groups = [table[1][table[3][i][0]] for i in indices]
        size, before, after, gain, loss = Counter(),Counter(),Counter(),Counter(),Counter()
        for i,g in zip(indices,groups,strict=True):
            size[g] += 1
            x,y = int(a[i]),int(b[i])
            before[g] += x
            after[g] += y
            if x<y:
                gain[g] += 1
            if x>y:
                loss[g] += 1
        delta = [(after[g]-before[g])/size[g] for g in size]
        yield dict(label=cl,size=sz,gt=len(indices),groups=len(size),before_tp=before.total(),after_tp=after.total(),
                   before_hit_groups=sum(x>0 for x in before.values()),after_hit_groups=sum(x>0 for x in after.values()),
                   gain=gain.total(),loss=loss.total(),gain_groups=len(gain),loss_groups=len(loss),
                   groups_net_better=sum(x>0 for x in delta),groups_net_worse=sum(x<0 for x in delta),
                   groups_net_equal=sum(x==0 for x in delta),group_recall_mean_delta_pp=100*mean(delta),
                   group_recall_median_delta_pp=100*median(delta),instance_recall_delta_pp=100*(after.total()-before.total())/len(indices))


def pair_proof(kind, left, right):
    x, y = left["proof"],right["proof"]
    require(kind in KINDS and KINDS[kind]==(x["arm"],y["arm"]) and x["seed"]==y["seed"],
            "Use same-seed ordered J0-to-J0, J0-to-J1, J1-to-J2 or J0-to-J2 comparisons")
    legacy = bool(x.get("legacy") or y.get("legacy"))
    if kind!="baseline":
        require(architecture(x)==architecture(y), "Auxiliary arms differ in topology")
        require(x["init"]==y["init"] and x["recipe"]==y["recipe"], "Auxiliary contrast mixes base settings")
        if not legacy:
            require(all(x[k]==y[k] for k in ("native_batches_and_traces","native_state","adamw_signature")),
                    "Unmatched native inputs, weights or optimizer")
            if kind=="pcss":
                require(x["projection"]==y["projection"] and x["supcon"]==y["supcon"], "SupCon initial state")
    return dict(seed=x["seed"],kind=kind,control_recipe=label(x["recipe"]),candidate_recipe=label(y["recipe"]),
                control_architecture=architecture(x),candidate_architecture=architecture(y),
                control_init=label(x["init"]),candidate_init=label(y["init"]),
                alignment="HISTORICAL_AGGREGATE_ONLY" if legacy else
                ("BASE_CHANGE" if kind=="baseline" else "SAME_NATIVE_BATCHES_AND_STATE"))


def compare_pair(header,left,right,table):
    changes,operating,groups = [],[],[]
    for x in left["spans"]:
        y, = [r for r in right["spans"] if all(x[k]==r[k] for k in ("span","role","mode"))]
        row = dict(**header, span=x["span"],role=x["role"],mode=x["mode"],control_epoch=x["epoch"],
                   candidate_epoch=y["epoch"])
        row.update(control_mask_peak_epoch=x["mask_peak_epoch"],candidate_mask_peak_epoch=y["mask_peak_epoch"])
        for k in FIELDS:
            scale = 1 if k in COUNTS else 100
            row[k+("_delta" if scale==1 else "_delta_pp")] = scale*(y[k]-x[k])
        changes.append(row)
    for key in sorted(left["cases"].keys() & right["cases"].keys()):
        before,after = left["cases"][key],right["cases"][key]
        for a in before["points"]:
            b, = [pt for pt in after["points"] if pt["point"]==a["point"]]
            point = a["point"]
            head = dict(**header,endpoint=key,point=point,eligible_for_pool=eligible(point,a,b))
            op = dict(**head, control_threshold=a["conf_ge"],candidate_threshold=b["conf_ge"],
                      control_exact=a["exact_target"],candidate_exact=b["exact_target"],
                      tp_matched=a["mask_tp"]==b["mask_tp"])
            for k in ("mask_tp","mask_fp","box_tp","burn_fp","corrosion_fp"):
                op["control_"+k] = a[k]
                op["candidate_"+k] = b[k]
                op[k+"_delta"] = b[k]-a[k]
            operating.append(op)
            for r in paired_groups(before["flags"][point],after["flags"][point],table):
                if r["label"]=="all":
                    require(r["before_tp"]==a["mask_tp"] and r["after_tp"]==b["mask_tp"], "Sealed hit vector")
                groups.append(dict(**head,**r))
    return changes,operating,groups

def aggregate(rows, keys, metrics):
    buckets = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in keys)
        buckets[key].append(r)
    for key, bucket in buckets.items():
        require(len({r["seed"] for r in bucket})==len(bucket), "Multiple contrasts of same kind and seed")
        group = dict(zip(keys,key,strict=True))
        group.update(n_seeds=len(bucket),seeds="|".join(str(r["seed"]) for r in bucket))
        for metric in metrics:
            vals = [r[metric] for r in bucket]
            group[metric+"_mean"] = mean(vals)
            group[metric+"_min"] = min(vals)
            group[metric+"_max"] = max(vals)
            group[metric+"_positive"] = sum(v>0 for v in vals)
        yield group


def compare(arms,pairs,table,out):
    spans_out,ops,groups = [],[],[]
    for kind,x,y in pairs:
        require(x!=y and x in arms and y in arms, "Unknown comparison source")
        proof = pair_proof(kind,arms[x],arms[y])
        rows,points,paired = compare_pair(dict(**proof,before=x,after=y),arms[x],arms[y],table)
        spans_out.extend(rows)
        ops.extend(points)
        groups.extend(paired)
    scope = ("kind","control_recipe","candidate_recipe","control_init","candidate_init",
             "control_architecture","candidate_architecture")
    span_aggregate = list(aggregate(spans_out,(*scope,"span","role","mode"),
                      tuple(k+("_delta" if k in COUNTS else "_delta_pp") for k in COLUMNS)))
    op_aggregate = list(aggregate([r for r in ops if r["eligible_for_pool"]],(*scope,"endpoint","point"),
                        ("mask_tp_delta","mask_fp_delta","burn_fp_delta","corrosion_fp_delta")))
    group_aggregate = list(aggregate([r for r in groups if r["eligible_for_pool"]],(*scope,"endpoint","point","label","size"),
                           ("group_recall_mean_delta_pp","instance_recall_delta_pp","groups_net_better","groups_net_worse")))
    if out is not None:
        outdir(out)
        csv_out(out/"paired_spans.csv",spans_out)
        csv_out(out/"paired_operating.csv",ops)
        csv_out(out/"paired_groups.csv",groups)
        csv_out(out/"seed_spans.csv",span_aggregate)
        csv_out(out/"seed_operating.csv",op_aggregate)
        csv_out(out/"seed_groups.csv",group_aggregate)
        csv_out(out/"source_spans.csv",[dict(source=k,**r) for k,v in arms.items() for r in v["spans"]])
        save_json(out/"verification.json",dict(gt_sha256=GT_SHA, val_sha256=VAL_FILES_SHA, roles="MASTER & EMA",
                  pairs=pairs, references={k:dict(binding_sha256=v["proof"]["done_sha256"],legacy=bool(v["proof"].get("legacy")),
                    seed=v["proof"]["seed"],arm=label(v["proof"]["arm"]),endpoints=sorted(v["cases"])) for k,v in arms.items()}))
    return spans_out,ops,groups


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summary",action="append",default=[],help="Alias=private directory")
    cli.add_argument("--b01",type=Path, help="Optional legacy archive. Adds ref_j0, ref_j1, ref_pcss as needed")
    cli.add_argument("--gt",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--pair",action="append",required=True,help="baseline|supcon|pcss|full:before:after")
    args = cli.parse_args()
    require(not args.out.exists(), "Use an independent output directory")
    table = load_gt_rows(args.gt)
    pairs = []
    for pair in args.pair:
        kind,x,y = pair.split(":")
        pairs.append((label(kind),label(x),label(y)))
    needed = {a for _,x,y in pairs for a in (x,y)}
    arms = {}
    for s in args.summary:
        key,where = s.split("=",1)
        require(key in needed and key not in arms and not key.startswith("ref_"), "Unused or duplicated arm")
        arms[label(key)] = load_summary(Path(where))
    if args.b01:
        for a in ARMS:
            if "ref_"+a in needed:
                arms["ref_"+a] = reference(safe(args.b01),table,a)
    compare(arms,pairs,table,args.out.absolute())
    print("VERIFIED",len(pairs),"paired contrasts")


if __name__=="__main__":
    main()

