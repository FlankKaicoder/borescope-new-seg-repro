"""Shared frozen VAL replay and endpoint operating points. NumPy only, no model imports or training."""
from collections import Counter
import csv
from hashlib import sha256 as hasher
import json
from pathlib import Path
import re

import numpy as np

from scripts.pcss_phase6.evaluation.paired import LABELS, GT_SHA, load_gt
from scripts.pcss_phase6b.b01 import compare as b01
from tools.exp18.common import digest, require, sha256

BASE = Path(__file__).resolve().parents[3]
HIST = BASE/"results/pcss_phase5/seed42_h200_20261210"
ROLES = ("MASTER","EMA")
MODES = ("STANDARD","FIXED")
ARMS = ("j0","j1","pcss")
SPANS = ("BEST","LAST","TAIL6")
COUNTS = ("gt","detections","box_tp","box_fp","box_fn","mask_tp","mask_fp","mask_fn")
AP = ("box_ap50","box_ap50_95","mask_ap50","mask_ap50_95")
PR = ("box_precision","box_recall","mask_precision","mask_recall")
FIELDS = tuple(prefix+key for key in AP for prefix in ("","no_tip_","burn_","corrosion_","tip_")) + COUNTS + PR
SUBSETS = (("all","all"), *((label,"all") for label in LABELS), ("Burn","tiny"), ("corrosion","large"),
           ("corrosion","medium"), ("Material missing","small"))


def safe(path):
    path = Path(path).absolute()
    require(not {"test","testing"}.intersection(k.casefold() for k in path.parts)
            and path.resolve(strict=True)==path, "Unexpected input location")
    return path


def read(path):
    return json.loads(safe(path).read_bytes())


def outdir(path):
    out = Path(path).absolute()
    require(out.resolve()==out and not {"test","testing"}.intersection(k.casefold() for k in out.parts),
            "Unsafe result location")
    out.mkdir(parents=True,exist_ok=False)
    return out


def save_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


def csv_out(path, rows):
    require(rows, "No records")
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def label(s):
    require(isinstance(s,str) and re.fullmatch("[A-Za-z0-9_-]{1,60}",s), "Unsafe public label")
    return s


def load_gt_rows(path):
    gt, groups = load_gt(safe(path))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        sizes = {(hasher(r["stem"].encode()).hexdigest(),int(r["gt_index"])):r["size_bin"]
                 for r in csv.DictReader(stream)}
    keys = sorted((i,n) for i in gt for n in gt[i])
    require(len(sizes)==len(keys)==296 and set(keys)==set(sizes), "GT roster")
    return gt,groups,sizes,keys


def ap_matrix(rows, domain, order=None):
    """Independent 7x10 native AP readback from kept post-NMS TP flags."""
    labels = np.concatenate([r["target_cls"] for r in rows])
    if order is None:
        order = np.argsort(-np.concatenate([r["conf"] for r in rows]))
    preds = np.concatenate([r["pred_cls"] for r in rows])[order]
    tp = np.concatenate([r["tp_m" if domain=="mask" else "tp"] for r in rows])[order]
    grid = np.linspace(0.,1.,101)
    out = np.zeros((7,10))
    for cls in range(7):
        n = int((labels==cls).sum())
        require(n>0, "Missing VAL class")
        good = tp[preds==cls].cumsum(0)
        if not len(good):
            continue
        precision = good / np.arange(1,len(good)+1)[:,None]
        recall = good / (n + 1e-16)
        for k in range(10):
            y = np.r_[1.,precision[:,k],0.,0.]
            envelope = np.maximum.accumulate(y[::-1])[::-1]
            x = np.r_[0.,recall[:,k],recall[-1,k],1.]
            out[cls,k] = np.trapezoid(np.interp(grid,x,envelope),grid)
    return out


def check_ap(rows, metrics, domain, order=None):
    a = ap_matrix(rows, domain, order)
    require(abs(float(a.mean())-metrics[domain+"_map"])<=1e-12 and
            abs(float(a[:,0].mean())-metrics[domain+"_map50"])<=1e-12, "Native AP mean")
    for i,r in enumerate(metrics["per_class"]):
        require(i==r["id"] and abs(float(a[i].mean())-r[domain+"_ap50_95"])<=1e-12
                and abs(float(a[i,0])-r[domain+"_ap50"])<=1e-12, "Native class AP")
    return a


def gt_check(records, group_table):
    gt,groups,sizes,keys = group_table
    require(set(records)==set(gt), "Image roster")
    for k,r in records.items():
        require(dict(zip(r["gt_ordinals"],r["target_cls"],strict=True))==gt[k]
                and len(gt[k])==len(r["gt_ordinals"]), "Per-image GT ordinals")
        r["group"] = groups[k]


def hit_stats(records, threshold):
    counts = Counter()
    keys = set()
    for image,d in records.items():
        ids = np.flatnonzero(d["conf"] >= threshold)
        for domain in ("mask","box"):
            pairs = b01.match(d,ids,domain)
            counts[domain+"_tp"] += len(pairs)
            counts[domain+"_fp"] += len(ids)-len(pairs)
            counts[domain+"_fn"] += len(d["target_cls"])-len(pairs)
            if domain=="mask":
                for g in pairs:
                    keys.add((image,int(d["gt_ordinals"][g])))
                for j in set(ids)-set(pairs.values()):
                    counts[int(d["pred_cls"][j])] += 1
        counts["detections"] += len(ids)
        counts["gt"] += len(d["target_cls"])
    return counts, keys


def membership(table, label_name, size):
    gt,groups,sizes,keys = table
    return [j for j,key in enumerate(keys) if label_name in ("all",LABELS[gt[key[0]][key[1]]])
            and size in ("all",sizes[key])]


def point_rows(records, table):
    """All ties enter together. Re-run native matching for every selected point, including zero detections."""
    curve = b01.frontier(records)
    curve.append(dict(conf_ge=float(np.nextafter(np.float32(1),np.float32(2))),tp=0,fp=0))
    selected = {}
    for target in (118,119,125):
        selected[f"nearest_{target}"] = min(curve,key=lambda v:(abs(v["tp"]-target),v["fp"],-v["conf_ge"]))
    for budget in (70,78,93):
        selected[f"max_tp_fp_le_{budget}"] = min((v for v in curve if v["fp"]<=budget),
                                                   key=lambda v:(-v["tp"],v["fp"],-v["conf_ge"]))
    selected["fixed"] = {"conf_ge":.25}
    selected["minimum_conf"] = {"conf_ge":.001}
    points, flags, subsets = [], {}, []
    _,groups,_,keys = table
    for point,choice in selected.items():
        counts, hits = hit_stats(records,choice["conf_ge"])
        if "tp" in choice:
            require((counts["mask_tp"],counts["mask_fp"])==(choice["tp"],choice["fp"]), "Tie or match drift")
        row = dict(point=point,conf_ge=choice["conf_ge"], **{k:counts[k] for k in COUNTS})
        row["recall"] = counts["mask_tp"]/296
        row["precision"] = counts["mask_tp"]/counts["detections"] if counts["detections"] else None
        row["exact_target"] = bool(counts["mask_tp"]==int(point.split("_")[-1])) if point.startswith("nearest") else None
        row.update(burn_fp=counts[0],corrosion_fp=counts[6])
        points.append(row)
        active = [int(k in hits) for k in keys]
        flags[point] = "".join(map(str,active))
        for cl,sz in SUBSETS:
            positions = membership(table,cl,sz)
            hit_idx = [j for j in positions if active[j]]
            subsets.append(dict(point=point,label=cl,size=sz,gt=len(positions),tp=len(hit_idx),
                                groups=len({groups[keys[j][0]] for j in positions}),
                                groups_hit=len({groups[keys[j][0]] for j in hit_idx})))
    return dict(points=points,subsets=subsets,flags=flags,distinct_score_count=len(curve)-1)


def spans(rows):
    out = []
    best = {}
    for role in ROLES:
        valid = [r for r in rows if r["role"]==role and r["mode"]=="STANDARD"]
        require(len(valid)==40, "Incomplete H200")
        selected = max(valid,key=lambda x:(x["box_ap50_95"]+x["mask_ap50_95"],x["epoch"]))
        best[role] = selected["epoch"]
        for mode in MODES:
            jobs = [r for r in rows if r["role"]==role and r["mode"]==mode]
            require([r["epoch"] for r in jobs]==list(range(5,201,5)), "Expected 40 scheduled evaluations")
            best_mask = max(jobs,key=lambda r:(r["mask_ap50_95"],r["epoch"]))
            for name in SPANS:
                group = (jobs[-6:] if name=="TAIL6" else
                         [r for r in jobs if r["epoch"]==(200 if name=="LAST" else best[role])])
                out.append(dict(role=role, mode=mode, span=name, epoch=group[-1]["epoch"] if len(group)==1 else None,
                                points=len(group),mask_peak_epoch=best_mask["epoch"],mask_peak_ap=best_mask["mask_ap50_95"],**{key:sum(r[key] for r in group)/len(group) for key in FIELDS}))
    return out,best

