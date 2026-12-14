"""Recover exact per-image outcomes and attainable one-threshold operating points."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import tarfile

import numpy as np

from scripts.pcss_phase6.evaluation.paired import load_gt, LABELS
from scripts.pcss_phase6.evaluation.replay import plan, require
from tools.exp18.validation import native_match_identities

FOCUS = {(0, "tiny"): 31, (6, "medium"): 18, (6, "large"): 19, (3, "small"): 9}
EXPECTED = dict(j0=(125, 93, 131), j1=(119, 78, 127), pcss=(118, 70, 123))
RUN = dict(j0='j0_02', j1='j1_01', pcss='pcss_01')


def save(path, rows):
    rows = list(rows)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_one(root, arm, gt, groups):
    path = root / (arm + ".npz")
    with path.open('rb') as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    with tarfile.open(root / "run01" / (RUN[arm] + ".tar.gz")) as archive:
        log = archive.extractfile("capture.log").read().splitlines()
        require(archive.extractfile("exit").read().strip() == b"0" and
                log[-1].decode() == f"private_npz_sha256 {sha} bytes {path.stat().st_size}", "Transfer mismatch")
        reference = json.load(archive.extractfile("receipt/PAPER_VAL.json"))
    expected = plan()[arm]
    result = {}
    with np.load(path, allow_pickle=False) as data:
        rec = json.loads(str(data["receipt"]))
        require(rec == reference and rec["status"] == "PASS" and rec["split"] == "VAL" and rec["TEST"] == 0
                and rec["arm"] == arm and rec["role"] == "MASTER" and rec["epoch"] == int(expected["epoch"])
                and rec["checkpoint_sha256"] == expected["checkpoint_sha256"]
                and rec["role_state_sha256"] == expected["state_sha256"]
                and rec["formal_standard_val_receipt_sha256"] == expected["receipt_sha256"]
                and rec["evaluation_sha256"] == expected["evaluation_sha256"], "Receipt mismatch")
        for domain in ("box", "mask"):
            ap = data["ap_" + domain]
            require(ap.shape == (7, 10) and abs(ap.mean() - float(expected[domain + "_map"])) <= 1e-12,
                    "Native AP differs")
        keys = [k[4:] for k in data.files if k.startswith("000_")]
        for i in range(154):
            d = {key: data[f"{i:03d}_" + key] for key in keys}
            image = str(d["image_id"])
            mapping = dict(zip(d["gt_ordinals"], d["target_cls"], strict=True))
            require(image not in result and len(mapping) == len(d["gt_ordinals"]) and mapping == gt[image],
                    "GT correspondence")
            d["group"] = groups[image]
            result[image] = d
            p, g = len(d["conf"]), len(mapping)
            require(d["pred_xyxy"].shape == (p, 4) and d["gt_xyxy"].shape == (g, 4)
                    and d["raw_xywh_scores"].shape[1] == 11 and np.isfinite(d["raw_xywh_scores"]).all()
                    and d["ratio_pad"].shape == (2, 2) and np.all(d["conf"][:-1] >= d["conf"][1:])
                    and np.array_equal(d["conf"], d["raw_xywh_scores"][d["kept_anchor"], 4 + d["pred_cls"].astype(int)]),
                    "Postprocess identity")
            for domain, name in (("box", "tp"), ("mask", "tp_m")):
                flags, _ = native_match_identities(d["pred_cls"], d["target_cls"], d[domain+"_iou"], d["thresholds"])
                require(np.array_equal(flags, d[name]), "Native TP replay failed")
            gt_mask, pm = [unpack(d, k) for k in ("gt", "pred")]
            require(len(pm) == p and len(gt_mask) == g and np.array_equal(d["net_shape"] // 4, gt_mask.shape[1:]),
                    "Corrupt binary mask")
            for j, mask in enumerate(gt_mask):
                inter = np.logical_and(pm, mask).sum((1, 2))
                union = np.logical_or(pm, mask).sum((1, 2))
                require(np.allclose(inter / np.maximum(1, union), d["mask_iou"][j], rtol=0, atol=1e-6),
                        "Decoded mask IoU mismatch")
    require(set(result) == set(gt), "Missing GT")
    return result, dict(arm=arm, archive_bytes=path.stat().st_size, sha256=sha, images=len(result),
                        gt=sum(len(x["target_cls"]) for x in result.values()), epoch=rec["epoch"],
                        box_map=rec["box_map"], mask_map=rec["mask_map"], evaluation_sha256=rec["evaluation_sha256"])


def unpack(d, side):
    shape = d[side + "_mask_shape"]
    return np.unpackbits(d[side + "_mask_bits"], bitorder="little", count=int(np.prod(shape))).reshape(shape)


def match(d, ids, domain="mask"):
    # Recompute both native unique filters on the retained predictions each time.
    _, pairs = native_match_identities(d["pred_cls"][ids], d["target_cls"], d[domain + "_iou"][:, ids], [.5])
    return {g: int(ids[p]) for g, p in pairs[0]}


def frontier(records):
    events = defaultdict(dict)
    for key, d in records.items():
        scores = d["conf"]
        for i, s in enumerate(scores):
            events[float(s)][key] = i + 1
    states = {}
    hits = np.zeros(7, dtype=int)
    count = 0
    rows = []
    for s in sorted(events, reverse=True):
        for key, stop in events[s].items():
            d = records[key]
            old, n = states.get(key, (0, 0))
            count += stop - n
            pairs = match(d, np.arange(stop))
            now = np.bincount(d["target_cls"][list(pairs)].astype(int), minlength=7)
            hits += now - old
            states[key] = (now, stop)
        tp = int(hits.sum())
        rows.append(dict(conf_ge=s, tp=tp, fp=count-tp, recall=tp/296, burn=int(hits[0]), corrosion=int(hits[6])))
    return rows


def operating(records, curve, arm):
    selected = {}
    for target in (118, 119, 125):
        selected[f"nearest_{target}"] = min(curve, key=lambda v: (abs(v["tp"]-target), v["fp"], -v["conf_ge"]))
    for fp in (70, 78, 93):
        selected[f"max_tp_fp_le_{fp}"] = min((v for v in curve if v["fp"] <= fp),
                                               key=lambda v: (-v["tp"], v["fp"], -v["conf_ge"]))
    fixed = [v for v in curve if v["conf_ge"] >= .25][-1]
    selected["fixed"] = dict(fixed, conf_ge=.25)
    rows = []
    for name, row in selected.items():
        cnt = Counter()
        bins = defaultdict(set)
        box = 0
        for key, d in records.items():
            ids = np.flatnonzero(d["conf"] >= row["conf_ge"])
            pairs = match(d, ids)
            box += len(match(d, ids, "box"))
            for g in pairs:
                c = int(d["target_cls"][g])
                cnt["tp"] += 1
                cnt[c] += 1
                bins[c].add(d["group"])
            for j in set(ids) - set(pairs.values()):
                cnt["fp"] += 1
                cnt["fp", int(d["pred_cls"][j])] += 1
        require((row["tp"], row["fp"], row["burn"], row["corrosion"]) ==
                (cnt["tp"], cnt["fp"], cnt[0], cnt[6]), "Threshold count")
        if name == "fixed" and arm in EXPECTED:
            require((cnt["tp"], cnt["fp"], box) == EXPECTED[arm], "Historical Fixed not reproduced")
        rows.append(dict(arm=arm, point=name, **row, box_tp=box, burn_groups=len(bins[0]),
                         burn_fp=cnt["fp", 0], corrosion_groups=len(bins[6]), corrosion_fp=cnt["fp", 6]))
    return rows


def spatial(root, mode, base):
    directory = root / "spatial01"
    receipt = json.loads((directory/(mode+".json")).read_bytes())
    endpoint = plan()["pcss"]
    path = directory/(mode+".npz")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"] and
            receipt["checkpoint"] == endpoint["checkpoint_sha256"] and
            json.loads((directory/"DONE.json").read_bytes())["status"] == "PASS", "Spatial receipt")
    records = {}
    with np.load(path, allow_pickle=False) as z:
        for i in range(154):
            key = f"{i:03d}_"
            image = str(z[key+"image_id"])
            src = base[image]
            require(image not in records and np.array_equal(src["ori_shape"], z[key+"shape"]), "Spatial identity")
            bw, bh, l, t = z[key+"geometry"]
            h, w = src["ori_shape"]
            require(np.allclose(src["ratio_pad"], [[bh/h,bw/w],[l,t]], rtol=0, atol=1e-12), "Geometry")
            d = {k: src[k] for k in ("image_id", "gt_ordinals", "target_cls", "gt_mask_bits", "gt_mask_shape",
                                      "net_shape", "ori_shape", "group", "ratio_pad", "gt_xyxy")}
            det = z[key+"det"]
            require(np.all(det[:-1,4] >= det[1:,4]) and np.isfinite(det).all(), "Sorted detection")
            d.update(pred_mask_shape=np.array([len(det),160,160]), pred_mask_bits=z[key+"masks"],
                     pred_xyxy=det[:,:4], pred_cls=det[:,5], conf=det[:,4])
            pred = unpack(d,"pred")
            d["mask_iou"] = np.array([np.logical_and(pred,g).sum((1,2)) /
                                      np.maximum(1,np.logical_or(pred,g).sum((1,2))) for g in unpack(d,"gt")])
            d["box_iou"] = np.array([box_overlap(g, det[:,:4]) for g in d["gt_xyxy"]])
            records[image] = d
    require(set(records) == set(base), "Spatial membership")
    return records


def box_overlap(a, b):
    inter = np.maximum(0, np.minimum(b[:,2:], a[2:])-np.maximum(b[:,:2], a[:2])).prod(axis=1)
    return inter / np.maximum(1e-7, (b[:,2:]-b[:,:2]).prod(axis=1) + (a[2:]-a[:2]).prod() - inter)


def error(d, g, kept):
    cls = int(d["target_cls"][g])
    same = d["pred_cls"] == cls
    mask_hit = d["mask_iou"][g] >= .5
    box_hit = d["box_iou"][g] >= .5
    if np.any((same & mask_hit)[kept]):
        return "one_to_one_conflict"
    if np.any(same & mask_hit):
        return "low_score_mask"
    if np.any((~same & mask_hit)[kept]):
        return "other_class_mask"
    if np.any((same & box_hit)[kept]):
        return "box_only_at_fixed"
    if "raw_xywh_scores" in d:
        raw = d["raw_xywh_scores"]
        bbox = np.c_[raw[:,:2]-raw[:,2:4]*.5, raw[:,:2]+raw[:,2:4]*.5]
        hits = box_overlap(d["gt_xyxy"][g], bbox) >= .5
        if np.any(hits & (raw[:, 4+cls] >= .25)):
            return "raw_box_only_nms_or_cap"
        if np.any(hits & (raw[:, 4+cls] > .001)):
            return "raw_box_low_score"
        if np.any(hits & (raw[:,4:].max(axis=1) >= .25)):
            return "other_class_raw_box"
    if np.any((same & (d["box_iou"][g] >= .1))[kept]):
        return "partial_location"
    return "no_supported_location"


def analyze(records, arm, size):
    counts, unions, flags, seen = Counter(), [], {}, defaultdict(set)
    details = []
    for image, d in records.items():
        ids = np.flatnonzero(d["conf"] >= .25)
        pairs = match(d, ids)
        pm, gm = unpack(d, "pred").astype(bool), unpack(d, "gt").astype(bool)
        for g, cls in enumerate(d["target_cls"].astype(int)):
            gt = (image, int(d["gt_ordinals"][g]))
            s = size[gt]
            reason = "tp" if g in pairs else error(d,g,ids)
            flags[gt] = (g in pairs, cls, s, d["group"])
            for part in ((cls,s),(cls,"all")):
                counts[part,reason] += 1
                if g in pairs:
                    seen[part].add(d["group"])
            if cls == 6:
                # Pre-filter by overlap with this target only for the diagnostic union, never for detection.
                sub = ids[(d["pred_cls"][ids]==6) & (d["mask_iou"][g,ids] > 0)]
                union = pm[sub].any(axis=0)
                inter = int((union & gm[g]).sum())
                total = int((union | gm[g]).sum())
                single = float(d["mask_iou"][g,sub].max(initial=0))
                unions.append(dict(arm=arm, size=s, matched=int(g in pairs), pieces=len(sub),
                                   recall=inter/max(1,int(gm[g].sum())), precision=inter/max(1,int(union.sum())),
                                   iou=inter/max(1,total), best_single=single))
            details.append(dict(arm=arm, image=image, ordinal=gt[1], label=LABELS[cls], size=s, result=reason))
    rows = []
    for cls, level in [*((c,"all") for c in range(7)), *FOCUS]:
        data = {k: counts[(cls,level),k] for k in ("tp","one_to_one_conflict","low_score_mask","other_class_mask",
                "box_only_at_fixed","raw_box_only_nms_or_cap","raw_box_low_score","other_class_raw_box",
                "partial_location","no_supported_location")}
        n = sum(data.values())
        if level != "all":
            require(n == FOCUS[cls,level], "Strata")
        rows.append(dict(arm=arm,label=LABELS[cls],size=level,gt=n,tp_groups=len(seen[cls,level]),**data))
    union_rows = []
    for s in ("all", "tiny", "small", "medium", "large"):
        u = [r for r in unions if s == "all" or r["size"] == s]
        if not u:
            continue
        union_rows.append(dict(arm=arm, size=s, gt=len(u), any_overlap=sum(r["pieces"]>0 for r in u),
                               multi=sum(r["pieces"]>=2 for r in u),
                               union_crosses_50=sum(r["best_single"]<.5<=r["iou"] for r in u),
                               union_loses_50=sum(r["iou"]<.5<=r["best_single"] for r in u),
                               **{k: np.mean([r[k] for r in u]) for k in ("recall","precision","iou","best_single")}))
    return rows, union_rows, flags, details


def changes(a, b, left, right):
    for cls, s in [(-1,"all"), *((c,"all") for c in range(7)), *FOCUS]:
        gain, loss = Counter(), Counter()
        n = 0
        for gt, (x, c, size, group) in left.items():
            y, c2, size2, g2 = right[gt]
            require((c,size,group)==(c2,size2,g2),"GT mismatch")
            if cls not in (-1,c) or s not in ("all",size):
                continue
            n += 1
            if x != y:
                (gain if y else loss)[group] += 1
        yield dict(before=a, after=b, label="all" if cls==-1 else LABELS[cls], size=s, gt=n,
                   gain=gain.total(), loss=loss.total(), gain_groups=len(gain), loss_groups=len(loss),
                   net_positive_groups=len(gain-loss), net_negative_groups=len(loss-gain))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("gt", type=Path)
    cli.add_argument("private", type=Path)
    cli.add_argument("public", type=Path)
    args = cli.parse_args()
    gt, group = load_gt(args.gt)
    with args.gt.open(encoding="utf-8-sig", newline="") as f:
        sizes = {(hashlib.sha256(r["stem"].encode()).hexdigest(), int(r["gt_index"])): r["size_bin"]
                 for r in csv.DictReader(f)}
    args.private.mkdir(parents=True)
    args.public.mkdir(parents=True)
    info, points, strata, unions, flags, details = [], [], [], [], {}, []
    for arm in ("j0","j1","pcss","whole960","tile640"):
        if arm in EXPECTED:
            records, meta = load_one(args.root,arm,gt,group)
            info.append(meta)
            if arm == "pcss":
                base = records
        else:
            records = spatial(args.root,arm,base)
        curve = frontier(records)
        save(args.private/(arm+"_curve.csv"),curve)
        points.extend(operating(records,curve,arm))
        rows, union_rows, flags[arm], cases = analyze(records,arm,sizes)
        strata.extend(rows)
        unions.extend(union_rows)
        details.extend(cases)
        print(arm, len(curve), points[-1], flush=True)
    save(args.private/"outcomes.csv",details)
    save(args.public/"identity.csv",info)
    save(args.public/"operating.csv",points)
    save(args.public/"strata.csv",strata)
    save(args.public/"union.csv",unions)
    pairs = list(itertools.combinations(EXPECTED,2))+[("pcss","whole960"),("pcss","tile640")]
    save(args.public/"change.csv",itertools.chain.from_iterable(changes(a,b,flags[a],flags[b]) for a,b in pairs))


if __name__ == "__main__":
    main()
