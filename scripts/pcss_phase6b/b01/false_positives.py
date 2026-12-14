"""Fixed FP attribution and bright-green device overlay proximity screen on approved VAL copies."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from scripts.pcss_phase6.collect import VAL
from .compare import match, require, save, unpack, EXPECTED, plan


def overlay(image, shape, ratio_pad):
    # No model output or annotation enters the overlay screen.
    a = np.asarray(image.convert("RGB"), dtype=np.int16)
    r,g,b = a.transpose(2,0,1)
    signal = (g >= 125) & (g-r >= 70) & (g-b >= 70)
    h,w = g.shape
    y,x = np.mgrid[:h,:w]
    header = (y < h*.13)
    footer = y >= .9*h
    left = (x < w*.28) & (y > h*.68)
    right = (x > w*.70) & (y > h*.72)
    upper = ((x > w*.8) | (x < w*.25)) & (y < h*.36)
    # Green status graphics can be sparse after compression. Require a minimum local signal.
    support = np.zeros((h,w), bool)
    for region in [header,footer,left,right,upper]:
        if (signal & region).sum() >= 15:
            support |= signal & region
    if not support.any():
        return None
    full = np.zeros(shape, np.uint8)
    (sy,sx), (l,t) = ratio_pad
    dw,dh = round(w*sx),round(h*sy)
    block = Image.fromarray(support.astype(np.uint8)*255).resize((dw,dh),Image.Resampling.BOX)
    full[int(t):int(t)+dh,int(l):int(l)+dw] = np.asarray(block)
    # Max-pool to the native stride-4 raster, then dilate by 2 raster cells.
    packed = full.reshape(160,4,160,4).max(axis=(1,3))
    return np.asarray(Image.fromarray(packed).filter(ImageFilter.MaxFilter(5)))>0


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    payload = (args.inputs/"val.json").read_bytes()
    require(sha256(payload).hexdigest()==VAL, "VAL population")
    roster = {}
    for row in json.loads(payload)["entries"]:
        k = row["image"]
        rel = Path(k["path"])
        require(len(rel.parts)==3 and rel.parts[:2]==("images","val"),"VAL only")
        path = args.inputs/"val"/rel.name
        require(path.resolve()==path.absolute() and sha256(path.read_bytes()).hexdigest()==k["sha256"],"VAL input")
        roster[sha256(rel.stem.encode()).hexdigest()] = path
    require(len(roster)==154, "Incomplete VAL")
    overlays = {}
    results, fps = [], {}
    for arm, expected in EXPECTED.items():
        counts = Counter()
        annotations = {}
        with np.load(args.root/(arm+".npz"),allow_pickle=False) as archive:
            require(json.loads(str(archive["receipt"]))["evaluation_sha256"]==plan()[arm]["evaluation_sha256"],
                    "Wrong capture")
            for i in range(154):
                d = {k: archive[f"{i:03d}_"+k] for k in ("image_id","pred_cls","target_cls","mask_iou","box_iou",
                     "conf","pred_mask_shape","pred_mask_bits","gt_mask_shape","gt_mask_bits","net_shape","ratio_pad")}
                image = str(d["image_id"])
                require(image in roster and image not in annotations, "Membership")
                if image not in overlays:
                    with Image.open(roster[image]) as im:
                        overlays[image] = overlay(im, tuple(d["net_shape"]),d["ratio_pad"])
                zone = overlays[image]
                ids = np.flatnonzero(d["conf"]>=.25)
                correct = set(match(d,ids).values())
                masks = unpack(d,"pred").astype(bool)
                gt = unpack(d,"gt").astype(bool).any(axis=0)
                annotations[image] = len(ids)-len(correct)
                if zone is not None:
                    counts["images_with_signal"] += 1
                    counts["images_signal_touches_gt"] += int((zone & gt).any())
                for j in ids:
                    tag = "tp" if j in correct else "fp"
                    counts[tag] += 1
                    if zone is not None:
                        counts[tag+"_on_screened_images"] += 1
                        hit = masks[j] & zone
                        counts[tag+"_touch"] += int(hit.any())
                        counts[tag+"_majority"] += int(hit.sum()>.5*masks[j].sum())
                    if tag=="tp":
                        continue
                    same = d["target_cls"] == d["pred_cls"][j]
                    mi, bi = d["mask_iou"][:,j], d["box_iou"][:,j]
                    if (same & (mi>=.5)).any():
                        reason = "duplicate_or_conflict"
                    elif (~same & (mi>=.5)).any():
                        reason = "class_mismatch"
                    elif (same & (bi>=.5)).any():
                        reason = "box_only"
                    elif (mi>=.1).any():
                        reason = "partial_overlap"
                    else:
                        reason = "no_mask_iou_ge_10"
                    counts[reason] += 1
        require((counts["tp"],counts["fp"]) == expected[:2],"Operating count")
        fields = ("tp","fp","duplicate_or_conflict","class_mismatch","box_only","partial_overlap",
                  "no_mask_iou_ge_10","images_with_signal","images_signal_touches_gt",
                  "fp_on_screened_images","fp_touch","fp_majority","tp_on_screened_images","tp_touch","tp_majority")
        results.append(dict(arm=arm,**{k:counts[k] for k in fields}))
        fps[arm] = annotations
    save(args.out/"fp_screen.csv",results)
    deltas = []
    for a,b in (("j0","j1"),("j1","pcss"),("j0","pcss")):
        diff = np.asarray([fps[b][key]-fps[a][key] for key in roster])
        deltas.append(dict(before=a,after=b,fewer_images=int((diff<0).sum()),more_images=int((diff>0).sum()),
                          equal_images=int((diff==0).sum()),reduction=int(-diff[diff<0].sum()),
                          increase=int(diff[diff>0].sum()),net=int(diff.sum())))
    save(args.out/"fp_changes.csv",deltas)
    path = Path("results/pcss_phase5/seed42_h200_20261210/val_best_and_last.csv")
    with path.open(encoding="utf-8-sig",newline="") as stream:
        fields = ("arm","endpoint","epoch","role","native_mask_ap50_95","burn_mask_ap50_95",
                  "corrosion_mask_ap50_95","fixed_mask_tp","fixed_mask_fp","checkpoint_sha256","state_sha256")
        ema = [{k:r[k] for k in fields} for r in csv.DictReader(stream)
               if r["architecture"]=="yolo26" and r["role"]=="EMA" and r["mode"]=="STANDARD"]
    require(len(ema)==6,"Expected both EMA endpoints for all arms")
    save(args.out/"ema.csv",ema)


if __name__ == "__main__":
    main()
