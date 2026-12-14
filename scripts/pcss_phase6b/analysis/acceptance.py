"""Read-only acceptance against archived B01, with additional synthetic tied-confidence and sparse cases."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from .common import ARMS, b01, load_gt_rows, require
from .overview import build_row, render
from .compare import compare, reference, eligible, pair_proof


def synthetic():
    exact = dict(mask_tp=125,exact_target=True)
    close = dict(mask_tp=124,exact_target=False)
    require(eligible("nearest_125",exact,exact) and not eligible("nearest_125",exact,close)
            and not eligible("nearest_125",close,close) and eligible("fixed",close,close), "Target pooling")
    x = dict(seed=42,arm="j0",recipe="A0",init="B05",done_sha256="0"*64,architecture="yolo26n-seg")
    y = dict(x,architecture="yolo26n-seg-dense",done_sha256="1"*64)
    require(pair_proof("baseline",dict(proof=x),dict(proof=y))["candidate_architecture"]==y["architecture"],
            "Different baseline heads merged")
    try:
        pair_proof("supcon",dict(proof=x),dict(proof=dict(y,arm="j1")))
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched training heads accepted")
    threshold = np.float32(.90)
    a = dict(conf=np.array([threshold,threshold,.8]), target_cls=np.array([0]), pred_cls=np.array([0,0,0]),
             mask_iou=np.array([[.60,.85,.90]]))
    b = dict(conf=np.array([threshold]), target_cls=np.array([0]), pred_cls=np.array([0]), mask_iou=np.array([[.80]]))
    c = dict(conf=np.empty(0),target_cls=np.array([0]),pred_cls=np.empty(0),mask_iou=np.empty((1,0)))
    points = b01.frontier(dict(a=a,b=b,c=c))
    require(len(points)==2 and [(v["tp"],v["fp"]) for v in points]==[(2,1),(2,2)], "Partial confidence tie")
    d = dict(pred_cls=np.array([0,0]), target_cls=np.array([0,0]),mask_iou=np.array([[.7,.9],[.8,.3]]))
    require(b01.match(d,np.arange(1))=={1:0} and b01.match(d,np.arange(2))=={1:0,0:1},
            "Missing rematch")
    require(b01.match(a,np.arange(2))=={0:0}, "Native duplicate-filter ordering")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gt",type=Path,required=True)
    cli.add_argument("--b01",type=Path,required=True)
    args = cli.parse_args()
    synthetic()
    table = load_gt_rows(args.gt)
    arms = {a:reference(args.b01,table,a) for a in ARMS}
    rows = [build_row("ref_"+k,t) for k,t in arms.items()]
    require([x["fp_at_125"] for x in rows]==[73,98,91] and [x["tp_budget_93"] for x in rows]==[125,123,126]
            and render(rows).count("<table>")==3, "MASTER summary")
    expected = [("supcon","j0","j1"),("pcss","j1","pcss"),("full","j0","pcss")]
    spans,ops,groups = compare(arms,expected,table,None)
    require((len(spans),len(ops),len(groups))==(36,24,288), "Missing arms, spans or strata")
    point, = [r for r in ops if r["kind"]=="full" and r["point"]=="nearest_125"]
    require(point["mask_fp_delta"]==18 and point["tp_matched"], "Matched TP change")
    fixed, = [r for r in groups if r["kind"]=="full" and r["point"]=="fixed" and r["label"]=="all"]
    require((fixed["gain"],fixed["loss"],fixed["groups_net_better"],fixed["groups_net_worse"])==(16,23,7,17),
            "Historical paired attribution")
    # Duplicate aggregate fixtures under different dummy seeds solely to exercise the aggregation logic.
    second = {"dup_"+a:deepcopy(data) for a,data in arms.items()}
    for data in second.values():
        data["proof"]["seed"] = 142
    compare({**arms,**second},expected+[(kind,"dup_"+x,"dup_"+y) for kind,x,y in expected],table,None)
    try:
        compare({**arms,**second},[("full","j0","dup_pcss")],table,None)
    except ValueError:
        pass
    else:
        raise AssertionError("Mixed-seed negative control accepted")
    print("PASS B01 3 arms, 480 historical VAL rows, 420 AP cells, 21 historical operating points, "
          "36 span pairs, 24 working-point pairs, 288 group rows, tie, empty, reassignment and mixed-seed controls")


if __name__ == "__main__":
    main()

