"""Seed42 strict replay CPU audit. No training, no learned model, no original data paths."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

from scripts.pcss_phase6b.replay_s.ledger import read_manifest,read_member
from scripts.pcss_phase6b.replay_s.produce import plan_rows
from scripts.pcss_phase7.stages.inputs import BASE,P6,REPLAY
from tools.exp18.common import digest,require,sha256,write_json_exclusive
from .identity import load,PIN
from .assets import rgb_delta,verify_again
from .support import local_support,synthetic

NATIVE, PLAN = REPLAY[42]
ROOT = P6/"rs_a0_42_merged01"
PLAN_ROOT = P6/"rs_plan_a0_42_01"


def replay(compact,source):
    """Capture native Format's existing instance and semantic rasters without changing its return values."""
    from tools.pcss_phase3 import shuffled_audit as geo
    original = geo._native_operation
    captured = []

    def observe(step):
        operation = original(step)
        if step.operation=="Format":
            apply = operation.apply_instances
            def record(*args,**kwargs):
                output = apply(*args,**kwargs)
                captured.append((output["masks"][0].numpy().copy(),output["sem_masks"].numpy().copy()))
                return output
            operation.apply_instances = record
        return operation
    with patch.object(geo,"_native_operation",observe):
        trace = geo.native_geometry(compact,source)
    (mask,semantic), = captured
    return trace,mask,semantic


def project_delta(grid,trace):
    """Transfer original-grid evidence without random HSV or double registration."""
    import cv2
    import numpy as np
    from tools.exp17.engineering.augmentation import _valid_operation
    require(grid.shape==trace.original_hw,"A03 source grid")
    for op in trace.initial_resize:
        require(tuple(grid.shape)==tuple(op["input_hw"]),"Delta resize")
        grid = cv2.resize(grid,tuple(op["dsize"]),interpolation=cv2.INTER_NEAREST)
    for step in trace.steps:
        grid = _valid_operation(grid,step)
    require(grid.shape==(640,640),"Delta final grid")
    return grid.astype(np.float64)/3.


def bind_step(log,raw,strict,index,roster,edits):
    from tools.pcss_phase3 import shuffled_audit as geo
    from tools.pcss_v04 import train_packets as native
    from scripts.pcss_phase6b.replay_s.runtime import check_original
    check_original(log,raw,42,"A0")
    require(strict["step"]==log["native"]["step"] and strict["b04_sha256"]==log["b04_sha256"],
            "Mismatched D03 replay step")
    slots = sorted({r[2] for r in log["candidate_rows"] if r[0] in strict["selected"]})
    by_key = {r[0]:r for r in log["candidate_rows"]}
    require(len(slots)==log["b04"]["slots"],"N slot identity")
    contexts, instances = {}, []
    occupied = set()
    for i,key in enumerate(strict["selected"]):
        cohort = roster[key]
        if not cohort["Q2_candidate"]:
            continue
        _,_,slot,ordinal,_,cid=by_key[key]
        source = cohort["source"]
        compact = raw["traces"][slot]
        require(log["slots"][slot]==[source,compact["trace_sha256"]],"D03 compact trace")
        if slot not in contexts:
            trace, mask, semantic = replay(compact,source)
            valid = geo.valid_replay(geo.original_common(source,key),trace)
            polygons = native._full_polygons(trace,index.train[source],(640,640))
            delta = project_delta(edits[source],trace)
            contexts[slot]=(trace,mask,semantic,valid,polygons,delta)
        trace,mask,semantic,valid,polygons,delta=contexts[slot]
        target = trace.native_target_rows[ordinal]
        require(target["polygon_id"]==key and target["class_id"]==cohort["cls"]
                and target["mask_id"]==ordinal+1,"D03 owner")
        item=local_support(mask,semantic,ordinal,cohort["cls"],valid,polygons,key,delta,cohort["screen"]["bg_mae"])
        token = {(slot,j) for j in item["pixels"]}
        require(not occupied.intersection(token),"Duplicate D03 target cell")
        occupied.update(token)
        instances.append(dict(**item,key=key,cls=cohort["cls"],a=slot,n=slots.index(slot),ordinal=ordinal,
                              roi=i,candidate=cid,record=index.by_polygon[key]["record_sha256"]))
    return dict(step=strict["step"],plan=digest(strict),native=log["native"]["augmented_tensors_sha256"],
                trace=log["trace_sha256"],slots=slots,instances=instances)


def summarize(rows,roster):
    def stats(items):
        counts = Counter()
        for item in items:
            for k in ("native160","native80","owned","common","inside","other_excluded","geometric","changed"):
                counts[k]+=item[k]
        totals = {}
        for field in ("native80","geometric","changed"):
            active = [r for r in items if r[field]]
            totals[field] = dict(instances=len(active),zero=len(items)-len(active),
                                 single=sum(r[field]==1 for r in active),
                                 groups=len({roster[r["key"]]["group"] for r in active}),
                                 polygons=len({r["key"] for r in active}))
        return dict(candidates=len(items),cells=dict(counts),observations=totals)
    all_items = [i for r in rows for i in r["instances"]]
    used = [[i for i in r["instances"] if i["changed"]] for r in rows]
    require(len(rows)>0,"Empty D03 ledger")
    return dict(overall=stats(all_items),classes={str(c):stats([i for i in all_items if i["cls"]==c])
                for c in range(7)},active_steps=sum(bool(x) for x in used),
                active_n_slots=sum(len({i["n"] for i in x}) for x in used),
                active_polygon_exposures=sum(map(len,used)),peak_n=max(len({i["n"] for i in x}) for x in used),
                peak_cells=max(sum(i["changed"] for i in x) for x in used))


def execute(out,qual,first,last,guard):
    from tools.exp18 import data
    from tools.pcss_phase3 import shuffled_audit as geo
    from tools.pcss_v04 import train_packets as native
    import inspect
    from ultralytics.utils.loss import BCEDiceLoss
    import torch
    import torch.nn.functional as F

    geo.cv2.setNumThreads(1)
    torch.set_num_threads(1)
    require(synthetic()=="PASS_A03_SUPPORT_SYNTHETIC" and 'mode="nearest"' in inspect.getsource(BCEDiceLoss.forward),
            "Semantic transform changed")
    probe = torch.arange(160*160,dtype=torch.float32).reshape(1,1,160,160)
    require(torch.equal(F.interpolate(probe,(80,80),mode="nearest"),probe[:,:,::2,::2]),"Native nearest mapping")
    index = geo.INDEX = native._train_index()
    roster = load(qual,index)
    header = read_manifest(ROOT,NATIVE)
    cache = {}
    start = time.monotonic()
    deltas = rgb_delta(data.load_runtime_config(),index,roster,
                       [k for k,v in roster.items() if v["Q2_candidate"]],cache)
    require(len(deltas)==303,"D03 candidate frames")
    prep_s = time.monotonic()-start
    print("D03_ASSETS",len(cache),round(prep_s,3),flush=True)
    rows, epochs = [],[]
    for e in range(first-1,last):
        t=time.monotonic()
        raw = geo._replay_reference(geo.REPLAY,geo.REFERENCE,e)
        refs = read_member(ROOT,header,header["epochs"][e])
        selections = plan_rows(PLAN_ROOT,PLAN,e,header,NATIVE)
        epoch = [bind_step(ref,batch,selection,index,roster,deltas)
                 for ref,batch,selection in zip(refs,raw,selections,strict=True)]
        require(len(epoch)==21,"D03 epoch length")
        rows.extend(epoch)
        elapsed = time.monotonic()-t
        epochs.append(dict(epoch=e+1,digest=digest(epoch),seconds=elapsed))
        if (e+1)%10==0 or e==first-1:
            print("D03_EPOCH",e+1,round(elapsed,3),flush=True)
    verify_again(cache)
    require(not any(guard.events.values()) and not torch.cuda.is_initialized(),"TRAIN-only CPU scope")
    path=out/"support.jsonl.gz"
    with path.open("xb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",compresslevel=3,mtime=0) as f:
        for row in rows:
            f.write(json.dumps(row,sort_keys=True,allow_nan=False,separators=(",",":")).encode()+b"\n")
    summary=summarize(rows,roster)
    full=(first,last)==(1,200)
    if full:
        require(len(rows)==4200 and summary["overall"]["candidates"]==19050,"Incomplete D03 H200")
    return dict(status="PASS_D03_CPU_GEOMETRY" if full else "PARTIAL_D03_GEOMETRY",
                schema="P7_D03_SUPPORT_V1",qualification=PIN,native=NATIVE,plan=PLAN,steps=len(rows),
                support=sha256(path),epochs=epochs,assets=len(cache),asset_seconds=prep_s,
                summary=summary,model_updates=0,formal_authorized=False,TEST=0,VAL=0)


def main():
    from scripts.pcss_phase6b.b02.observer import ObservedGuard,prepare_font_cache
    from tools.exp18.guards import configure_cpu_environment
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--qual",type=Path,required=True)
    p.add_argument("--first",type=int,default=1)
    p.add_argument("--last",type=int,default=200)
    args=p.parse_args()
    out=args.out
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("PYTHONHASHSEED")=="42"
            and out.parent==BASE and out.resolve()==out and re.fullmatch("a03_[a-z0-9_]{1,25}",out.name)
            and not out.exists() and 1<=args.first<=args.last<=200, "New private CPU audit required")
    start=time.monotonic()
    cpu=time.process_time()
    out.mkdir()
    configure_cpu_environment(out,ipc=out/"ipc")
    prepare_font_cache(out)
    guard=ObservedGuard((out,),raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    with guard:
        receipt=execute(out,args.qual,args.first,args.last,guard)
    require(not any(guard.events.values()) and not guard.observed,"Scope trace")
    receipt.update(seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,
                   guard=guard.events,code={p:sha256(Path(__file__).with_name(p+".py"))
                   for p in ("d03","identity","assets","support")})
    stamp=write_json_exclusive(out/"SUPPORT.json",receipt)
    print(receipt["status"],stamp["sha256"],receipt["summary"]["overall"],receipt["seconds"],flush=True)


if __name__=="__main__":
    main()
