"""D03 unit-gradient calibration. No optimizer, EMA, BN or RNG update survives a probe."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import time
from unittest.mock import patch

from scripts.pcss_phase7.a03.identity import PIN
from scripts.pcss_phase7.stages.inputs import BASE,P6,PREFIX,REPLAY
from tools.exp18.common import digest,require,sha256,write_json_exclusive
from .semantic import forward

SUPPORT_SHA = "f7cab610119861277e5ba48792e4cbefce8a63b5221b4bdbcbdd3794231aba82"
PROBES=(5,6,8,9,36,1775)
GROUPS=("backbone","p3","native_semseg")
CLOCKS=(0,199)


def aggregate(rows):
    require([(r["clock"],r["step"]) for r in rows]==[(c,s) for c in CLOCKS for s in PROBES],"D03 probe order")
    groups=[]
    for clock in CLOCKS:
        for domain in GROUPS:
            stats=[r["domains"][domain] for r in rows if r["clock"]==clock]
            norm=[v["unit_norm"] for v in stats]
            if domain=="p3" and all(v is None for v in norm):
                groups.append(dict(clock=clock,domain=domain,ratios=[],median=None))
                continue
            require(all(v is not None and math.isfinite(v) and v>=0 for v in norm),"Invalid local gradient graph")
            ratios=[v["unit_norm"]/v["native_norm"] if v["native_norm"]>1e-12 and v["unit_norm"]>0 else None
                    for v in stats]
            valid=[x for x in ratios if x is not None]
            require(len(valid)>=3 and all(math.isfinite(x) for x in valid),"Insufficient D03 gradient ratios")
            groups.append(dict(clock=clock,domain=domain,ratios=ratios,median=median(valid)))
    require(len({g["median"] is None for g in groups if g["domain"]=="p3"})==1,"Inconsistent D03 P3 path")
    R=max(g["median"] for g in groups if g["median"] is not None)
    return dict(groups=groups,unitR=R,coefficient=min(8.,.1/R))


def verify(doc):
    require(doc["status"]=="PASS_D03_CALIBRATION" and doc["qualification"]==PIN and doc["support"]==SUPPORT_SHA
            and doc["prefix"]==PREFIX["sha256"] and doc["native"]==REPLAY[42][0] and doc["plan"]==REPLAY[42][1]
            and doc["TEST"]==doc["VAL"]==doc["formal_updates"]==0 and not any(doc["guard"].values())
            and aggregate(doc["probes"])==doc["scale"],"D03 calibration identity")
    return doc["scale"]["coefficient"]


def packet_ids(qual):
    rows=qual.local
    active=[(r["step"],len({v["n"] for v in r["instances"] if v["changed"]}),
             sum(v["changed"] for v in r["instances"])) for r in rows if any(v["changed"] for v in r["instances"])]
    ids=sorted({r[0] for r in active[:4]}|{max(active,key=lambda x:x[k])[0] for k in (1,2)})
    require(tuple(ids)==PROBES,"Fixed D03 batch identity")


def gather(qual,out,ids=PROBES):
    from scripts.pcss_phase6b.replay_s.stream import ReplayStream
    from scripts.pcss_phase7.stages import stream
    stream.install()
    feed=ReplayStream(P6/"rs_a0_42_merged01",REPLAY[42][0],out,"pcss",
                      plan=P6/"rs_plan_a0_42_01",plan_sha=REPLAY[42][1])
    packets={}
    with feed:
        for epoch in sorted({(u-1)//21 for u in ids}):
            last=max(u for u in ids if (u-1)//21==epoch)
            iterator=feed.epoch(epoch)
            try:
                for packet,_ in iterator:
                    step=packet["source_step"]
                    if step in ids:
                        packets[step]=packet
                    if step==last:
                        break
            finally:
                iterator.close()
    require(tuple(packets)==tuple(ids),"Incomplete fixed replay")
    return packets


def native_packet(packet):
    ev=dict(packet["evidence"])
    for field in ("matching_sha256","normal_replay_sha256","target_bytes_sha256"):
        ev[field]=None
    return dict(packet,regions=None,auxiliary=None,selected_class_exposures=[0]*6,evidence=ev)


def measure(adapter,cfg,packet,qual,clock):
    import torch
    from tools.exp18.checkpoint import _restore_rng,_rng_for_safe_pickle
    from tools.pcss_phase5 import runtime as rt
    from scripts.pcss_phase6b.engine.worker import snapshot
    from scripts.pcss_phase7.stages.gradients import norm,cosine
    from scripts.pcss_phase7.stages.state import weights
    step=packet["source_step"]
    model=adapter.model
    before=snapshot(adapter,0)
    buffers=[(v,v.detach().clone()) for v in model.buffers()]
    rng=_rng_for_safe_pickle(native=True)
    original=adapter.precision.evidence
    require(all(p.grad is None for p in model.parameters()),"Unexpected gradients")
    try:
        model.criterion.updates=clock
        model.criterion.o2m=weights(clock)
        model.criterion.o2o=1.-weights(clock)
        current=rt.criterion_state(model,clock)
        torch.cuda.reset_peak_memory_stats()
        pair=qual.bind(packet,"Q2")
        batch,regions,aux,identity,classes,active,_=rt._batch(
            torch,native_packet(packet),"j0",[0]*6,packet["replay_evidence"]["native"]["images"])
        with adapter.precision as precision,rt._autograd_context(True):
            precision.begin_step(step)
            outputs,term,evidence=forward(rt._forward,torch,adapter,batch,regions,aux,"j0",cfg,active,classes,
                                          pair=pair,weight=1.)
            precision.forward_receipt(expect_normal=False)
            result,_,total,_=outputs
            require(term is not None,"Empty local probe")
            named={k:v for k,v in model.named_parameters() if any(k.startswith(rt.DOMAINS[g]) for g in GROUPS)}
            vectors=defaultdict(dict)
            for tag,scalar in (("native",result["yolo"]),("unit",term)):
                try:
                    grads=torch.autograd.grad(scalar,tuple(named.values()),retain_graph=True,allow_unused=True)
                    for domain in GROUPS:
                        selected=[v for k,v in zip(named,grads,strict=True) if k.startswith(rt.DOMAINS[domain])]
                        require(selected and (all(g is None for g in selected) or all(g is not None for g in selected)),
                                "Partial D03 connection")
                        vectors[domain][tag]=None if selected[0] is None else torch.cat(
                            [g.detach().float().reshape(-1) for g in selected])
                finally:
                    precision.evidence["a_backward"].clear()
            stats={d:dict(native_norm=norm(v["native"]),unit_norm=norm(v["unit"]),
                          cosine=cosine(v["unit"],v["native"])) for d,v in vectors.items()}
            total.backward()
            precision.backward_receipt(scale=1.)
            require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                    "D03 unscaled joint backward")
        return dict(step=step,clock=clock,criterion=current,batch=identity,domains=stats,local=evidence,
                    peak=torch.cuda.max_memory_allocated())
    finally:
        with torch.no_grad():
            for v,saved in buffers:
                v.copy_(saved)
        model.zero_grad(set_to_none=True)
        for k,v in before["criterion"].items():
            setattr(model.criterion,k,v)
        adapter.precision.evidence=original
        _restore_rng(rng)
        require(snapshot(adapter,0)==before,"Calibration changed initial state")


def execute(args):
    from tools.pcss_v04.pilot_run import set_scratch
    start=time.monotonic()
    args.out.mkdir()
    os.chdir(set_scratch(args.out)/"tmp")
    import torch
    import torchvision
    from scripts.pcss_phase7.a03.consume import Qualification
    from scripts.pcss_phase6b.b02.isolation import train_io
    from scripts.pcss_phase6b.engine.initialize import initialize
    from tools.pcss_phase5.run import profile
    from ultralytics.utils.tal import TaskAlignedAssigner
    cfg=dict(profile(),seed=42,decoder_seed=42,recipe="A0",prefix=PREFIX)
    guard=train_io(args.out)
    tal=TaskAlignedAssigner._forward
    def gpu_only(this,scores,*rest):
        require(scores.is_cuda,"CPU TAL fallback")
        return tal(this,scores,*rest)
    with guard.scope(),patch.object(TaskAlignedAssigner,"_forward",gpu_only):
        qual=Qualification(args.qual,42,support=args.support,support_sha=SUPPORT_SHA)
        packet_ids(qual)
        packets=gather(qual,args.out/"in")
        adapter,init=initialize("j0",cfg)
        probes=[]
        for clock in CLOCKS:
            for u,p in packets.items():
                probe=measure(adapter,cfg,p,qual,clock)
                probes.append(probe)
                print("D03_PROBE",clock,u,probe["peak"],flush=True)
    result=dict(status="PASS_D03_CALIBRATION",qualification=PIN,support=SUPPORT_SHA,prefix=PREFIX["sha256"],
                native=REPLAY[42][0],plan=REPLAY[42][1],start=init["initial_native_state_sha256"],
                TEST=0,VAL=0,formal_updates=0,guard=guard.train.events,probes=probes,scale=aggregate(probes),
                seconds=time.monotonic()-start,code={s:sha256(Path(__file__).with_name(s+".py"))
                for s in ("semantic","calibrate")})
    verify(result)
    print(result["status"],write_json_exclusive(args.out/"GATE.json",result)["sha256"],result["scale"],flush=True)


def main():
    import fcntl
    from scripts.pcss_phase7.engine.native import check_lease
    check_lease()
    p=argparse.ArgumentParser()
    for name in ("qual","support","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    require(os.environ["PYTHONHASHSEED"]=="42" and args.out.parent==BASE and args.out.resolve()==args.out
            and re.fullmatch("d03_cal_[a-z0-9_]{1,20}",args.out.name) and not args.out.exists(),"D03 path")
    with (BASE/"engine.lock").open("ab") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args)


if __name__=="__main__":
    main()
