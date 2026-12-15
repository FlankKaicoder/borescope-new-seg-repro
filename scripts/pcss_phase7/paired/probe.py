"""Metered paired L1. No VAL, checkpoint, formal update or selection metric."""
import argparse
import gc
import os
import time
from unittest.mock import patch

from scripts.pcss_phase7.stages.inputs import BASE,P6,PREFIX,REPLAY
from tools.exp18.common import require,write_json_exclusive,digest
from . import calibrate
from .install import d01_update,install,validate


def closure(adapter,rows,assignment,qual):
    from scripts.pcss_phase6b.engine.worker import snapshot,row_identity
    require(all(r["step"]==r["ema_updates"]==i and r["amp_skips"]==0 and r["adamw_calls"]==1
                for i,r in enumerate(rows,1)),"Invalid disposable clock")
    return dict(exposure=validate(rows,assignment,qual),prefix=[row_identity(r) for r in rows],
                post=snapshot(adapter,0),peak=max(r["peak_allocated_bytes"] for r in rows),
                reserved=max(r["peak_reserved_bytes"] for r in rows))


def boundaries(initial,ident,cfg,assignment,qual,out,update):
    """Deliberately compress two decoder transitions onto real U1..6, apart from the policy run."""
    import torch
    from tools.pcss_phase5 import runtime as rt
    from scripts.pcss_phase6b.replay_s.stream import ReplayStream
    from scripts.pcss_phase6b.engine.initialize import initialize
    from scripts.pcss_phase6b.engine.worker import snapshot,row_identity
    adapter,fresh=initialize("pcss",cfg)
    require(ident==fresh and initial==snapshot(adapter,0),"Switch test must start fresh")
    ids=(355,1649) if assignment["window"][0]==1 else (1777,2129)
    raw=calibrate.gather(qual,out/"strict",(4,5,*ids))
    peaks=[]
    for u in ids:
        packet=raw.pop(u)
        _,meta=qual.bind(packet,"Q0")
        torch.cuda.reset_peak_memory_stats()
        evidence=rt.diagnose(adapter,packet,"pcss",cfg)
        peaks.append(dict(step=u,roi=evidence["active_rois"],n=meta["n_count"],
                          peak=torch.cuda.max_memory_allocated(),evidence=evidence))
    require(peaks[0]["n"]==cfg["p7_supervision"]["budget"]["peak_n"] and
            peaks[1]["roi"]==cfg["p7_supervision"]["budget"]["peak_roi"] and
            snapshot(adapter,0)==initial,"D01 peak probes")
    rows=[]
    rt.enter_epoch(adapter,1)
    with ReplayStream(P6/"rs_a0_42_merged01",REPLAY[42][0],out/"native","j1") as feed:
        iterator=feed.epoch(0)
        try:
            for step,(packet,selected) in enumerate(iterator,1):
                active=step in (4,5)
                if active:
                    strict=raw.pop(step)
                    require(all(strict["evidence"][k]==packet["evidence"][k] for k in (
                        "native_batch_sha256","replay_trace_sha256")),"J1/Q0 donor drift")
                    packet,selected=strict,strict["selected_class_exposures"]
                # Only this isolated fixture replaces window membership. Step, A, LR, AdamW, and EMA are real.
                simulation=dict(assignment,window=[1,80] if active else [41,120])
                row=d01_update(update,adapter,packet,cfg,step,selected,qual,simulation,smoke=True,progress={})
                require(row["step"]==row["ema_updates"]==step and row["adamw_calls"]==1 and
                        row["decoder_updates"]==[0,0,0,1,2,2][step-1] and row["amp_skips"]==0,
                        "Compressed decoder lifecycle")
                rows.append(row)
                if step==6:
                    break
        finally:
            iterator.close()
    return dict(synthetic_membership_only=True,steps=[row_identity(r) for r in rows],
                peak=max([p["peak"] for p in peaks]+[r["peak_allocated_bytes"] for r in rows]),stress=peaks)


def execute(args):
    from tools.pcss_v04.pilot_run import set_scratch
    from scripts.pcss_phase7.engine.native import configure
    start=time.monotonic()
    out=BASE/args.task/f"l1_{args.version:02d}"
    require(out.resolve()==out and not out.exists(),"P7 fresh L1 directory only")
    out.mkdir(parents=True)
    os.chdir(set_scratch(out)/"tmp")
    import torch
    import torchvision
    from tools.pcss_phase5 import runtime as rt
    from tools.pcss_phase5.run import profile
    from scripts.pcss_phase6b.b02.isolation import train_io
    from scripts.pcss_phase6b.engine import initialize,prefetch
    from scripts.pcss_phase6b.engine.worker import snapshot
    from ultralytics.utils.tal import TaskAlignedAssigner
    cfg=configure(args.task,dict(profile(),recipe="A0",prefix=PREFIX,p7_task=args.task))
    guard=train_io(out)
    tal,original=TaskAlignedAssigner._forward,rt.update

    def gpu(this,scores,*other):
        require(scores.is_cuda,"CPU TAL fallback")
        return tal(this,scores,*other)

    with guard.scope(),patch.object(TaskAlignedAssigner,"_forward",gpu):
        assignment,qual=install(cfg)
        arm=assignment["arm"]
        adapter,ident=initialize.initialize(arm,cfg)
        initial=snapshot(adapter,0)
        d01=arm=="pcss"
        options=dict(workers=1,timeout=420,last_epoch=1)
        if d01:
            options.update(plan=P6/"rs_plan_a0_42_01",plan_sha=REPLAY[42][1])
        rows=[]
        with prefetch.ReplayPool(P6/"rs_a0_42_merged01",REPLAY[42][0],out/"in",arm,**options) as feed:
            if d01:
                packet,selected=feed.first_batch(0)
                require(snapshot(adapter,0)==initial,"Replay changed E0")
                rt.enter_epoch(adapter,1)
                rows.append(rt.update(adapter,packet,arm,cfg,1,selected,progress={},smoke=True))
            else:
                rt.enter_epoch(adapter,1)
                for i,(packet,selected) in enumerate(feed.epoch(0),1):
                    if i<=6:
                        rows.append(rt.update(adapter,packet,arm,cfg,i,selected,progress={},smoke=True))
                require([r["step"] for r in rows if r["local"]["n"]]==[5,6],"Need both empty and local updates")
            feed.assert_idle()
        summary=closure(adapter,rows,assignment,qual)
        del adapter,packet
        gc.collect()
        torch.cuda.empty_cache()
        stress=boundaries(initial,ident,cfg,assignment,qual,out,original) if d01 else None
    require(not any(guard.train.events.values()),"Blocked TRAIN access")
    doc=dict(status="PASS_L1",task=args.task,identity=ident,TEST=0,VAL=0,formal_updates=0,guard=guard.train.events,
             update=summary["prefix"][0],peak=max(summary["peak"],stress["peak"] if stress else 0),
             summary=summary,fixture=stress,seconds=time.monotonic()-start,supervision=digest(cfg["p7_supervision"]))
    print(doc["status"],write_json_exclusive(out/"L1.json",doc)["sha256"],doc["peak"],flush=True)


def main():
    import fcntl
    from scripts.pcss_phase7.engine.native import check_lease
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("D01","D03"))
    p.add_argument("version",type=int,choices=range(1,100))
    args=p.parse_args()
    check_lease()
    require(os.environ["PYTHONHASHSEED"]=="42","Seed42 only")
    with (BASE/"engine.lock").open("ab") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args)


if __name__=="__main__":
    main()
