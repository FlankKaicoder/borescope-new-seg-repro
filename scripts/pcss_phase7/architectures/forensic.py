"""TRAIN-only, disposable B04 replay of E145 and the U3072 finite-loss hold."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

from tools.exp18.common import digest,require,sha256,write_json_exclusive
from tools.pcss_phase5 import runtime as rt
from tools.pcss_v04 import pilot_run as io
from scripts.pcss_phase6b.b02.isolation import train_io
from scripts.pcss_phase6b.engine import initialize,worker
from scripts.pcss_phase6b.replay_s.stream import ReplayStream
from scripts.pcss_phase7.stages.inputs import P6,BASE,REPLAY
from scripts.pcss_phase7.engine.native import install

OWNER=BASE/"B04/formal/j0"
VOLUME=Path("/root/autodl-tmp/p7_b04_20261215/formal/j0")
PIN="746c5fc0f6de80b25859273436cc2e58178bb234c6302779c5f2bc638642e2d3"
BOUND={
    "POLICY.json":"3ad98ec59f0574f3a2a77984ed6444bbaba327f3b11ea9f128b970543f82fabf",
    "START.json":"9740a73fc8240c9428d50e14332c1c5fe7c4ab5cdcf7b27850201397e7d4b2ea",
    "epochs.jsonl":"ff3085128bda47dc4c8919a734c54ee65c2d5bba0b08154f1fc55e179b046804",
    "steps.jsonl":"2c5b7b6d26854cbfb2a11b04c157ac4b2ee3c0693f360e97c258f5daca27747d",
    "run/s02/HOLD.json":"3921965d1e607f98fe66a5408e4a4d861863dd57bcc2a959babb718d42fbdd0e"}
TARGET=3072


def inputs():
    require(all((OWNER/p).resolve(strict=True)==OWNER/p and sha256(OWNER/p)==pin for p,pin in BOUND.items())
            and not (OWNER/"DONE.json").exists(),"B04 journal or state changed")
    policy=io.json_read(OWNER/"POLICY.json")
    start=io.json_read(OWNER/"START.json")
    hold=io.json_read(OWNER/"run/s02/HOLD.json")
    epochs=worker.lines(OWNER/"epochs.jsonl")
    steps=worker.lines(OWNER/"steps.jsonl")
    require(policy["task"]=="B04" and policy["arm"]=="j0" and policy["config"]["seed"]==42 and
            policy["config"]["test_authorized"] is False and policy["manifest"]==REPLAY[42][0] and
            policy["implementation"]["bundle"]=="899b791d645dc7f9672ea5cb5f58015da66290195f40729f88993786ef0325e2"
            and start["bindings"]==worker.binding(policy,"formal") and len(epochs)==146 and
            hold["attempted_step"]==TARGET and hold["last_committed_step"]==len(steps)==TARGET-1 and
            hold["failure"]=="Nonfinite J1 yolo" and hold["adamw_calls"]==0 and
            epochs[144]["checkpoint"]["sha256"]==PIN and VOLUME.resolve(strict=True)==VOLUME,
            "Not the held Small execution")
    return policy,start,hold,epochs[144]["checkpoint"],steps


def summary(x):
    import torch
    x=x.detach()
    m=torch.isfinite(x)
    good=int(m.sum())
    z=x[m] if good<x.numel() else x
    return dict(shape=list(x.shape),dtype=str(x.dtype),bad=x.numel()-good,
                lo=float(z.min()) if good else None,hi=float(z.max()) if good else None)


def inspect_target(adapter,packet,selected,cfg,hold):
    import torch
    from tools.pcss_v04 import integration_cuda
    items=[]
    @torch.no_grad()
    def observe(key,t):
        if not isinstance(t,torch.Tensor) or not t.is_floating_point():
            return
        s=summary(t)
        if s["bad"] or key.startswith(("model.23.","loss.","einsum.","criterion.")):
            items.append(dict(key=key,**s))
    def branch_hook(name):
        @torch.no_grad()
        def collect(layer,args,output):
            if name.endswith(".bbox_loss") and len(args)>=9:
                observe(name+".scaled_positive",(args[0]*args[8])[args[6]])
            for i,x in enumerate(args):
                if isinstance(x,torch.Tensor) and x.is_floating_point():
                    items.append(dict(key=name+".input"+str(i),**summary(x)))
            for i,x in enumerate(output if isinstance(output,(list,tuple)) else [output]):
                observe(name+".out"+str(i),x)
        return collect
    def hook(name):
        def collect(layer,args,output):
            observe(name,output)
        return collect
    class Finite(Exception):
        pass
    def inspect(result):
        for key,value in result["native_parts"].items():
            observe("loss."+key,value)
        observe("loss.yolo",result["yolo"])
        finite(result)
        raise Finite()
    def dot(equation,*parts,**kw):
        result=einsum(equation,*parts,**kw)
        if isinstance(equation,str) and equation.replace(" ","")=="in,nhw->ihw":
            observe("einsum.mask",result)
            if items[-1]["bad"]:
                observe("einsum.coeff",parts[0])
                observe("einsum.proto",parts[1])
                with torch.no_grad(),torch.autocast("cuda",enabled=False):
                    ref=einsum(equation,*(x.detach().float() for x in parts),**kw)
                    items.append(dict(key="einsum.recomputed",outside=int((ref.abs()>65504).sum()),**summary(ref)))
        return result
    progress={}
    finite=integration_cuda.finite_loss
    einsum=torch.einsum
    with ExitStack() as stack:
        for name,module in adapter.model.named_modules():
            if isinstance(module,(torch.nn.Conv2d,torch.nn.BatchNorm2d,torch.nn.ConvTranspose2d)):
                stack.callback(module.register_forward_hook(hook(name)).remove)
        for branch in ("one2one","one2many"):
            criterion=getattr(adapter.model.criterion,branch)
            for field in ("bbox_loss","assigner","bce","bcedice_loss","bcedice_loss.bce","bcedice_loss.dice"):
                m=criterion
                for k in field.split("."):
                    m=getattr(m,k,None)
                if isinstance(m,torch.nn.Module):
                    stack.callback(m.register_forward_hook(branch_hook("criterion."+branch+"."+field)).remove)
        stack.enter_context(patch.object(integration_cuda,"finite_loss",inspect))
        stack.enter_context(patch.object(torch,"einsum",dot))
        try:
            rt.update(adapter,packet,"j0",cfg,TARGET,selected,progress=progress,smoke=False)
        except Finite:
            status="FINITE_BEFORE_BACKWARD"
        except ValueError as exc:
            require(str(exc)==hold["failure"],"Failure differs from archived U3072")
            status="REPRODUCED"
        else:
            raise AssertionError("No update permitted")
    require(progress.get("adamw_calls",0)==0 and adapter.ema.updates==TARGET-1 and
            all(p.grad is None for p in adapter.model.parameters()),"Unexpected update")
    return dict(status=status,observations=items,proto_same=progress["proto_cv2"]==hold["proto_cv2"],
                first_bad=next((x["key"] for x in items if x["bad"]),None))


def run(out, inspector=inspect_target):
    require(out.parent==BASE and re.fullmatch("b04_trace[0-9]{2}",out.name) and out.resolve()==out,"Diagnostic only")
    policy,start,hold,saved,steps=inputs()
    cfg=policy["config"]
    install(cfg)
    out.mkdir()
    os.chdir(io.set_scratch(out)/"tmp")
    import torch
    import torchvision
    guard=train_io(out)
    from ultralytics.utils.tal import TaskAlignedAssigner
    original=TaskAlignedAssigner._forward
    def gpu_only(self,scores,*args):
        require(scores.is_cuda,"No CPU TAL fallback")
        return original(self,scores,*args)
    with guard.scope(),patch.object(TaskAlignedAssigner,"_forward",gpu_only):
        adapter,ident=initialize.initialize("j0",cfg)
        require(all(start[k]==v for k,v in ident.items()),"Initialization drift")
        rt.restore(VOLUME,adapter,start["bindings"],saved)
        n=0
        with ReplayStream(P6/"rs_a0_42_merged01",REPLAY[42][0],out/"in","j0") as feed:
            for epoch in (146,147):
                rt.enter_epoch(adapter,epoch)
                for packet,selected in feed.epoch(epoch-1):
                    step=packet["source_step"]
                    require(step==3046+n,"Unexpected TRAIN order")
                    if step==TARGET:
                        trace=inspector(adapter,packet,selected,cfg,hold)
                        break
                    row=rt.update(adapter,packet,"j0",cfg,step,selected,progress={},smoke=False)
                    require(digest(worker.row_identity(row))==digest(worker.row_identity(steps[step-1])),
                            f"Prior trajectory changed at {step}")
                    n+=1
                    del packet,selected
                if epoch==146:
                    rt.close_epoch(adapter,epoch)
                    print("REPLAY E146",n,flush=True)
        require(n==26 and not any(guard.train.events.values()),"Incomplete TRAIN diagnostic")
        doc=dict(task="B04",stage="U3072_TRACE",checkpoint=PIN,identity=BOUND,updates_verified=n,
                 target_update=inspector is not inspect_target,formal_updates=0,TEST=0,VAL=0,**trace)
        print("TRACE",trace["status"],trace["first_bad"],write_json_exclusive(out/"TRACE.json",doc)["sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
