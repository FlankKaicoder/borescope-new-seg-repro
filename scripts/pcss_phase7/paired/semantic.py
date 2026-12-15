"""D03 TRAIN-local negative on the original semantic head, with the current A batch statistics."""
from contextlib import ExitStack
from types import MethodType
from unittest.mock import patch

from tools.exp18.common import require


def route(model):
    from torch import nn
    modules = {}
    prefix=tuple(f"model.{i}." for i in range(23))+("model.23.proto.feat_refine.","model.23.proto.semseg.")
    for name,module in model.named_modules():
        if name.startswith(prefix) and isinstance(module,nn.BatchNorm2d):
            require(module.track_running_stats and module.training, "D03 requires A TRAIN-mode tracked BN")
            modules[name]=module
    require(modules and sum(".semseg." in k for k in modules)==2, "Semantic route changed")
    return modules


def semantic_only(model,images,modules,statistics):
    import torch
    from torch.nn import functional as F
    from tools.pcss_phase5.model import PARENTS,PYRAMID_SHAPES
    from tools.pcss_v04.core import bn_buffers_bitwise_equal,bn_snapshot
    require(images.dtype==torch.float32 and images.is_cuda and images.shape[1:]==(3,640,640)
            and len(images)>0 and not images.requires_grad and set(modules)==set(statistics), "Sparse N contract")
    visited=[]
    before=bn_snapshot(model)

    def replay(name):
        def forward(module,x):
            visited.append(name)
            mean,var=statistics[name]
            require(mean.device==var.device==x.device and mean.dtype==var.dtype==torch.float32
                    and mean.shape==var.shape==(x.shape[1],) and not mean.requires_grad and not var.requires_grad,
                    "Detached A batch statistics")
            with torch.autocast(x.device.type,enabled=False):
                y=F.batch_norm(x.float(),mean,var,module.weight,module.bias,training=False,momentum=0.,eps=module.eps)
            return y.to(x.dtype)
        return forward

    with ExitStack() as stack:
        for name,module in modules.items():
            stack.enter_context(patch.object(module,"forward",MethodType(replay(name),module)))
        retained=set(model.save).union(PARENTS)
        cache,x=[],images
        for i in range(23):
            module=model.model[i]
            if module.f!=-1:
                x=cache[module.f] if isinstance(module.f,int) else [x if j==-1 else cache[j] for j in module.f]
            x=module(x)
            cache.append(x if i in retained else None)
        parents=[cache[i] for i in PARENTS]
        require([tuple(x.shape[1:]) for x in parents]==list(PYRAMID_SHAPES),"Pyramid mismatch")
        proto=model.model[23].proto
        feature=parents[0]
        for i,refine in enumerate(proto.feat_refine):
            feature=feature+F.interpolate(refine(parents[i+1]),scale_factor=2**(i+1),mode="nearest")
        logits=proto.semseg(feature)
    require(visited==list(statistics) and bn_buffers_bitwise_equal(before,bn_snapshot(model))
            and logits.shape==(len(images),7,80,80) and logits.requires_grad and torch.isfinite(logits).all(),
            "N updated BN, took unexpected route, or lost semantic gradients")
    return logits


def local_term(logits,meta):
    """The loss mean is over valid polygons after taking each polygon's mean over its surviving cells."""
    import torch
    from torch.nn.functional import softplus
    require(meta["n_count"]==len(logits) and len(meta["local"])==len(meta["keys"])>0,"Q2 denominator")
    indices,sizes=[],[]
    for item in meta["local"]:
        n=meta["n_slots"].index(item["n"])
        indices.extend((n*7+item["cls"])*6400+j for j in item["pixels"])
        sizes.append(item["changed"])
    require(len(indices)==sum(sizes)==len(set(indices)) and min(sizes)>0,"Duplicate or zero-area local target")
    idx=torch.tensor(indices,dtype=torch.long,device=logits.device)
    scores=logits.float().flatten().index_select(0,idx)
    pieces=softplus(scores).split(sizes)
    term=torch.stack([p.mean() for p in pieces]).mean()
    require(term.isfinite() and term.requires_grad,"Nonfinite semantic supervision")
    return term,dict(cells=len(indices),single=sum(n==1 for n in sizes),rois=len(sizes),
                     mean_logit=float(scores.detach().mean()),n_bn_unchanged=True)


def forward(original,torch,adapter,batch,regions,aux,arm,cfg,active,classes,*,pair,weight):
    from tools.pcss_phase5.model import _capture_a_statistics
    require(arm=="j0" and regions is None and aux is None and not active and not any(classes)
            and 0<weight<=8,"Local supervision requires an unmodified J0 A stream")
    model=adapter.model
    supplied,meta=pair
    modules=route(model) if meta["n_count"] else {}
    stats={}
    with ExitStack() as stack:
        for name,module in modules.items():
            stack.callback(module.register_forward_pre_hook(_capture_a_statistics(name,stats)).remove)
        result,pcss,total,weights=original(torch,adapter,batch,regions,aux,arm,cfg,active,classes)
    require(pcss is None and weights==dict(yolo=1.,supcon=0.,pcss=0.),"J0 baseline changed")
    term=None
    evidence=dict(cells=0,single=0,rois=0,mean_logit=None,n_bn_unchanged=None)
    if modules:
        with torch.autocast("cuda",dtype=torch.float16):
            logits=semantic_only(model,supplied["normal_images"].to("cuda"),modules,stats)
        term,evidence=local_term(logits,meta)
        total=total+weight*term
    require(bool(torch.isfinite(total)), "Invalid J0 plus local objective")
    evidence.update(loss=None if term is None else float(term.detach()),weight=weight,
                    n=meta["n_count"],classes=meta["classes"],sha256=meta["sha256"])
    return (result,pcss,total,dict(**weights,local=weight)),term,evidence
