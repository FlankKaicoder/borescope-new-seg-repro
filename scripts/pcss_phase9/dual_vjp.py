"""Separate multi-output reverse pass. No change to training loss or parameter gradients."""
import math
import torch
from .calibration import ROUTES
from .gradients import domains,norms,dot,parameters
from .policy import require
from .state import group


def coefficients(arm,active,parts,weights):
    wanted={'Y':1.}
    for route in ROUTES[arm]:
        axis=0 if route in ('S0','S1') else 1
        if active[axis]:
            wanted[route]=weights[axis]
    require(set(wanted)==set(parts) and len(wanted)==1+sum(active)
            and all(math.isfinite(w) and w>0 for w in wanted.values()),'loss routes')
    return wanted


def component(params,grads,scale):
    return {n:g.detach().float()/scale for n,g in zip(params,grads,strict=True) if g is not None}


def independent(a,parts,w,scale,precision):
    """Supply cotangents at the unaggregated losses, independently of total() and its backward."""
    from tools.pcss_phase2.dynamic import _isolated_precision_hooks
    from contextlib import nullcontext
    params=parameters(a.model)
    names=list(w)
    require(all(p.grad is None for p in a.model.parameters()) and math.isfinite(scale) and scale>0,
            'dirty independent VJP')
    with _isolated_precision_hooks(precision) if precision else nullcontext() as hooks:
        grads=torch.autograd.grad(tuple(parts[k] for k in names),tuple(params.values()),
                 grad_outputs=tuple(torch.full_like(parts[k],scale*w[k]) for k in names),
                 allow_unused=True,retain_graph=True)
        if hooks is not None:
            require(set(hooks)=={'conv_fp32','recast'},'independent hook topology')
    require(all(p.grad is None for p in a.model.parameters()),'multi-output mutated .grad')
    return component(params,grads,scale)


def compare(actual,reference,denominator=None,*,layers=False):
    require(set(actual)==set(reference) and bool(actual),'independent topology mismatch')
    delta={k:v-reference[k] for k,v in actual.items()}
    err=norms(delta)
    aa,bb,ab=norms(actual),norms(reference),dot(actual,reference)
    ref=denominator or bb
    require(set(ref)==set(err) and all(math.isfinite(v) for d in (aa,bb,ab,err,ref) for v in d.values()),
            'nonfinite comparison')
    out=dict(error=err,actual=aa,reference=bb,denominator=ref,
             ratio={d:v/ref[d] if ref[d]>0 else None for d,v in err.items()},
             cosine={d:ab[d]/(v*bb[d]) if v*bb[d]>0 else None for d,v in aa.items()},
             exact=all(v==0. for v in err.values()))
    if layers:
        groups={}
        for k,v in delta.items():
            layer='.'.join(k.split('.')[:2]) if group(k)==2 else k.split('.')[0]
            if 'proto' in domains(k):
                layer='model.23.proto.cv2'
            groups.setdefault(layer,[]).append(v.double().square().sum())
        out['layer_error']={k:float(torch.stack(t).sum().sqrt()) for k,t in groups.items()}
    return out


def component_scale(vectors,w):
    by={k:norms(vectors[k]) for k in w}
    ds={d for values in by.values() for d in values}
    return {d:sum(abs(w[k])*by[k].get(d,0.) for k in w) for d in ds}
