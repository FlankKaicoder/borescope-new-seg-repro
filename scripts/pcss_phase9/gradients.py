"""Isolated FP32 TRAIN VJPs, domain L2 checks and one-step counterfactuals."""
import math
import torch
from .policy import require,CAL
from .state import group
EPS=CAL['eps']


def domains(k):
    i=group(k)
    if i!=2:
        return ('projection' if i==0 else 'decoder',)
    layer=int(k.split('.')[1])
    if layer<=10:
        return 'native','backbone'
    if layer<=16:
        return ('native','neck','p3') if layer==16 else ('native','neck')
    return ('native','proto') if '.proto.cv2.' in k else ('native','other')


def parameters(model):
    return {k:p for k,p in model.named_parameters() if p.requires_grad}


def norms(v):
    parts={}
    for k,t in v.items():
        s=t.double().square().sum()
        for d in domains(k):
            parts.setdefault(d,[]).append(s)
    return {d:float(torch.stack(z).sum().sqrt()) for d,z in parts.items()}


def dot(v,w):
    parts={}
    for k,t in v.items():
        if k in w:
            s=(t.double()*w[k].double()).sum()
            for d in domains(k):
                parts.setdefault(d,[]).append(s)
    return {d:float(torch.stack(z).sum()) for d,z in parts.items()}


def ratios(y,z,keys):
    yn,zn,prod=norms(y),norms(z),dot(y,z)
    for k in keys:
        require(k in prod and yn[k]>EPS and zn[k]>0,'non-estimable gradient '+k)
    return dict(y=yn,aux=zn,ratio={k:zn[k]/yn[k] for k in prod if yn[k]>EPS},
                cosine={k:prod[k]/(yn[k]*zn[k]) for k in prod if yn[k]>EPS and zn[k]>0})


def vjps(a,losses,precision):
    from tools.pcss_phase2.dynamic import _isolated_precision_hooks
    from tools.exp18.checkpoint import state_hash,_rng_for_safe_pickle
    params=parameters(a.model)
    bn=lambda:{k:v.detach().clone() for k,v in a.model.named_buffers() if 'running_' in k or 'num_batches' in k}
    before=bn()
    rng=state_hash(_rng_for_safe_pickle(native=True))
    scale=a.scaler.state_dict()
    out={}
    require(all(p.grad is None for p in a.model.parameters()),'pre-VJP grads')
    with _isolated_precision_hooks(precision) as hooks:
        for name,loss in losses.items():
            grads=torch.autograd.grad(loss*scale['scale'],list(params.values()),retain_graph=True,allow_unused=True)
            v={k:g.detach().float()/scale['scale'] for k,g in zip(params,grads,strict=True) if g is not None}
            require(set(hooks)==(set() if name in ('S0','S1') else {'conv_fp32','recast'}),'Proto VJP topology')
            hooks.clear()
            require(all(bool(z.isfinite().all()) for z in v.values()),'nonfinite gradient')
            aux={group(k) for k in v}
            required={2} if name=='Y' else {2,0 if name.startswith('S') else 1}
            require(aux==required,'head gradient leak')
            if name=='Y':
                require(set(v)=={k for k in params if group(k)==2} and len(v)==290,'native gradient coverage')
            else:
                require(sum(group(k)!=2 for k in v)==4 and not (name.startswith('S') and any('.proto.' in k for k in v)),
                        'unexpected auxiliary topology')
            out[name]=v
    require(all(p.grad is None for p in a.model.parameters()) and a.scaler.state_dict()==scale
            and state_hash(_rng_for_safe_pickle(native=True))==rng and
            all(torch.equal(t,before[k]) for k,t in bn().items()),'observer mutation')
    return out


def combine(vectors,coeff):
    out={}
    for n,w in coeff.items():
        if n not in vectors:
            continue
        for k,x in vectors[n].items():
            term=x*w
            if k in out:
                out[k].add_(term)
            else:
                out[k]=term
    return out


def reconstruct(actual,components,coeff):
    expected=combine(components,coeff)
    require(set(actual)==set(expected),'joint topology')
    err=norms({k:v-expected[k] for k,v in actual.items()})
    terms={n:norms(v) for n,v in components.items() if n in coeff}
    lim={k:1e-7+.01*sum(abs(coeff[n])*d.get(k,0) for n,d in terms.items()) for k in err}
    require(all(math.isfinite(x) and x<=lim[k] for k,x in err.items()),'domain joint L2 '+str((err,lim)))
    return dict(error=err,limit=lim)


def describe(vectors,weights):
    y=vectors['Y']
    records={}
    c={}
    for n,v in vectors.items():
        if n=='Y':
            continue
        kind='S' if n.startswith('S') else 'P'
        c[n]=weights[0 if kind=='S' else 1]
        rec=ratios(y,v,CAL['domains'][kind])
        rec['weighted']={k:r*c[n] for k,r in rec['ratio'].items()}
        records[n]=rec
    if len(c)==2:
        records['joint']=ratios(y,combine(vectors,c),CAL['domains']['joint'])
    return records
