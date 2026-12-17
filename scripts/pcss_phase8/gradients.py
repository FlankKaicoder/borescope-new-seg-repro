"""FP32 VJPs and isolated AdamW counterfactuals. Never touch live .grad or optimizer state."""
from collections import defaultdict
from copy import deepcopy
import math
from tools.exp18.common import require
from .calibration import DOMAINS,ramp,EPS


def domain(name):
    if name.startswith('model.'):
        layer=int(name.split('.')[1])
        if layer<=10:
            return 'backbone'
        if layer==16:
            return 'p3'
    if '.proto.cv2.' in name:
        return 'proto'
    return None


def gradients(native,aux,model,projection,scale):
    import torch
    require(native.ndim==aux.ndim==0 and native.isfinite() and aux.isfinite() and scale>=1,'loss scale')
    entries={k:p for k,p in model.named_parameters() if k.startswith('model.') and p.requires_grad}
    entries.update({'region_projection.'+k:p for k,p in projection.named_parameters()})
    params=list(entries.values())
    require(len(params)==446 and len({id(p) for p in params})==446,'projection and native topology')
    def vjp(loss):
        raw=torch.autograd.grad(loss*scale,params,allow_unused=True,retain_graph=True)
        return {k:g.detach().float()/scale for k,g in zip(entries,raw,strict=True) if g is not None}
    y,s=vjp(native),vjp(aux)
    require(len(y)==442 and all(k.startswith('model.') for k in y) and
            all(k in s for k in entries if k.startswith('region_projection.')) and
            not any(domain(k)=='proto' for k in s),'gradient topology')
    for vector in (y,s):
        require(all(torch.isfinite(t).all() for t in vector.values()),'nonfinite VJP')
    return y,s


def dot(a,b,key):
    import torch
    terms=[torch.sum(x.double()*b[n].double()) for n,x in a.items() if n in b and domain(n)==key]
    return float(torch.stack(terms).sum()) if terms else 0.


def describe(y,s):
    import torch
    stats={}
    for key in (*DOMAINS,'proto'):
        values={}
        for name,g in [('native',y),('supcon',s)]:
            arrays=[x for n,x in g.items() if domain(n)==key]
            values[name+'_tensors']=len(arrays)
            values[name+'_norm']=math.sqrt(dot(g,g,key))
            values[name+'_density']=(float(torch.stack([t.count_nonzero() for t in arrays]).sum())/
                                      sum(t.numel() for t in arrays) if arrays else 0.)
        a,b=values['native_norm'],values['supcon_norm']
        values['cosine']=dot(y,s,key)/(a*b) if a*b else None
        if key!='proto':
            require(a>EPS and b>0,'missing gradient domain')
        stats[key]=values
    proto=stats.pop('proto')
    return stats,proto


def virtual(payload,projection,y,s,coefficient,lr,dev):
    """One charged optimizer call. Caller reserves against 336 before entering this function."""
    import torch
    require(lr>=0 and math.isfinite(lr) and coefficient>=0 and math.isfinite(coefficient),'virtual policy')
    template=deepcopy(payload['optimizer'])
    params={}
    sequence=[]
    for names,group in zip(payload['optimizer_names'],template['param_groups'],strict=True):
        require(tuple(group['betas'])==(.9,.999) and group['eps']==1e-8 and len(names)==len(group['params']),
                'AdamW settings')
        group['lr']=lr
        for k in names:
            require(k not in params and k.startswith('model.'),'native only')
            params[k]=torch.nn.Parameter(payload['state'][k].detach().to(dev,copy=True))
        sequence.append(dict(params=[params[k] for k in names]))
    require(len(params)==442 and set(y)==params.keys(),'native gradient coverage')
    opt=torch.optim.AdamW(sequence,lr=lr)
    opt.load_state_dict(template)
    if coefficient:
        for k,p in projection.named_parameters():
            name='region_projection.'+k
            require(name in s and name not in y,'projection gradient source')
            v=torch.nn.Parameter(p.detach().to(dev,copy=True))
            params[name]=v
            kind='bias' if k.endswith('.bias') else 'weight'
            group,=[g for g in opt.param_groups if g['param_group']==kind]
            group['params'].append(v)
    for k,p in params.items():
        g=y[k].to(dev,copy=True) if k in y else torch.zeros_like(p)
        if coefficient and k in s:
            g.add_(s[k].to(dev),alpha=coefficient)
        p.grad=g
    order=[k for k in payload['state'] if k in params]+[k for k in params if k not in y]
    require(len(order)==len(set(order))==len(params),'joint parameter order')
    norm=float(torch.nn.utils.clip_grad_norm_([params[k] for k in order],10.,error_if_nonfinite=True))
    opt.step()
    changes={}
    for k,p in params.items():
        slot=opt.state[p]
        require(int(slot['step'])==(payload['step']+1 if k in y else 1)
                and all(torch.isfinite(t).all() for t in (p,slot['exp_avg'],slot['exp_avg_sq'])),'AdamW state')
        if k in y and domain(k):
            changes[k]=p.detach().sub(payload['state'][k].to(dev))
    native={k:v.to(dev) for k,v in y.items() if domain(k)}
    projection_delta={k:-dot(native,changes,k) for k in (*DOMAINS,'proto')}
    require(all(math.isfinite(d) and (lr!=0 or d==0) for d in projection_delta.values()),'local descent')
    return dict(D=projection_delta,norm=norm,clip=min(1.,10./(norm+1e-6)),lr=lr)


def diagnostic(step,mode,y,s,coefficient):
    stats,proto=describe(y,s)
    value=coefficient*ramp(step)
    for row in stats.values():
        row['scaled_ratio']=value*row['supcon_norm']/row['native_norm']
    return dict(step=step,mode=mode,coefficient=value,domains=stats,proto=proto)
