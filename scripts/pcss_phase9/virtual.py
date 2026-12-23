"""Virtual TRAIN updates. Restore moments by name. Never advance a live model."""
import copy
import math
import torch
from .policy import require,point
from .state import group
from .gradients import combine, dot, norms
from .calibration import ROUTES


def coefficients(mode,w):
    return {'Y':1.,**{k:w[0 if k.startswith('S') else 1] for k in ROUTES[mode]}}


def mapping(a,payload):
    native=payload['optimizer_names']
    names=a.names
    require(len(names)==len(native)==3 and [[n for n in row if group(n)==2] for row in names]==native
            and sum(map(len,native))==291 and sum(map(len,names))==299,'AdamW parameter map')
    model=dict(a.model.named_parameters())
    require(set(model)=={k for g in names for k in g},'optimizer completeness')
    for k,v in model.items():
        if group(k)==2:
            require(v.shape==payload['state'][k].shape and v.dtype==payload['state'][k].dtype==torch.float32,
                    'native shape/dtype')
    old=payload['optimizer']
    by_name={}
    for i,(g,keys) in enumerate(zip(old['param_groups'],native,strict=True)):
        require(g['param_group']==a.optimizer.param_groups[i]['param_group']
                and tuple(g['betas'])==(.9,.999) and g['eps']==1e-8
                and g['weight_decay']==(.0005,0.,0.)[i],'group hyperparameters')
        for k,j in zip(keys,g['params'],strict=True):
            if j in old['state']:
                st=old['state'][j]
                require(int(st['step'])==payload['step'] and
                        st['exp_avg'].shape==st['exp_avg_sq'].shape==model[k].shape,'moment age')
                by_name[k]=st
    require(len(by_name)==(290 if payload['step'] else 0) and not any(k.endswith('dfl.conv.weight') for k in by_name),
            'frozen slot')
    return by_name


def simulate(a,payload,moments,vectors,mode,w,u,charge):
    model=dict(a.model.named_parameters())
    vs=combine(vectors,coefficients(mode,w))
    proj,dec=any(k.startswith('S') for k in ROUTES[mode]),any(k in ('A','AN') for k in ROUTES[mode])
    active=(proj,dec,True)
    params={}
    for k,p in model.items():
        if not active[group(k)]:
            require(k not in vs,'inactive head')
            continue
        src=payload['state'][k] if group(k)==2 else p.detach()
        param=torch.nn.Parameter(src.to('cuda',copy=True),requires_grad=p.requires_grad)
        if param.requires_grad:
            require(k in vs and vs[k].shape==src.shape,'active gradient '+k)
            param.grad=vs[k].to('cuda',copy=True)
        else:
            require(k not in vs,'DFL')
        params[k]=param
    lr=point(u)['lr']
    groups=[]
    for i,(keys,old) in enumerate(zip(a.names,payload['optimizer']['param_groups'],strict=True)):
        g={k:v for k,v in old.items() if k!='params'}
        g.update(params=[params[k] for k in keys if k in params],lr=lr[i])
        groups.append(g)
    opt=torch.optim.AdamW(groups,lr=.000909,betas=(.9,.999),eps=1e-8)
    # Use the optimizer's own device casting policy, including the CPU scalar step.
    state=opt.state_dict()
    for keys,g in zip(a.names,state['param_groups'],strict=True):
        for k,i in zip([k for k in keys if k in params],g['params'],strict=True):
            if k in moments:
                state['state'][i]=copy.deepcopy(moments[k])
    opt.load_state_dict(state)
    pre=norms({k:p.grad for k,p in params.items() if p.grad is not None})
    norm=float(torch.nn.utils.clip_grad_norm_(params.values(),10.,error_if_nonfinite=True))
    post=norms({k:p.grad for k,p in params.items() if p.grad is not None})
    charge('virtual',[u,mode])
    opt.step()
    delta={}
    for k,p in params.items():
        slot=opt.state.get(p)
        if not p.requires_grad:
            require(slot is None,'frozen slot')
            continue
        age=payload['step']+1 if group(k)==2 else 1
        require(int(slot['step'])==age and bool(slot['exp_avg'].isfinite().all()) and
                bool(slot['exp_avg_sq'].isfinite().all()) and bool(p.isfinite().all()),'virtual AdamW invalid')
        if group(k)==2:
            delta[k]=p.detach()-payload['state'][k].to('cuda')
    D={k:-x for k,x in dot(vectors['Y'],delta).items()}
    require(all(math.isfinite(v) and (u!=1 or v==0) for v in D.values()),'direction')
    return dict(D=D,shift=norms(delta),norm=norm,clip=min(1.,10./(norm+1e-6)),pre=pre,post=post),delta


def evaluate(a,x,raw,u,weights,trial,charge,original=None):
    require(set(raw)=={'Y','S0','S1','A','AN'} and trial in (0,1),'component set')
    moments=mapping(a,x)
    vectors={k:{n:v.cuda() for n,v in z.items()} for k,z in raw.items()}
    logged={}
    cache={}
    if trial:
        require(original is not None and original['u']==u,'J0 re-use')
        logged['J0']=original['record']
        cache['J0']={k:v.cuda() for k,v in original['move'].items()}
    for mode in ROUTES:
        if trial and mode=='J0':
            continue
        m,d=simulate(a,x,moments,vectors,mode,weights,u,charge)
        for ref in ('J0','S1'):
            if ref=='J0' and mode=='J0' or ref=='S1' and mode not in ('A0','SP'):
                continue
            m['diff_'+ref]=norms({k:v-cache[ref][k] for k,v in d.items()})
        logged[mode]=m
        if mode in ('J0','S1'):
            cache[mode]=d
    return logged,dict(u=u,record=logged['J0'],move={k:v.cpu() for k,v in cache['J0'].items()})
