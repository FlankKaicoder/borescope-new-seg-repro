"""P9-N2. Exact training VJP with a separate cotangent entry at every active scalar."""
import math
import torch
from .policy import CAL,require
from .gradients import combine,parameters
from .dual_vjp import coefficients,independent,compare,component_scale
from .state import group,snapshot,numeric


def support(params,components,coeff):
    require(set(components)==set(coeff),'incomplete components')
    for key,z in components.items():
        if key=='Y':
            require(len(z)==290 and set(z)=={k for k in params if group(k)==2},'native support')
        else:
            idx=0 if key.startswith('S') else 1
            heads={k for k in params if group(k)==idx}
            require(len(heads)==4 and {k for k in z if group(k)!=2}==heads and
                    any(k.startswith('model.16.') for k in z) and
                    any(k.startswith('model.23.proto.cv2.') for k in z)==bool(idx),'auxiliary support')
        require(all(k in params and x.shape==params[k].shape and x.dtype==params[k].dtype==torch.float32
                    for k,x in z.items()),'unsupported gradient tensor')


def scalar(parts,coeff,value):
    expected=parts['Y'].detach()
    for k,w in coeff.items():
        if k!='Y':
            expected=expected+parts[k].detach()*w
    require(value.ndim==0 and torch.equal(value.detach(),expected) and bool(value.isfinite()),'loss composition')


def reference(a,active,losses,value,weights,components,scale,precision):
    coeff=coefficients(a.identity['arm'],active,losses,weights)
    support(parameters(a.model),components,coeff)
    scalar(losses,coeff,value)
    before=numeric(snapshot(a))
    other=independent(a,losses,coeff,scale,precision)
    require(numeric(snapshot(a))==before,'independent VJP changed training state')
    return coeff,other


def certify(actual,components,coeff,other):
    den=component_scale(components,coeff)
    d=compare(actual,other,den)
    require(d['exact'] and all(torch.equal(z,other[k]) for k,z in actual.items()),'weighted joint VJP mismatch')
    b=compare(actual,combine(components,coeff),den)
    require(b['actual']['native']>0. and (b['cosine']['native'] or 0.)>0.,'joint native direction')
    atol,rtol=CAL['reconstruction']
    limit={k:atol+rtol*x for k,x in den.items()}
    exceeded=sorted(k for k,v in b['error'].items() if v>limit[k])
    return dict(revision='P9-N2',joint_vjps=1,cotangents=coeff,independent=d,
                reconstruction=dict(**b,limit=limit,legacy_failed=exceeded,legacy_passed=not exceeded))


def validate(obs,active,arm,weights):
    from .calibration import ROUTES
    require(obs['revision']=='P9-N2' and obs['joint_vjps']==1 and obs['vjps']==sum(active)+1,'audit count')
    coeff=coefficients(arm,active,obs['cotangents'],weights)
    require(coeff==obs['cotangents'] and set(coeff)-{'Y'}<=set(ROUTES[arm]),'audit coefficients')
    d,b=obs['independent'],obs['reconstruction']
    domains={'native','other','backbone','p3','neck','proto'}|{k for k,on in zip(('projection','decoder'),active) if on}
    require(d['exact'] and d['actual']==d['reference']==b['actual'] and d['denominator']==b['denominator']
            and all(set(t[k])==domains and all(math.isfinite(x) and x>=0 for x in t[k].values())
                    for t in (b,d) for k in ('error','actual','reference','denominator')) and
            all(v==0. for v in d['error'].values()) and (b['cosine']['native'] or 0.)>0.,'audit joint proof')
    a,r=CAL['reconstruction']
    require(b['limit']=={k:a+r*x for k,x in b['denominator'].items()},'legacy denominator')
    failed=sorted(k for k,x in b['error'].items() if x>b['limit'][k])
    require(b['legacy_failed']==failed and b['legacy_passed']==(not failed),'legacy telemetry')
