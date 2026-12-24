"""Exact source identities, no generic math equivalence or aliasing of earlier jobs."""
from .policy import config,digest,require,sha256,OUT,PIN,read
from .recovery import math_id
N2=config('numerical_v2')
REV=digest(N2)


def qualified():
    require(N2['revision']=='P9-N2' and math_id()==N2['qualified']
            and N2['original']!=N2['qualified'] and N2['fp32']==[1.e-7,1.e-4]
            and sha256(OUT/'engineering/AMP_PROBE_001.json')==N2['probe'],'unqualified observer')
    evidence=read(OUT/'engineering/AMP_PROBE_001.json')
    require(evidence['status']=='PASS' and evidence['protocol']==PIN and
            evidence['weights']==N2['lambda'] and evidence['decision']==N2['decision'],'unbound qualification')
    return REV


def compatible(*ids):
    return bool(ids) and set(ids)<={N2['original'],N2['qualified']} and qualified()==REV


def check_rows(c,steps):
    from .numeric_gate import validate
    for r in steps:
        obs=r['observation']
        if obs is None:
            continue
        if c['math']==N2['qualified']:
            require(c['observer']==REV,'unbound observer')
            validate(obs,r['active'],c['arm'],c['weights'])
        else:
            z=obs['reconstruction']
            require(c['math']==N2['original'] and all(v<=z['limit'][k] for k,v in z['error'].items()),
                    'unqualified historical observation')
