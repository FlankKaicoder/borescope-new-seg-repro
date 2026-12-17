"""Shared, TRAIN-only coefficient. Inputs are predeclared state/batch/domain observations."""
from collections import defaultdict
import itertools
import math
from statistics import median
from tools.exp18.common import require,digest
from .policy import RULES

DOMAINS=('backbone','p3')
MODES=('polygon','box')
EPOCHS=tuple(RULES['calibration']['epochs'])
SEEDS=(42,142)
CELLS=set(itertools.product(SEEDS,MODES,EPOCHS,DOMAINS))
EPS=1e-12


def ramp(step):
    require(type(step) is int and 1<=step<=4200,'schedule')
    return min(1.,step/105)


def schedule(choices):
    expected={}
    for seed in SEEDS:
        entries=choices[seed]
        require([v['epoch'] for v in entries]==list(EPOCHS),'state roster')
        for r in entries:
            e=r['epoch']
            require(r['status']=='FROZEN' and len(r['regular'])==3,'missing calibration batch')
            seq=r['regular']+[r['stress']]
            require(len(set(seq))==4 and all(e*21<u<=e*21+21 for u in seq),'step IDs')
            for m in MODES:
                for u in seq:
                    expected[seed,m,e,u]=u==r['stress']
    require(len(expected)==112,'observation capacity')
    return expected


def cells(choices,rows):
    schedule_map=schedule(choices)
    seen=set()
    result=defaultdict(list)
    for row in rows:
        key=(row['seed'],row['mode'],row['epoch'],row['step'])
        require(key in schedule_map and key not in seen and row['connected'] is True,'missing/duplicate/connection')
        seen.add(key)
        require(set(row['domains'])==set(DOMAINS),'measurement domains')
        for name,d in row['domains'].items():
            require(all(math.isfinite(d[k]) for k in ('native_norm','supcon_norm','cosine'))
                    and d['native_norm']>EPS and d['supcon_norm']>0 and abs(d['cosine'])<=1.00001,
                    'nonfinite, zero or disconnected domain')
            ratio=d['supcon_norm']/d['native_norm']*ramp(row['step'])
            require(math.isfinite(ratio) and ratio>0,'gradient ratio')
            result[key[:3]+(name,)].append((schedule_map[key],ratio,d))
    require(seen==schedule_map.keys() and result.keys()==CELLS,'56 complete cells required')
    return result


def coefficient(choices,rows):
    observed=cells(choices,rows)
    typical=[]
    for items in observed.values():
        regular=[r for stress,r,_ in items if not stress]
        require(len(regular)==3,'typical batch count')
        typical.append(median(regular))
    r=max(typical)
    q=max(v for z in observed.values() for _,v,_ in z)
    value=min(.25/r,.75/q)
    require(math.isfinite(value) and value>0,'shared coefficient')
    return dict(R=r,Q=q,lambda0=value,inputs=digest(rows))


def estimate(choices,observed,trial,candidate):
    """A single reduction is allowed only when this returns a finite strength failure."""
    first=coefficient(choices,observed)
    require(trial in (0,1) and candidate==first['lambda0']/(2**trial),'unregistered coefficient')
    stats=cells(choices,observed)
    failures=[]
    coverage=defaultdict(set)
    signs=defaultdict(list)
    summaries=[]
    for (s,m,e,name),group in sorted(stats.items()):
        series=[]
        estimable=0
        block=(s,m,name)
        for stress,_,d in group:
            d0,d1=d['D0'],d['D1'][trial]
            require(math.isfinite(d0) and math.isfinite(d1),'nonfinite virtual update')
            if d0<=EPS:
                continue
            estimable+=1
            loss=(d0-d1)/d0
            require(math.isfinite(loss),'projection loss')
            signs[block].append(d1<0)
            if not stress:
                series.append(loss)
        require(not estimable or len(series)>=2,'insufficient regular projection support')
        if series:
            coverage[block].add('early' if e<50 else 'middle' if e<190 else 'closed')
            if median(series)>.25:
                failures.append([s,m,e,name,'median'])
        summaries.append(dict(seed=s,mode=m,epoch=e,domain=name,n=len(series),
                              median_loss=median(series) if series else None))
    rates=[]
    for block in itertools.product(SEEDS,MODES,DOMAINS):
        require(coverage[block]=={'early','middle','closed'},'missing estimable period')
        rate=sum(signs[block])/len(signs[block])
        rates.append(dict(seed=block[0],mode=block[1],domain=block[2],flip_rate=rate))
        if rate>.25:
            failures.append([*block,'flip'])
    return dict(status='PASS' if not failures else ('HALVE_ONCE' if trial==0 else 'HOLD'),
                coefficient=candidate,failures=failures,projections=summaries,rates=rates)


def check_contract():
    choices={s:[dict(epoch=e,status='FROZEN',regular=[e*21+j for j in (1,2,3)],stress=e*21+4)
                for e in EPOCHS] for s in SEEDS}
    def item(u):
        zero=u==1
        return dict(native_norm=1.,supcon_norm=2.,cosine=0.,D0=0. if zero else 1.,
                    D1=[0.,0.] if zero else [.7,.9])
    rows=[dict(seed=s,mode=m,epoch=e,step=u,connected=True,domains={k:item(u) for k in DOMAINS})
          for s,m,e,u in schedule(choices)]
    require(coefficient(choices,rows)['lambda0']==.125,'ramp limit')
    require(estimate(choices,rows,0,.125)['status']=='HALVE_ONCE'
            and estimate(choices,rows,1,.0625)['status']=='PASS','single reduction')
    rows[-1]['domains']['p3']['supcon_norm']=12
    require(coefficient(choices,rows)['lambda0']==.0625,'stress limit')
    for broken in [rows[:-1],rows+[rows[0]],rows[:-1]+[dict(rows[-1],connected=False)]]:
        try:
            coefficient(choices,broken)
        except ValueError:
            continue
        raise AssertionError('missing/disconnected evidence was accepted')
    print('PASS_CALIBRATION_POLICY_ONLY')


if __name__=='__main__':
    check_contract()
