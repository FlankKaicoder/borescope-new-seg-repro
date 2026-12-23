"""Frozen TRAIN-only rule. Pure functions consume no prediction or validation inputs."""
from collections import defaultdict
from statistics import median
import math
from .policy import CAL, LIMITS, digest, require

EPS=CAL['eps']
S=('S0','S1')
P=('A','AN')
JOINT=('A0','SP')
ROUTES={'J0':(), 'S0':('S0',), 'S1':('S1',), 'P0':('AN',), 'A0':('S1','A'), 'SP':('S1','AN')}


def select(batch,epoch):
    require([v['u'] for v in batch]==list(range(epoch*21+1,epoch*21+22)),'complete state population')
    active={key:[r['u'] for r in batch if r[key]>0] for key in ('S0','S1','roi')}
    both=[r for r in batch if all(r['u'] in active[k] for k in active)]
    require(len(both)>=4,'joint eligibility')
    result={'intersection':[r['u'] for r in both],'active':active}
    picked=set()
    for family,key in [('S','S1'),('P','roi')]:
        rows=sorted(both,key=lambda r:(r[key],r['u']))
        n=len(rows)
        indices=[]
        for q in (1,2,3):
            wanted=(q*(n-1)+2)//4
            indices.append(min((i for i in range(n) if i not in indices),key=lambda i:(abs(i-wanted),i)))
        reg=[rows[i]['u'] for i in indices]
        stress=min((r for r in rows if r['u'] not in reg),key=lambda r:
                   (-r['relations'],-r['valid'],r['u']) if family=='S' else (-r['roi'],-r['slots'],r['u']))
        result[family]=dict(regular=reg,stress=stress['u'])
        picked.update(reg)
        picked.add(stress['u'])
    def coverage():
        return {x for r in both if r['u'] in picked for x in r['coverage']}
    extra=[]
    for _ in range(2):
        missing=[r for r in both if r['u'] not in picked and set(r['coverage'])-coverage()]
        if not missing:
            break
        best=min(missing,key=lambda r:(-len(set(r['coverage'])-coverage()),r['u']))
        extra.append(best['u'])
        picked.add(best['u'])
    require(len(picked)<=10,'combination cap')
    result.update(cover=extra,selected=sorted(picked),covered=sorted(coverage()),population=digest(batch))
    return result


def roster(choices,rows):
    expected={(s,e) for s in CAL['seeds'] for e in CAL['states']}
    require(set(choices)==expected and len(rows)<=LIMITS['combinations'],'state completeness')
    want={(s,e,u) for (s,e),d in choices.items() for u in d['selected']}
    have={(r['seed'],r['epoch'],r['u']) for r in rows}
    require(want==have and len(have)==len(rows),'combination identity')
    for (s,e),c in choices.items():
        require(len(c['selected'])<=10 and set(c['selected'])<=set(c['intersection']),'joint support')
        for family in ('S','P'):
            reg=c[family]['regular']
            require(len(reg)==3 and len(set(reg+[c[family]['stress']]))==4
                    and set(reg+[c[family]['stress']])<=set(c['selected']),'regular/stress plan')


def joint_ratio(row,name,domain,ws,wp):
    term=row['gram'][name][domain]
    total=ws**2*term[0]+wp**2*term[1]+2*ws*wp*term[2]
    require(math.isfinite(total) and total>=0,'joint norm')
    return math.sqrt(total)


def reduce_family(choices,rows,family,weights=None):
    roster(choices,rows)
    modes={'S':S,'P':P,'joint':JOINT}[family]
    data=defaultdict(list)
    for r in rows:
        seed,e,u=r['seed'],r['epoch'],r['u']
        reg=choices[seed,e]['S' if family=='S' else 'P']['regular']
        for mode in modes:
            for d in CAL['domains'][family]:
                value=(joint_ratio(r,mode,d,*weights) if family=='joint' else r['ratio'][mode][d])
                require(math.isfinite(value) and value>0,'invalid component ratio')
                data[seed,e,mode,d].append((u,value,u in reg))
    typical=[]
    all_obs=[]
    for (seed,e,mode,d),series in sorted(data.items()):
        base=dict(seed=seed,epoch=e,mode=mode,domain=d)
        items=[dict(**base,u=u,value=v,regular=keep) for u,v,keep in series]
        reg=[x for x in items if x['regular']]
        require(len(reg)==3,'regular completeness')
        mid=sorted(reg,key=lambda x:(x['value'],x['u']))[1]
        typical.append(dict(**mid,cell=reg))
        all_obs.extend(items)
    r=max(typical,key=lambda x:x['value'])
    q=max(all_obs,key=lambda x:x['value'])
    cap=min(CAL['regular_cap']/r['value'],CAL['max_cap']/q['value'])
    require(math.isfinite(cap) and cap>0,'no positive fixed coefficient')
    return dict(R=r,Q=q,cap=cap,observations=all_obs)


def decide(choices,rows):
    s,p=[reduce_family(choices,rows,k) for k in ('S','P')]
    raw=[s['cap'],p['cap']]
    joint=reduce_family(choices,rows,'joint',raw)
    scale=min(1.,joint['cap'])
    return dict(S=s,P=p,joint=joint,raw=raw,scale=scale,weights=[w*scale for w in raw])


def projections(choices,rows,trial):
    roster(choices,rows)
    require(trial in (0,1),'trial')
    blocks=defaultdict(list)
    for r in rows:
        s,e,u=r['seed'],r['epoch'],r['u']
        current=r['updates'][trial]
        require(set(current)==set(ROUTES),'missing virtual route')
        for name in ('S0','S1','P0','A0','SP'):
            family='S' if name in S else 'P'
            regular=u in choices[s,e][family]['regular']
            for reference in (('J0','S1') if name in JOINT else ('J0',)):
                for d in CAL['domains'][family]:
                    base=current[reference]['D'][d]
                    val=current[name]['D'][d]
                    require(math.isfinite(base) and math.isfinite(val),'nonfinite D')
                    estimate=None if u==1 or base<=EPS else (base-val)/base
                    require(estimate is None or math.isfinite(estimate),'nonfinite projection loss')
                    blocks[s,name,reference,d,e].append(dict(u=u,regular=regular,base=base,D=val,loss=estimate))
    periods=defaultdict(set)
    flips=defaultdict(list)
    failure=[]
    detail=[]
    for (*k,e),observed in sorted(blocks.items()):
        key=tuple(k)
        periods[key]
        valid=[x for x in observed if x['loss'] is not None]
        reg=[x['loss'] for x in valid if x['regular']]
        require(not valid or len(reg)>=2,'insufficient regular projection support '+str((*key,e)))
        med=median(reg) if reg else None
        detail.append(dict(key=[*k,e],regular=len(reg),valid=len(valid),median=med,obs=observed))
        if valid:
            period,=[i for i,states in enumerate(CAL['periods']) if e in states]
            periods[key].add(period)
            flips[key].extend(v['D']<0 for v in valid)
            if med>CAL['max_projection_loss']:
                failure.append([*k,e,'median'])
    rates=[]
    for key,covered in periods.items():
        require(covered=={0,1,2},'period support '+str(key))
        ratio=sum(flips[key])/len(flips[key])
        rates.append(dict(key=list(key),valid=len(flips[key]),flip=ratio))
        if ratio>CAL['max_flip']:
            failure.append([*key,'flip'])
    return dict(status=('PASS' if not failure else ('HALVE_ONCE' if trial==0 else 'HOLD')),
                failures=failure,details=detail,rates=rates)
