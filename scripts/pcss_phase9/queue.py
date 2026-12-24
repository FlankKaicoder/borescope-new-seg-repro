"""Immutable dependency graph. No control-flow input is a VAL score."""
from .policy import (ARMS,CAL,LIMITS,MATRIX,PLAN,PIN,OPS_PIN,STO,require,digest,seal,private,read,OUT)


def graph():
    rows={}
    def add(k,task,stage,start,end,deps=(),compare=None,previous=None):
        require(k not in rows and set(deps)<=rows.keys(),'DAG')
        arm,s=task.split('_')
        reserve={}
        if stage=='formal':
            require(end==start+25,'segment length')
            reserve=dict(formal=525,val=20)
            if arm!='J0':
                n=sum(start*21<u<=end*21 for u in PLAN['observations'])
                if n:
                    reserve['diagnostics']=n
        elif stage=='history':
            reserve=dict(history_val=1)
        elif stage=='calibrate':
            reserve=dict(combinations=140,virtual=1540)
        else:
            reserve=dict(engineering=dict(legacy=105,smoke=106,cold=1,disabled=105)[stage])
        rows[k]=dict(task=task,arm=arm,seed=int(s),stage=stage,start=start,end=end,
                     deps=list(deps),compare_key=compare,previous_key=previous,reserve=reserve)
        return k

    def smoke(t,deps):
        k=add('smoke_'+t,t,'smoke',0,6,deps)
        return add('cold_'+t,t,'cold',5,6,[k],k,k)

    def formal(t,deps):
        previous=None
        for e in range(25,201,25):
            last=add(f'formal_{t}_{e:03}',t,'formal',e-25,e,
                     [previous] if previous else deps,'smoke_'+t if not previous else None,previous)
            previous=last
        return last

    bridge=[add(f'legacy_{s}',f'J0_{s}','legacy',0,5) for s in CAL['seeds']]
    cold=[smoke(t,bridge) for t in ARMS[:2]]
    for s,e in PLAN['historic_val']:
        add(f'history_{s}_{e}',f'J0_{s}','history',0,e,bridge)
    j0=[formal(t,cold) for t in ARMS[:2]]
    off=[add('disabled_'+t,t,'disabled',0,5,j0,'smoke_J0_'+t.split('_')[1]) for t in ARMS[2:]
         if t.split('_')[0] in ('SP','P0')]
    cal=add('calibrate','SP_42','calibrate',0,0,[*j0,*off])
    helpers={}
    for task in ARMS[2:]:
        helpers[task]=smoke(task,[cal,*off])
    for task in ARMS[2:]:
        formal(task,[cal,helpers[task]])
    cost={k:sum(x['reserve'].get(k,0) for x in rows.values()) for k in LIMITS}
    require(cost['engineering']==1914 and all(cost[k]==LIMITS[k] for k in
            ('formal','history_val','val','diagnostics','combinations','virtual')),'queue cost')
    return dict(protocol=PIN,operations=OPS_PIN,order=list(rows),nodes=rows,nominal=budgets({},cost))


def next_node(receipts,holds):
    plan=graph()
    for k in plan['order']:
        if k not in receipts and k not in holds and all(d in receipts for d in plan['nodes'][k]['deps']):
            return k
    return None


def physical_counts(charged,reserve):
    """Actual attempts, never the criterion for completion of logical nodes."""
    require(set(charged.keys())|set(reserve.keys())<=set(LIMITS),'counter names')
    for d in (charged,reserve):
        require(all(type(q) is int and q>=0 for q in d.values()),'nonnegative counters')
    total={k:charged.get(k,0)+reserve.get(k,0) for k in LIMITS}
    total['physical']=sum(total[k] for k in ('formal','engineering','replay'))
    total['all_val']=sum(total[k] for k in ('val','history_val','repair_val'))
    return total


def budgets(charged,reserve):
    """Historical V1.1 nominal budget replay only. Preserve prior audit receipts."""
    total=physical_counts(charged,reserve)
    for k,v in total.items():
        require(v<=LIMITS[k],f'{k} exhausted ({v})')
    return total


def initialize():
    plan=graph()
    key=seal(private()/'ledger/ops-v2/queue_v3.json',plan)
    return seal(OUT/'QUEUE_V3.json',dict(protocol=PIN,operations=OPS_PIN,graph=digest(plan),sha=key,nodes=len(plan['nodes']),
                                     nominal=plan['nominal'],formal_segments=96))


if __name__=='__main__':
    print(initialize())
