"""Windows admission evidence. No validation performance criteria are read here."""
import json
import math
from .policy import (ARMS,MATRIX,OUT,PIN,PLAN,TRACK,point,digest,private,read,require,sha256,seal)


def segment(r):
    home=private()/'segments'/r['id']
    require(r['windows_index']==sha256(home/'VERIFIED.json') and r['manifest']==sha256(home/'MANIFEST.json')
            and r['close']==sha256(home/'CLOSE.json'),'changed segment index')
    return home/'restored'


def rows(seg):
    d=segment(seg)
    manifest=read(d.parent/'MANIFEST.json')
    p=d/'run/steps.jsonl'
    require(manifest['run/steps.jsonl'][0]==sha256(p) and sha256(d/'CLAIM.json')==manifest['CLAIM.json'][0],
            'changed step log')
    for s in p.read_bytes().splitlines():
        yield json.loads(s)


def trace(task,records):
    arm,seed=task.split('_')
    proj,space=MATRIX['arms'][arm]
    n=0
    heads=[0,0]
    decay=[1.,1.,1.]
    inputs=[]
    spatial=[]
    groups=[]
    watch=[]
    exposure=[0]*6
    anchors=[0]*7
    for n,r in enumerate(records,1):
        p=point(n)
        require((r['step'],r['epoch'],r['batch_index'],r['images'],r['lr'])==
                (n,p['epoch'],p['batch_index'],p['images'],p['lr']) and r['amp_skips']==0 and r['adamw_calls']==1
                and r['ema_updates']==n and 0<r['clip']<=1,'native clock')
        inputs.append([r[k] for k in TRACK])
        require(set(r['contrast'])==({proj} if proj else set()) and
                (r['spatial'] is not None)==bool(space),'head routes')
        active=[False,False]
        if proj:
            q=r['contrast'][proj]
            require(sum(q['by_class'])==q['anchors'] and (proj=='ordinary' or q['within_source']==0),'pairs')
            active[0]=bool(q['anchors'])
            anchors=[a+b for a,b in zip(anchors,q['by_class'],strict=True)]
            groups.append(q)
        if space:
            s=r['spatial']
            require(s['roi']==sum(s['by_class']) and all(x<=y for x,y in zip(s['by_class'],s['selected'],strict=True)),
                    'valid ROI')
            active[1]=bool(s['roi'])
            exposure=[a+b for a,b in zip(exposure,s['by_class'],strict=True)]
            spatial.append(s)
        require(r['active']==active and r['n_forward']==(space=='AN' and active[1]),'wrong normal branch')
        heads=[a+int(b) for a,b in zip(heads,active,strict=True)]
        require(heads==r['head_updates'],'independent clocks')
        for j,on in enumerate([*active,True]):
            if on:
                decay[j]*=1.-p['lr'][0]*PLAN['weight_decay']
        if r['observation'] is not None:
            watch.append(n)
            require(r['observation']['vjps']==sum(active)+1,'VJP count')
    old,=[a for a in read(OUT/'HISTORY.json')['archives'] if a['seed']==int(seed)]
    require(n==4200 and digest(inputs)==old['input_digest'] and watch==([] if arm=='J0' else PLAN['observations']),
            'H200 full roster')
    return dict(arm=arm,seed=int(seed),update=n,source=PIN,head_steps=heads,decay=decay,
                input=digest(inputs),anchors=anchors,exposure=exposure,sparse=watch,
                spatial=digest(spatial) if space else None,contrast=digest(groups) if proj else None)


def close(task,marks):
    require(task in ARMS and [r['node'] for r in marks]==[f'formal_{task}_{e:03}' for e in range(25,201,25)],
            'ordered segments')
    d=trace(task,(r for seg in marks for r in rows(seg)))
    docs=[read(segment(r)/'CLAIM.json') for r in marks]
    first=docs[0]
    require(all(x['task']==task and x['init']==first['init'] and x['weights']==first['weights'] and
                x.get('decision')==first.get('decision') and x['math']==first['math'] and
                x['previous']==(marks[i-1]['id'] if i else None) for i,x in enumerate(docs)),'state chain')
    arm=d['arm']
    proj,space=MATRIX['arms'][arm]
    d.update(initial=first['init']['hashes'],decision=first.get('decision'),weights=first['weights'],math=first['math'])
    for other in MATRIX['arms']:
        f=private()/'arms'/f"{other}_{d['seed']}.json"
        if not f.exists() or other==arm:
            continue
        peer=read(f)['engineering']
        require(d['input']==peer['input'] and all(x==y for x,y in zip(d['initial'],peer['initial'],strict=True)
                if x is not None and y is not None),'cross-arm input and initialization')
        if arm!='J0' and other!='J0':
            require(d['decision']==peer['decision'] and d['weights']==peer['weights'],'shared lambda')
        if space and MATRIX['arms'][other][1]:
            require(d['spatial']==peer['spatial'],'ROI and pair drift')
        if proj and proj==MATRIX['arms'][other][0]:
            require(d['contrast']==peer['contrast'],'anchor exposure drift')
    return d


def closed_study():
    from .queue import graph,budgets
    from .coordinator import cpu_count
    root=private()
    plan=graph()
    receipts={k:read(root/'accepted'/(k+'.json')) for k in plan['order']}
    require(len(receipts)==130 and all(k==r['node'] and r['protocol']==PIN for k,r in receipts.items()),
            'analysis requires all signed tasks')
    out={}
    for t in ARMS:
        p=root/f'arms/{t}.json'
        require(receipts['formal_'+t+'_200']['arm_index']==sha256(p),'arm not accepted')
        data=read(p)
        require(close(t,data['segments'])==data['engineering'] and len(data['states'])==41 and
                len(data['predictions'])==160,'final arm')
        out[t]=sha256(p)
    from .operations import telemetry,OPS_PIN
    used={'engineering':cpu_count()}
    seconds=0
    for d in (root/'segments').iterdir():
        if not d.is_dir():
            continue
        done=read(d/'CLOSE.json')
        require((d/('VERIFIED.json' if done['ok'] else 'FAILURE.json')).is_file(),'unresolved evidence')
        for k,v in done['charges'].items():
            used[k]=used.get(k,0)+v
        seconds+=done['seconds']
    audit=budgets(used,{})
    require(all(audit[k]==plan['nominal'][k] for k in ('formal','diagnostics','val','history_val')),'final totals')
    return seal(root/'ledger/UNBLIND.json',dict(arms=out,protocol=PIN,operations=OPS_PIN,
                receipts=digest(receipts),used=audit,telemetry=telemetry(seconds)))
