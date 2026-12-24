"""Count unique committed scientific positions separately from the physical attempt journals."""
from collections import Counter
from .policy import PIN,private,read,require,sha256,digest
from .queue import physical_counts
from .integrity import segment,rows
from .operations import telemetry


def probes():
    events=Counter()
    pins={}
    seconds=0
    for home in (private()/'diagnostics').iterdir():
        p=read(home/'CLOSE.json')
        require(read(home/'VERIFIED.json')['closed']==sha256(home/'CLOSE.json') and
                sha256(home/'MANIFEST.json')==p['manifest'] and p['adamw']==p['val']==0,'engineering archive')
        events.update(p['events'])
        seconds+=p['seconds']
        pins[home.name]=sha256(home/'VERIFIED.json')
    return dict(events=dict(events),seconds=seconds,archives=pins)


def effective(receipts,plan):
    total=Counter()
    for node,item in receipts.items():
        d=segment(item)
        v=read(d.parent/'VERIFIED.json')
        stage=plan['nodes'][node]['stage']
        require(v['node']==node and v['id']==item['id'] and read(d.parent/'CLOSE.json')['ok'],'effective owner')
        if stage=='formal':
            values=list(rows(item))
            require(len(values)==525 and len(v['predictions'])==20,'scientific suffix')
            total.update(formal=len(values),val=len(v['predictions']),
                         diagnostics=sum(r['observation'] is not None for r in values))
        if stage=='history':
            require(len(v['predictions'])==1,'historical evidence')
            total.update(history_val=1)
    return dict(total)


def accounting(receipts,plan,cpu):
    from .qualification import qualified
    from .authority import authority
    from .gradient_hold import active_holds
    root=private()
    require(not active_holds(),'open numerical failure')
    selected={r['id']:node for node,r in receipts.items()}
    require(len(selected)==len(receipts),'duplicate owner')
    used=Counter(engineering=cpu)
    failed=Counter()
    remediation={}
    seconds=0
    owners=set()
    for d in (root/'segments').iterdir():
        if not d.is_dir():
            continue
        done=read(d/'CLOSE.json')
        src=d/'restored/CLAIM.json'
        c=read(src)
        require(done['id']==c['id']==d.name and done['claim']==sha256(src) and
                sha256(d/'MANIFEST.json')==done['manifest'] and done['ok']==(d.name in selected),
                'unresolved or unselected owner')
        dispatch=root/'ledger/dispatch'/(d.name+'.json')
        if done['ok']:
            require(selected[d.name]==c['node'] and read(dispatch.with_suffix('.committed'))['receipt']==
                    digest(receipts[c['node']]),'uncommitted owner')
            owners.add(d.name)
        else:
            fix=read(d/'REPAIR.json')
            require(sha256(d/'FAILURE.json')==fix['failure'] and sha256(d/'CLOSE.json')==fix['close']
                    and sha256(d/'REPAIR.json')==read(dispatch.with_suffix('.reconciled'))['sha'] and
                    c['node'] in receipts and receipts[c['node']]['id']!=d.name,'unreconciled failure')
            remediation[done['claim']]=dict(repair=sha256(d/'REPAIR.json'),node=c['node'],
                                           replacement=receipts[c['node']]['close'],charges=done['charges'])
            failed.update(done['charges'])
        used.update(done['charges'])
        seconds+=done['seconds']
    require(owners==set(selected),'missing attempt')
    for d in (root/'ledger/dispatch').glob('*.json'):
        require(d.with_suffix('.reconciled').exists()!=d.with_suffix('.committed').exists(),'open dispatch')
    scientific=effective(receipts,plan)
    require(all(scientific.get(k)==plan['nominal'][k] for k in ('formal','diagnostics','val','history_val')),
            'final logical totals')
    actual=physical_counts(dict(used),{})
    extra=dict(training=actual['formal']+actual['replay']-scientific['formal'],
               diagnostics=actual['diagnostics']-scientific['diagnostics'],
               val=actual['val']+actual['repair_val']-scientific['val'],
               history_val=actual['history_val']-scientific['history_val'])
    require(all(x>=0 for x in extra.values()),'physical shortfall')
    diag=probes()
    return dict(used=scientific,physical=actual,non_effective=extra,failed_charges_including_reused_prefix=dict(failed),
                remediation=remediation,engineering=authority(),observer=qualified(),probe=diag,
                telemetry=telemetry(seconds+diag['seconds']))
