"""Offline recheck of committed and failed attempts. No model forward and no SSH."""
from collections import Counter
from .archive import read_index,verify
from .policy import private,require,read,sha256,PIN,OUT,digest,seal


def member_group(d, manifest='MANIFEST.json', success=True):
    proof=d/('VERIFIED.json' if success else 'FAILURE.json')
    info=read(proof)
    idx=read(d/manifest)
    sizes=sum(v[1] for v in idx.values())
    require(info['content']==read_index(d/'restored',idx) and sizes==info['bytes']
            and len(idx)==info.get('members',len(idx)), 'member mismatch '+d.name)
    return idx,info,sha256(proof)


def attempt(d):
    close=read(d/'CLOSE.json')
    mark=close['ok']
    index,proof,pin=member_group(d,success=mark)
    c=read(d/'restored/CLAIM.json')
    require(d.name==c['id']==proof['id']==close['id'] and c['protocol']==PIN==proof['protocol']
            and proof['node']==c['node'] and proof['manifest']==close['manifest']==sha256(d/'MANIFEST.json')
            and index['CLAIM.json'][0]==close['claim'] and proof['close']==sha256(d/'CLOSE.json'),
            'owner or manifest drift '+d.name)
    seq=Counter(attempts=1,members=len(index),bytes=proof['bytes'])
    if mark:
        ack=read(private()/'accepted'/(c['node']+'.json'))
        require(pin==ack['windows_index'] and ack['id']==d.name and proof['close']==ack['close']
                and proof['manifest']==ack['manifest'], 'uncommitted restore')
        v=verify(d,index,c)
        require(all(proof[k]==doc for k,doc in v.items()),'independent restore differs '+d.name)
        seq.update(committed=1)
        if c['stage']=='formal':
            seq.update(segments=1,states=len(v['states']),predictions=len(v['predictions']))
        elif c['stage']=='history':
            seq.update(history=len(v['predictions']))
        elif c['stage']=='calibrate':
            grid=read(d/'restored/run/CACHE.json')
            seq.update(caches=len(grid),cache_bytes=sum(r['bytes'] for r in grid.values()))
    else:
        fix=read(d/'REPAIR.json')
        require(proof['status']=='HOLD_EVIDENCE' and fix['failure']==pin and fix['close']==proof['close'],
                'failed owner recovery')
        seq.update(failed=1)
    return pin,seq


def extra():
    pins={}
    amounts=Counter()
    for kind in ('fault_inputs','packets','diagnostics'):
        root=private()/kind
        for d in sorted(root.iterdir()):
            if kind=='diagnostics':
                idx,proof,pin=member_group(d)
                require(proof['closed']==sha256(d/'CLOSE.json') and
                        sha256(d/'MANIFEST.json')==read(d/'CLOSE.json')['manifest'],'diagnostic manifest')
            else:
                proof=read(d/'VERIFIED.json')
                pin=sha256(d/'VERIFIED.json')
                manifest=d/'INDEX.json'
                idx=read(manifest)['index']
                require(sha256(manifest)==proof['index' if kind=='fault_inputs' else 'manifest'] and
                        proof['content']==read_index(d/'restored',idx) and sum(x[1] for x in idx.values())==proof['bytes'],
                        'input recovery')
                if kind=='fault_inputs':
                    require(proof['failure']==sha256(private()/'segments'/d.name/'FAILURE.json'),'incident identity')
            pins[kind+'/'+d.name]=pin
            amounts.update({kind:1,'members':len(idx),'bytes':proof['bytes']})
    require(amounts['fault_inputs']==10 and amounts['diagnostics']>0,'missing probe or inputs')
    return pins,dict(amounts)


def final():
    from .integrity import closed_study
    from .study_index import CompletedStudy
    from .history import verify as verify_legacy,PINS
    study=CompletedStudy()
    require(closed_study()==study.pin,'execution ledger replay')
    pins={}
    counts=Counter()
    for path in sorted((private()/'segments').iterdir()):
        pins[path.name],t=attempt(path)
        counts.update(t)
        if len(pins)%10==0:
            print('recovered',len(pins),flush=True)
    require([counts[k] for k in ('committed','segments','states','predictions','history')]==[130,96,492,1920,3]
            and counts['failed']==len(read(private()/'ledger/UNBLIND.json')['remediation']),'final restore totals')
    aux,details=extra()
    require([verify_legacy(s) for s in PINS]==read(OUT/'HISTORY.json')['archives'],'legacy recovery')
    index=seal(private()/'review/RESTORED_INDEX.json',dict(attempts=pins,supplement=aux,
               history=sha256(OUT/'HISTORY.json'),unblind=study.pin))
    return seal(OUT/'engineering/FINAL_RESTORE.json',dict(protocol=PIN,unblind=study.pin,index=index,
                jobs=dict(counts),auxiliary=details,history=sha256(OUT/'HISTORY.json'),
                status='WINDOWS_OFFLINE_RESTORE_PASS'))


if __name__=='__main__':
    print(final())
