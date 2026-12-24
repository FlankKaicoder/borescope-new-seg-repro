"""Archive released A/B1/B2/B3 tickets from the project volume. No deletion or claim capability."""
import argparse
from collections import Counter
import base64
import hashlib
import json
import re
from pathlib import PurePosixPath
from .policy import ROOT, PIN, OUT, private, sha256, seal, require, read, digest, safe_id
from .resources import bind, gaps
from .link import remote
from .legacy_storage import validate
from .rotation import PCH,HEADER_SHA,check_header


def snapshot(names):
    # Only immutable, already closed tickets. Do not open an extra SSH session while rotating.
    require(all(re.fullmatch(r'(B1|LEGACY)_[0-9]+',k) for k in names),'ticket names')
    if not names:
        return {}
    code="""from pathlib import Path
import sys,base64,hashlib,json
root=Path('rotations')
data={}
for name in NAMES:
    folder=root/name
    assert folder.resolve(strict=True)==folder.absolute()
    files=[folder.with_suffix('.json'),*sorted(folder.iterdir())]
    assert (folder/'END.json').is_file() or (folder/'RECONCILED.json').is_file()
    row={}
    for f in files:
        assert f.resolve(strict=True)==f.absolute() and f.is_file() and f.stat().st_nlink==1
        body=f.read_bytes()
        row[f.name]=[hashlib.sha256(body).hexdigest(),base64.b64encode(body).decode('ascii')]
    data[name]=row
print(json.dumps(data))""".replace('NAMES',repr(names))
    objects=json.loads(remote(f'cd {ROOT} && {ROOT.parent}/miniconda3/bin/python3 -I -S -B -',code.encode()))
    require(set(objects)==set(names),'every requested rotation')
    return objects


def save_ticket(base,key,parts):
    d=base/'archived'/safe_id(key)
    d.mkdir(parents=True,exist_ok=True)
    pins={}
    for name,(pin,blob) in parts.items():
        p=d/safe_id(name)
        body=base64.b64decode(blob,validate=True)
        require(hashlib.sha256(body).hexdigest()==pin,'rotation transfer')
        if not p.exists():
            with p.open('xb') as fh:
                fh.write(body)
        require(sha256(p)==pin,'rotation reopen')
        pins[name]=pin
    return seal(d/'INDEX.json',pins)


def audit(base,key,prior):
    d=base/'archived'/key
    pins=read(d/'INDEX.json')
    require(all(sha256(d/safe_id(k))==pin for k,pin in pins.items()),'rotated ledger changed')
    req=read(d/(key+'.json'))
    if not (d/'BEFORE.json').exists():
        fix=read(d/'RECONCILED.json')
        own=base/'interrupted'/key
        proof=read(own/'PRE_RETRY.json')
        require(req==read(base/(key+'.json'))==proof['original'] and req['protocol']==PIN and req['ticket']==key
                and set(pins)=={key+'.json','RECONCILED.json'} and fix==read(own/'RECONCILED.json')
                and fix['status']=='ABORTED_BEFORE_INVENTORY' and fix['completed']==fix['intents']==0
                and fix['review']==sha256(own/'PRE_RETRY.json'),'no-work rejection')
        return dict(ticket=key,stage=req['node'],root_gap_before=None,root_gap_after=None,
                    outcome=fix['status'],counts={},bytes={},intents_without_retirement=0,
                    released_paths_digest=digest([]),proof=sha256(d/'INDEX.json'))
    before=read(d/'BEFORE.json')
    require(req==read(base/(key+'.json')) and req['protocol']==PIN and req['ticket']==key
            and req['verified']==before['approved'],'rotation identity')
    bind(before['origin'],req['origin'])
    deficit=gaps(before['origin'],before['need'])
    require(deficit==before['gaps'] and deficit['root']>0 and not deficit['data'] and not deficit['shm'],
            'deficit on eligible volume')
    kinds=validate(req['historical']['table']) if key.startswith('LEGACY_') else {}
    items=sorted(d.glob('*.intent'))
    records=Counter()
    sizes=Counter()
    skipped=[]
    completed=[]
    for i,src in enumerate(items):
        require(src.stem==f'{i:04}','intent order')
        record=read(src)
        target=record['path']
        identity=record['identity']
        require(target not in prior and identity==before['candidates'][target] and
                identity[2]==before['origin']['root'][2],'duplicate retirement or volume drift')
        if kinds:
            category=kinds[target]
            require(req['historical']['table'][target][:2]==identity[:2] and
                    req['windows_recovery']==read(OUT/'RECOVERY_01.json')['windows_receipt'],'legacy evidence')
        else:
            category='B1'
            job,*rel=PurePosixPath(target).relative_to(ROOT/'jobs').parts
            ack=req['verified'].get(safe_id(job))
            home=private()/'segments'/job
            filename='/'.join(rel)
            if filename==PCH:
                category='A'
                require(req.get('compiler_cache')==HEADER_SHA and record.get('kind')=='A','compiler evidence')
                check_header(home/'restored',read(home/'restored/CLAIM.json'),read(home/'MANIFEST.json'))
            else:
                require(re.fullmatch(r'run/(checkpoints/E\d{3}\.pt|val/\d{3}_(MASTER|EMA)_(STANDARD|FIXED)\.npz)',filename),
                        'unexpected replica path')
            if ack is None:
                from .rotation import failed_cache_pin
                ack=req['headers'][job]
                require(filename==PCH and ack==failed_cache_pin(job),'failed worker cache recovery')
            else:
                require(ack==read(private()/'accepted'/(safe_id(ack['node'])+'.json'))
                        and ack['windows_index']==sha256(home/'VERIFIED.json'),'accepted replica')
            require(ack['manifest']==sha256(home/'MANIFEST.json')
                    and read(home/'MANIFEST.json')[filename]==identity and
                    sha256(home/'restored'/filename)==identity[0],'restoration route')
        done=src.with_suffix('.done')
        if not done.exists():
            skipped.append(sha256(src))
            continue
        require(read(done)['intent']==sha256(src),'release proof')
        completed.append(target)
        prior.add(target)
        records[category]+=1
        sizes[category]+=identity[1]
    if (d/'END.json').is_file():
        end=read(d/'END.json')
        bind(end['after'],before['origin'])
        require(not skipped and end==read(base/(key+'.end')) and
                end['gaps']==gaps(end['after'],before['need']) and end['count']==len(completed),'end proof')
        outcome='CLOSED'
        remaining=end['gaps']['root']
    else:
        fix=read(d/'RECONCILED.json')
        evidence=base/'interrupted'/key
        proof=read(evidence/'PRE_RETRY.json')
        require(fix==read(evidence/'RECONCILED.json') and fix['review']==sha256(evidence/'PRE_RETRY.json')
                and skipped==[fix['not_removed']] and fix['completed']==len(completed)
                and fix['status']=='ABORTED_BEFORE_UNLINK' and
                any(r['proof']==skipped[0] and r['state']=='STILL_PRESENT_NOT_REMOVED' for r in proof['checks']),
                'incomplete reconciliation')
        outcome=fix['status']
        remaining=proof['gaps']['root']
    return dict(ticket=key,stage=req['node'],root_gap_before=deficit['root'],root_gap_after=remaining,
                outcome=outcome,counts=dict(records),bytes=dict(sizes),intents_without_retirement=len(skipped),
                released_paths_digest=digest(completed),proof=sha256(d/'INDEX.json'))


def review(label):
    base=private()/'ledger/rotation'
    keys=sorted([p.stem for p in base.glob('*.json') if re.fullmatch(r'(B1|LEGACY)_[0-9]+',p.stem)],
                key=lambda k:int(k.split('_')[-1]))
    require(all((base/(key+'.end')).exists() or (base/'interrupted'/key/'RECONCILED.json').exists()
                for key in keys),'in-progress rotation')
    missing=[k for k in keys if not (base/'archived'/k/'INDEX.json').exists()]
    for key,parts in snapshot(missing).items():
        save_ticket(base,key,parts)
    seen=set()
    rows=[audit(base,k,seen) for k in keys]
    totals=Counter()
    amounts=Counter()
    for row in rows:
        totals.update(row['counts'])
        amounts.update(row['bytes'])
    require(len(seen)==sum(totals.values()),'overlap')
    doc=dict(protocol=PIN,counts=dict(totals),bytes=dict(amounts),tickets=rows)
    print(seal(OUT/'engineering'/('ROTATION_'+safe_id(label)+'.json'),doc),dict(totals),dict(amounts))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    review(parser.parse_args().label)
