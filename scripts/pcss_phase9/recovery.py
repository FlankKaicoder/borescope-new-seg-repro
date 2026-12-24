"""Immutable interrupted-job journal and bounded restart from an accepted five-epoch boundary."""
from collections import Counter
from pathlib import Path
import json
import os
import time
from .policy import (PIN,ROOT,PLAN,SOURCE,private,require,read,seal,sha256,digest,safe_id,sync)


def math_id():
    names=('policy','methods','packets','state','gradients','virtual','measurement','calibration','calibrate_run',
           'training','evaluate','dual_vjp','numeric_gate')
    return digest([PIN,[(n,sha256(SOURCE/f'scripts/pcss_phase9/{n}.py')) for n in names]])


def lines(path):
    data=path.read_bytes() if path.is_file() else b''
    require(not data or data.endswith(b'\n'),'incomplete journal')
    return [json.loads(s) for s in data.splitlines()]


def tags(first,last):
    return [f'{e:03}_{role}_{mode}' for e in range(first+5,last+1,5)
            for role in PLAN['val']['roles'] for mode in PLAN['val']['modes']]


def journals(c,charges):
    """Only earlier complete prefixes are inherited. Physical records retain their original call kinds."""
    if not c.get('repair'):
        return charges
    prefix=c['resume_epoch']
    require(c['prefix']==21*(prefix-c['start']),'repaired prefix')
    raw=[dict(kind='formal',tag=i) for i in range(c['start']*21+1,prefix*21+1)]
    raw.extend(dict(kind='val',tag=k) for k in tags(c['start'],prefix))
    observed=[v['tag'] for v in charges if v['kind']=='diagnostics']
    updates=[v['tag'] for v in charges if v['kind'] in ('replay','formal')]
    for v in charges:
        kind,tag=v['kind'],v['tag']
        if kind in ('replay','formal'):
            require((tag<=c['replay_until'])==(kind=='replay'),'replay clock')
            raw.append(dict(kind='formal',tag=tag))
        elif kind in ('repair_val','val'):
            require((tag in c['repeat_val'])==(kind=='repair_val'),'repeat VAL tag')
            raw.append(dict(kind='val',tag=tag))
        else:
            require(kind=='diagnostics' and tag not in c['seen'],'repeat observation')
    prior=[u for u in c['seen'] if u<=prefix*21+len(updates)]
    require(observed==sorted(observed),'diagnostic order')
    raw.extend(dict(kind='diagnostics',tag=k) for k in sorted(prior+observed))
    return raw


def schedule(c,completed,steps,charges,*,resample=False):
    charges=journals(c,charges)
    start,end=c['start'],c['end']
    require(c['stage']=='formal' and end==start+25 and completed in range(start,end,5),'segment cut')
    updates=[r['tag'] for r in charges if r['kind']=='formal']
    observed=[r['tag'] for r in charges if r['kind']=='diagnostics']
    val=[r['tag'] for r in charges if r['kind']=='val']
    last=start*21+len(updates)
    cut=completed*21
    require(len(charges)==len(updates)+len(val)+len(observed) and updates==list(range(start*21+1,last+1))
            and 0<=last-cut<=105 and len(steps)<=len(updates)<=len(steps)+1,'uncommitted update range')
    require([r['step'] for r in steps]==updates[:len(steps)] and all(r['amp_skips']==0 and r['adamw_calls']==1
            for r in steps) and start*21+len(steps)>=cut,'missing committed record')
    seen=[r['step'] for r in steps if r['observation'] is not None]
    required=[u for u in PLAN['observations'] if c['arm']!='J0' and start*21<u<=end*21]
    planned=[u for u in required if u<=last]
    incomplete=[]
    if resample and observed!=seen:
        # Diagnostic was charged before backward and is the only unobserved suffix.
        require(observed==seen+observed[-1:] and observed[-1] in required and
                observed[-1]==start*21+len(steps)+1 and observed[-1] in (last,last+1)
                and planned==[u for u in observed if u<=last],'orphan diagnostic mismatch')
        incomplete=observed[-1:]
    else:
        require(seen==observed==planned,'unrecoverable diagnostic')
    done=tags(start,completed)
    roster=tags(start,end)
    require(val==roster[:len(val)] and len(done)<=len(val)<=len(done)+4 and
            (len(done)==len(val) or last-cut==105),'validation sequence')
    extra=val[len(done):]
    reserve=dict(formal=end*21-last,replay=last-cut,val=len(roster)-len(val),
                 repair_val=len(extra),diagnostics=len(required)-len(seen))
    return dict(resume_epoch=completed,replay_until=last,repeat_val=extra,seen=seen,
                reserve={k:n for k,n in reserve.items() if n},prefix=cut-start*21,resample=incomplete)


def inspect(job):
    close=read(job/'CLOSE.json')
    prior=read(job/'CLAIM.json')
    require(not close['ok'] and close['claim']==sha256(job/'CLAIM.json') and
            close['manifest']==sha256(job/'MANIFEST.json') and prior['protocol']==PIN and
            not (job/'run/DONE.json').exists(),'unclosed or completed owner')
    files=read(job/'MANIFEST.json')
    run=job/'run'
    def pinned(p):
        name=p.relative_to(job).as_posix()
        require(p.resolve(strict=True)==p and p.stat().st_nlink==1 and p.stat().st_size==files[name][1]
                and sha256(p)==files[name][0],'original evidence '+name)
        return files[name][0]
    charges=lines(run/'charges.jsonl')
    require(Counter(q['kind'] for q in charges)==close['charges'],'physical calls')
    if (run/'charges.jsonl').exists():
        pinned(run/'charges.jsonl')
    if prior['stage']!='formal':
        require(prior['stage'] in ('smoke','legacy','cold','disabled') or
                prior['stage'] in ('history','calibrate') and not charges,'non-repeatable claim')
        return {}
    from .qualification import compatible
    require(compatible(prior['math'],math_id()),'unknown calculations')
    if prior.get('repair') and not charges:
        old=job.parent/safe_id(prior['repair'])
        parent=read(old/'CLAIM.json')
        require(parent['node']==prior['node'] and parent['id']==old.name and
                parent['begin']<prior['begin'] and prior['history_close']==sha256(old/'CLOSE.json')
                and compatible(prior['math'],parent['math']),'missing interrupted predecessor')
        return inspect(old)
    steps=lines(run/'steps.jsonl')
    if steps:
        pinned(run/'steps.jsonl')
    e=prior['start']
    preserve={}
    for i in range(e+5,prior['end']+1,5):
        if not (run/f'epoch_{i:03}.json').exists():
            break
        for j in range(i-4,i+1):
            f=run/f'epoch_{j:03}.json'
            require(read(f)['last']==j*21 and read(f)['steps']==21,'committed epoch')
            preserve[f.name]=pinned(f)
        for label in tags(i-5,i):
            for ext in ('.npz','.claim','.json'):
                k='val/'+label+ext
                preserve[k]=pinned(run/k)
            doc=read(run/f'val/{label}.json')
            require(doc['predictions']['sha']==preserve[f'val/{label}.npz'] and
                    doc['checkpoint']==read(f)['checkpoint']['sha'],'validation checkpoint')
        e=i
    for i in range(prior['start']+5 if prior['start'] else 0,e+1,5):
        if i==0 and e==0:
            continue
        for ext in ('.json','.pt'):
            k=f'checkpoints/E{i:03}'+ext
            preserve[k]=pinned(run/k)
        require(read(run/f'checkpoints/E{i:03}.json')['sha']==preserve[f'checkpoints/E{i:03}.pt'],'checkpoint pin')
    result=schedule(prior,e,steps,charges,resample=True)
    owners={k:prior.get('owners',{}).get(k,prior['id']) for k in preserve}
    return dict(**result,repair=prior['id'],reuse=preserve,owners=owners,history_close=sha256(job/'CLOSE.json'))


def publish_prefix(c,out):
    """Copy sealed prefix archives after the training subprocess exits. No deserialization of VAL here."""
    if not c.get('repair'):
        return
    old=ROOT/'jobs'/safe_id(c['repair'])
    require(sha256(old/'CLOSE.json')==c['history_close'] and
            sha256(old/'MANIFEST.json')==read(old/'CLOSE.json')['manifest'],'changed failure archive')
    roster=read(old/'MANIFEST.json')
    start,stop=c['start'],c['resume_epoch']
    require(out==ROOT/'jobs'/safe_id(c['id'])/'run' and out.resolve(strict=True)==out
            and start<=stop<c['end'] and stop%5==0 and c['prefix']==21*(stop-start),'archive boundary')
    epochs=range(start+5,stop+1,5)
    wanted={f'epoch_{e:03}.json' for e in range(start+1,stop+1)}
    wanted.update(f'checkpoints/E{e:03}.'+ext for e in ([0] if not start and stop else [])+list(epochs)
                  for ext in ('json','pt'))
    wanted.update('val/'+t+'.'+ext for t in tags(start,stop) for ext in ('json','npz','claim'))
    require(set(c['reuse'])==wanted,'prefix allowlist')
    for name,pin in c['reuse'].items():
        src=old/'run'/name
        to=out/name
        require(roster['run/'+name][0]==pin and src.resolve(strict=True)==src and src.stat().st_nlink==1
                and sha256(src)==pin,'restart file')
        to.parent.mkdir(exist_ok=True)
        require(to.parent.resolve(strict=True)==to.parent and to.parent.stat().st_dev==out.stat().st_dev,
                'prefix destination')
        import shutil
        with src.open('rb') as fs,to.open('xb') as ft:
            shutil.copyfileobj(fs,ft,length=1048576)
            ft.flush()
            os.fsync(ft.fileno())
        require(sha256(to)==pin,'restart copy')
        sync(to.parent)


def prefix(c,out,log):
    if not c.get('repair'):
        return {}
    old=ROOT/'jobs'/safe_id(c['repair'])
    require(sha256(old/'CLOSE.json')==c['history_close'] and
            sha256(old/'run/steps.jsonl')==read(old/'MANIFEST.json')['run/steps.jsonl'][0],'changed failure journal')
    rows=lines(old/'run/steps.jsonl')
    for r in rows[:c['prefix']]:
        log.write(json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')
    log.flush()
    os.fsync(log.fileno())
    return {r['step']:r for r in rows[c['prefix']:]}


def record_failure(key,reason,action,regression,commit):
    from .archive import restore
    from .link import upload,readback
    require(all(isinstance(s,str) and s.strip() for s in (reason,action,regression)),'fault evidence required')
    doc=restore(safe_id(key),failed=True)
    loc=private()/'segments'/key
    path=private()/f'ledger/dispatch/{key}.json'
    require(doc['node']==read(path)['node'] and not (private()/f"accepted/{doc['node']}.json").exists(),
            'already archived')
    fix=dict(protocol=PIN,id=key,close=doc['close'],manifest=doc['manifest'],failure=sha256(loc/'FAILURE.json'),
             cause=reason,repair=action,regression=regression,commit=commit)
    dst=ROOT/'repairs'/(key+'.json')
    receipt=loc/'REPAIR.json'
    seal(receipt,fix)
    upload(dst,receipt.read_bytes())
    require(readback(dst)==fix,'repair receipt')
    return seal(path.with_suffix('.reconciled'),dict(sha=sha256(receipt),action='retry_from_closed_boundary'))
