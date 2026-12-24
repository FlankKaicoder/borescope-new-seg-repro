"""Windows receiver. The tar stream is transient and the restored directory is the primary archive."""
import io
import hashlib
import json
import os
import re
import tarfile
import time
from pathlib import Path, PurePosixPath
from .policy import (ROOT,OUT,private,PIN,PLAN,CAL,GIB,STO,require,seal,read,sha256,safe_id,digest)
from .link import remote,readback,upload,windows_space


def clean_name(name):
    rel=PurePosixPath(name)
    require(name==rel.as_posix() and not rel.is_absolute() and '..' not in rel.parts
            and not any(x.lower()=='test' for x in rel.parts) and not re.search(r'[\\:\x00-\x1f]',name),
            'unsafe member '+name)
    return rel


def restore_package(blob,target,index):
    require(len({k.casefold() for k in index})==len(index),'case collision')
    target.mkdir(parents=True,exist_ok=True)
    seen=set()
    with tarfile.open(mode='r|',fileobj=io.BytesIO(blob)) as tar:
        for item in tar:
            rel=clean_name(item.name)
            name=rel.as_posix()
            require(item.isfile() and name in index and name not in seen and item.size==index[name][1],
                    'nonfile, size drift or duplicate')
            p=target/rel
            require(p.resolve()==p,'reparse path')
            p.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256()
            src=tar.extractfile(item)
            if not p.exists():
                # Keep staging on the same volume without lengthening deep compiler-cache names.
                tmp=target/f'.p9-part-{time.time_ns()}'
                require(tmp.name not in index and tmp.resolve()==tmp and p.parent.resolve(strict=True)==p.parent
                        and target.stat().st_dev==p.parent.stat().st_dev,'temporary archive path')
                with tmp.open('xb') as f:
                    while block:=src.read(1048576):
                        f.write(block)
                        h.update(block)
                    f.flush()
                    os.fsync(f.fileno())
                require(h.hexdigest()==index[name][0] and sha256(tmp)==index[name][0],'bad stream')
                tmp.rename(p)
            else:
                require(hashlib.file_digest(src,'sha256').hexdigest()==index[name][0] and sha256(p)==index[name][0],
                        'reconnected file differs')
            seen.add(name)
    require(seen==index.keys(),'missing members')
    return hashlib.sha256(blob).hexdigest()


def read_index(target,index):
    observed={}
    for name,info in index.items():
        p=target/clean_name(name)
        require(p.resolve(strict=True)==p and p.stat().st_nlink==1 and
                p.stat().st_size==info[1] and sha256(p)==info[0], 'restored member '+name)
        observed[name]=info[:2]
    return digest(observed)


def validate_counts(c,counts):
    require(set(counts)==set(c['reserve']) and all(type(v) is int and 0<v<=c['reserve'][k]
            for k,v in counts.items()),'accounting range')
    if c['stage']=='calibrate':
        require(counts['virtual'] in (6*counts['combinations'],11*counts['combinations']),'virtual count')
    else:
        require(counts==c['reserve'],'accounting completeness')


def verify(job,index,c):
    from .state import load
    import torch
    import numpy as np
    torch.set_num_threads(2)
    t=job/'restored'
    run=t/'run'
    require(read(t/'CLAIM.json')==c and c['protocol']==PIN,'restore binding')
    done=read(run/'DONE.json')
    validate_counts(c,done['counts'])
    import collections
    journal=collections.Counter(json.loads(r)['kind'] for r in (run/'charges.jsonl').read_bytes().splitlines())
    require(done['claim']==sha256(t/'CLAIM.json') and dict(journal)==done['counts']
            and done['charges']==sha256(run/'charges.jsonl'),'restore DONE')
    phase=c['stage']
    if phase=='calibrate':
        from .calibration import decide,projections
        from .measurement import fetch_cache
        info=read(run/'LAMBDA.json')
        grid=read(run/'FROZEN.json')
        choices={tuple(map(int,k.split('_'))):v['plan'] for k,v in grid.items()}
        require(sha256(run/'FROZEN.json')==info['inputs'] and sha256(run/'LAMBDA.json')==done['decision']
                and info['status']=='PASS' and info['protocol']==PIN and info['source']==c['commit'],'decision identity')
        for i in range(info['trial']+1):
            trial=read(run/f'VIRTUAL_{i}.json')
            dec=decide(choices,trial['records'])
            pred=projections(choices,trial['records'],i)
            require(sha256(run/'INITIAL.json')==info['initial'] and dec==read(run/'INITIAL.json')
                    and trial['decision']==pred and pred['status']==('PASS' if i==info['trial'] else 'HALVE_ONCE')
                    and trial['weights']==[x/(2**i) for x in dec['weights']],'decision replay')
        require(info['combinations']==len(trial['records'])==done['counts']['combinations']
                and info['virtual']==done['counts']['virtual']==(6+5*i)*info['combinations'],'verified actual usage')
        require(info['weights']==trial['weights'] and info['evidence']==sha256(run/f'VIRTUAL_{i}.json')
                and info['cache_manifest']==sha256(run/'CACHE.json'),'lambda binding')
        root=private()/'gradients'/c['id']
        for name,r in read(run/'CACHE.json').items():
            require(read(root/'index'/(name+'.json'))==r,'cache index')
            fetch_cache(root/'restored'/(name+'.pt'),r)
        return dict(states={},predictions={},decision=info)
    if phase=='formal':
        epochs=list(range(c['start']+5,c['end']+1,5))
        pts=([0] if c['start']==0 else [])+epochs
    elif phase in ('smoke','legacy','disabled'):
        epochs=[]
        pts=[0,5]
    elif phase=='history':
        epochs=[c['end']]
        pts=[]
    else:
        pts=epochs=[]
    require(sorted(p.name for p in (run/'checkpoints').glob('*.pt'))==[f'E{e:03}.pt' for e in pts],
            'checkpoint roster')
    states={}
    for e in pts:
        p=run/f'checkpoints/E{e:03}.pt'
        x=load(p)
        owner=c.get('owners',{}).get(f'checkpoints/E{e:03}.pt',c['repair']) if f'checkpoints/E{e:03}.pt' in c.get('reuse',{}) else c['id']
        require(x['bindings']['run']==owner and x['identity']['arm']==c['arm']
                and x['identity']['seed']==c['seed'] and x['ema']['updates']==e*21
                and x['scheduler']['last_epoch']==e-1 and len(x['state'])>=561,'restore state')
        states[str(e)]=sha256(p)
    expected=set()
    predictions={}
    for e in epochs:
        for role in (['MASTER'] if phase=='history' else PLAN['val']['roles']):
            for mode in (['STANDARD'] if phase=='history' else PLAN['val']['modes']):
                tag=f'{e:03}_{role}_{mode}'
                expected.add(tag)
                r=read(run/'val'/(tag+'.json'))
                p=run/'val'/(tag+'.npz')
                info=r['predictions']
                owner=c.get('owners',{}).get('val/'+tag+'.json',c['repair']) if 'val/'+tag+'.json' in c.get('reuse',{}) else c['id']
                require(r['epoch']==e and r['role']==role and r['mode']==mode and r['binding']['run']==owner
                        and r['evaluation_sha256']==digest(r['evaluation']) and sha256(p)==info['sha']
                        and (phase=='history' or r['checkpoint']==states[str(e)]),'VAL identity')
                with np.load(p,allow_pickle=False) as pack:
                    order=pack['order']
                    scores=pack['native_conf']
                    require(len(scores)==info['count'] and np.array_equal(np.sort(order),np.arange(len(scores)))
                            and np.all(np.diff(scores[order])<=0) and
                            hashlib.sha256(order.tobytes()).hexdigest()==info['order'] and
                            hashlib.sha256(scores.tobytes()).hexdigest()==info['scores']
                            and len([k for k in pack.files if k.endswith('_image_id')])==154,'order')
                predictions[tag]=info['sha']
    require({p.stem for p in (run/'val').glob('*.npz')}==expected,'prediction roster')
    if phase!='history':
        steps=[json.loads(r) for r in (run/'steps.jsonl').read_bytes().splitlines()]
        n=c.get('prefix',0)+sum(c['reserve'].get(k,0) for k in ('engineering','formal','replay'))
        require(len(steps)==n and all(x['step']==c['start']*21+i and x['amp_skips']==0 and x['adamw_calls']==1
                 for i,x in enumerate(steps,1)), 'restored calls')
        if c.get('observer'):
            from .qualification import check_rows
            check_rows(c,steps)
            if phase=='smoke':
                require([r['step'] for r in steps if r['observation'] is not None]==
                        [u for u in PLAN['observations'] if u<=106],'smoke observations')
        if phase=='formal':
            want=[u for u in PLAN['observations'] if c['arm']!='J0' and c['start']*21<u<=c['end']*21]
            require(n==525 and [r['step'] for r in steps if r['observation'] is not None]==want and
                    len(want)==c['reserve'].get('diagnostics',0)+len(c.get('seen',[])),'sparse positions')
            if c.get('repair'):
                old=private()/'segments'/c['repair']
                require(sha256(old/'CLOSE.json')==c['history_close'] and
                        all(sha256(run/k)==pin for k,pin in c['reuse'].items()),'previous segment prefix')
    return dict(states=states,predictions=predictions)


def chunks(index):
    # Keep a large member (compiler PCH) intact. Checkpoint and prediction groups stay under 96 MiB.
    require(index and len({n.casefold() for n in index})==len(index),'case collision')
    group={}
    size=0
    for key in sorted(index):
        clean_name(key)
        rec=index[key]
        require(0<=rec[1]<256*2**20,'individual member bound')
        if group and size+rec[1]>96*2**20:
            yield group
            group={}
            size=0
        group[key]=rec
        size+=rec[1]
    yield group


def receive(job,dest,index):
    from .coordinator import retry
    transfers=[]
    for group in chunks(index):
        if all((dest/k).is_file() for k in group):
            read_index(dest,group)
            continue
        names=b''.join(k.encode()+b'\0' for k in group)
        def pull():
            return remote(f'cd {job}; timeout --signal=TERM 900 tar -cf - --no-recursion --null -T -',names,timeout=1500)
        start=time.time()
        data=retry(pull)
        elapsed=time.time()-start
        pin=restore_package(data,dest,group)
        transfers.append(dict(stream=pin,seconds=elapsed,bytes=len(data),index=digest(group)))
        del data
    return transfers


def restore(key,*,failed=False):
    d=ROOT/'jobs'/safe_id(key)
    local=private()/'segments'/key
    c=readback(d/'CLAIM.json')
    close=readback(d/'CLOSE.json')
    require(close['ok'] is (not failed) and close['id']==key==c['id'] and c['protocol']==PIN,'closed identity')
    raw=remote(f'cd {d}; cat MANIFEST.json')
    require(hashlib.sha256(raw).hexdigest()==close['manifest'],'manifest SHA')
    idx=json.loads(raw)
    require('CLAIM.json' in idx and (failed or 'run/DONE.json' in idx) and idx['CLAIM.json'][0]==close['claim'],'closed contents')
    sizes=sum(v[1] for v in idx.values())
    require(sizes<GIB,'bound segment transfer')
    windows_space(private(),sizes+8*1024**2)
    names=sorted(idx)
    for k in names:
        clean_name(k)
    seal(local/'MANIFEST.json',idx)
    require(sha256(local/'MANIFEST.json')==close['manifest'],'canonical Windows inventory')
    seal(local/'CLOSE.json',close)
    start=time.time()
    streams=receive(d,local/'restored',idx)
    transfer=sum(x['seconds'] for x in streams)
    pin=digest(streams)
    independent=read_index(local/'restored',read(local/'MANIFEST.json'))
    details=dict(status='HOLD_EVIDENCE') if failed else verify(local,idx,c)
    doc=dict(node=c['node'],id=key,protocol=PIN,manifest=close['manifest'],close=sha256(local/'CLOSE.json'),
             members=len(idx),content=independent,bytes=sizes,**details)
    proof=local/('FAILURE.json' if failed else 'VERIFIED.json')
    seal(proof,doc)
    require(read(proof)==doc and readback(d/'CLOSE.json')==close,'closed receipt replay')
    seal(private()/f'logs/archive/{key}_{time.time_ns()}.json',
         dict(sha=pin,streams=streams,start=start,transfer=transfer,total=time.time()-start))
    return doc


def close_arm(task,last):
    require(last['node']==f'formal_{task}_200','wrong boundary')
    marks=[]
    states={}
    vals={}
    for end in range(25,201,25):
        key=f'formal_{task}_{end:03}'
        r=last if end==200 else read(private()/f'accepted/{key}.json')
        base=private()/'segments'/r['id']
        receipt=read(base/'VERIFIED.json')
        require(receipt['node']==key and sha256(base/'VERIFIED.json')==r['windows_index']
                and not states.keys() & receipt['states'].keys()
                and not vals.keys() & receipt['predictions'].keys(),'overlapping or missing segment')
        marks.append(r)
        states.update(receipt['states'])
        vals.update(receipt['predictions'])
    require(set(states)=={str(i) for i in range(0,201,5)} and len(vals)==160,'arm completeness')
    from .integrity import close
    engineering=close(task,marks)
    return seal(private()/f'arms/{task}.json',dict(segments=marks,states=states,predictions=vals,
                                                  engineering=engineering,task=task))


def accept(key):
    doc=restore(key)
    receipt={k:doc[k] for k in ('protocol','node','id','manifest','close')}
    receipt.update(windows_index=sha256(private()/'segments'/key/'VERIFIED.json'))
    if doc['node']=='calibrate':
        raw=(private()/'segments'/key/'restored/run/LAMBDA.json').read_bytes()
        receipt['decision']=upload(ROOT/'LAMBDA.json',raw)
    if doc['node'].startswith('formal_') and doc['node'].endswith('_200'):
        receipt['arm_index']=close_arm(doc['node'][7:-4],receipt.copy())
    name=doc['node']+'.json'
    seal(private()/'accepted'/name,receipt)
    upload(ROOT/'accepted'/name,(private()/'accepted'/name).read_bytes())
    require(readback(ROOT/'accepted'/name)==receipt,'cross-host commit')
    return receipt
