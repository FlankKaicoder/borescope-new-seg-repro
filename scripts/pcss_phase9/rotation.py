"""B1 rotation after an independent segment CLOSE and a complete Windows deserialization.
There is no wildcard unlink of an experiment directory.
"""
from pathlib import Path
import os
import re
import stat
import sys
import time
from .policy import ROOT,STO,PIN,CAL,safe_id,require,seal,read,sha256,digest,private,sync
from .resources import snapshot,bind,forecast,gaps
from .supervise import accepted


def candidates(records,calibrated):
    newest={}
    for c,table in records:
        if c['stage']=='formal':
            newest[c['task']]=max(c['end'],newest.get(c['task'],0))
    by_key={}
    for c,index in records:
        if c['stage'] not in ('smoke','legacy','disabled','formal'):
            continue
        key=c['id']
        for k,v in index.items():
            m=re.fullmatch(r'run/checkpoints/E(\d{3})\.pt',k)
            if m:
                e=int(m[1])
                if c['stage']=='formal':
                    if e>=newest[c['task']]-5 or (c['arm']=='J0' and not calibrated and e in CAL['states']):
                        continue
                elif c['stage']=='smoke' and not c.get('cold_passed'):
                    continue
            elif not re.fullmatch(r'run/val/\d{3}_(MASTER|EMA)_(STANDARD|FIXED)\.npz',k):
                continue
            by_key.setdefault(key,{})[k]=v
    return by_key


def inventory():
    root=ROOT/'accepted'
    rows=[]
    for f in sorted(root.glob('*.json')):
        if f.stem=='calibrate':
            continue
        key=accepted(f.stem)
        job=ROOT/'jobs'/key
        c=read(job/'CLAIM.json')
        if c['stage']=='smoke':
            c['cold_passed']=(root/f"cold_{c['task']}.json").exists()
        require(sha256(job/'MANIFEST.json')==read(f)['manifest'],'closed inventory')
        rows.append((c,read(job/'MANIFEST.json')))
    calibrated=(root/'calibrate.json').exists() and (ROOT/'LAMBDA.json').exists() and not (ROOT/'INVALID.json').exists()
    return candidates(rows,calibrated)


def identity(f):
    s=f.lstat()
    require(f.resolve(strict=True)==f and stat.S_ISREG(s.st_mode) and s.st_nlink==1 and
            s.st_uid==0 and s.st_dev==ROOT.stat().st_dev,'safe regular file '+str(f))
    return [s.st_size,s.st_dev,s.st_ino,s.st_mtime_ns,s.st_ctime_ns,s.st_mode]


def no_open(handles):
    mine=os.getpid()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==mine:
            continue
        try:
            for p in (proc/'fd').iterdir():
                try:
                    s=p.stat()
                except FileNotFoundError:
                    continue
                require((s.st_dev,s.st_ino) not in handles,'held fd')
            for line in (proc/'maps').read_text().splitlines():
                fields=line.split(None,5)
                major,minor=fields[3].split(':')
                require((os.makedev(int(major,16),int(minor,16)),int(fields[4])) not in handles,'mapped file')
        except (FileNotFoundError,ProcessLookupError):
            continue


def verify_local(key):
    from .archive import read_index
    local=private()/'segments'/safe_id(key)
    proof=read(local/'VERIFIED.json')
    ack=read(private()/'accepted'/(proof['node']+'.json'))
    require(proof['id']==key and ack['id']==key and ack['windows_index']==sha256(local/'VERIFIED.json')
            and proof['close']==sha256(local/'CLOSE.json') and proof['manifest']==sha256(local/'MANIFEST.json')
            and read_index(local/'restored',read(local/'MANIFEST.json'))==proof['content'],'B1 Windows replay')
    return ack


def rotate(req):
    import fcntl
    from .queue import graph
    lock=(ROOT/'GPU.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(all((p/'CLOSE.json').exists() for p in (ROOT/'jobs').iterdir()),'unclosed jobs')
    loc=ROOT/'rotations'/safe_id(req['ticket'])
    loc.mkdir()
    require(req['protocol']==PIN,'protocol')
    s=snapshot()
    bind(s,req['origin'])
    require(s['gpu'][2]==0 and s['gpu'][0]>=STO['min_gpu_mib'],'wait for idle GPU')
    next_job=graph()['nodes'][req['node']]
    require(not (ROOT/'accepted'/(req['node']+'.json')).exists(),'obsolete forecast')
    n=next_job['stage']
    if n=='formal':
        need=forecast(5+int(next_job['start']==0),10,**req['maxima'])
    elif n=='calibrate':
        need=forecast(0,0,cache=req['cache'])
        require(0<=req['cache']<=STO['server_cache_gib']*2**30,'cache')
    else:
        need=forecast(2 if n in ('smoke','legacy','disabled') else 0,int(n=='history'),packets=n!='history')
    prior=gaps(s,need)
    require(prior['root']>0 and prior['data']==prior['shm']==0,'no relevant volume deficit')
    eligible=inventory()
    work={}
    for key,ack in req['verified'].items():
        require(read(ROOT/'accepted'/(safe_id(ack['node'])+'.json'))==ack,'B1 receipt')
        for k,rec in eligible.get(key,{}).items():
            target=ROOT/'jobs'/key/k
            if target.exists():
                require(identity(target)==rec[1:] and sha256(target)==rec[0],'server metadata '+k)
                work[target]=rec
    no_open({(v[2],v[3]) for v in work.values()})
    seal(loc/'BEFORE.json',dict(origin=s,need=need,gaps=prior,approved=req['verified'],
                                 candidates={str(p):v for p,v in work.items()}))
    used=0
    for target,rec in sorted(work.items(),key=lambda x:-x[1][1]):
        live=snapshot()
        bind(live,s)
        if not gaps(live,need)['root']:
            break
        token=loc/f'{used:04}'
        seal(token.with_suffix('.intent'),dict(path=str(target),identity=rec,at=time.time()))
        require(identity(target)==rec[1:] and sha256(target)==rec[0],'final compare')
        no_open({(rec[2],rec[3])})
        require(identity(target)==rec[1:],'last identity')
        target.unlink()
        sync(target.parent)
        require(not target.exists(),'retirement')
        seal(token.with_suffix('.done'),dict(intent=sha256(token.with_suffix('.intent')),at=time.time()))
        used+=1
    now=snapshot()
    return seal(loc/'END.json',dict(count=used,after=now,gaps=gaps(now,need)))


if __name__=='__main__':
    req=read(ROOT/'rotations'/(safe_id(sys.argv[1])+'.json'))
    print(rotate(req))
