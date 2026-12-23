"""B1 rotation after an independent segment CLOSE and a complete Windows deserialization.
There is no wildcard unlink of an experiment directory.
"""
from pathlib import Path
import os
import re
import stat
import sys
import time
from .policy import ROOT,SOURCE,STO,PIN,CAL,safe_id,require,seal,read,sha256,digest,private,sync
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


def legacy_replicas(req,s,deficit):
    from .legacy_storage import validate
    import fcntl
    receipt=req['historical']
    require(receipt['protocol']==PIN and receipt['pin']==req['windows_recovery']
            and receipt['pin']==sha256_local_json({k:v for k,v in receipt.items() if k!='pin'}),'Windows recovery pin')
    kinds=validate(receipt['table'])
    old=Path('/root/p8_20261218')
    lock=(old/'GPU.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(all((p/'CLOSE.json').is_file() for p in (old/'jobs').iterdir() if p.is_dir()),'prior projects not idle')
    prior={}
    for p in (ROOT/'rotations').glob('LEGACY_*/*.intent'):
        ticket=read(p)
        if not p.with_suffix('.done').exists():
            raise ValueError('unreconciled retirement')
        require(read(p.with_suffix('.done'))['intent']==sha256(p),'rotation chain')
        prior[ticket['path']]=ticket['identity']
    work={}
    for path,r in receipt['table'].items():
        p=Path(path)
        require(p.is_absolute() and p.resolve()==p and not p.is_symlink(),'legacy location')
        if path in prior:
            require(not os.path.lexists(p) and prior[path][:2]==r[:2],'retired path reused')
            continue
        # B2 manifests store ctime then mtime. B3 stores mtime then ctime.
        a,b=(r[5],r[4]) if kinds[path]=='B2' else (r[4],r[5])
        now=[r[0],r[1],s['root'][2],r[3],a,b,r[6]]
        require(identity(p)==now[1:],'changed server replica')
        if kinds[path]=='B2':
            job=p.parents[2]
            require(sha256(job/'CLOSE.json')==receipt['documents'][job.name]['close'],'Phase 8 CLOSE')
        else:
            label=p.parts[3]+'_'+p.name+'.gz'
            meta=receipt['documents'][label]['meta']
            require(set(meta)=={p.stem+'.receipt.json','START.json','DONE.json','RESUME.json','POLICY.json'},
                    'Phase 7 metadata')
            for name,pin in meta.items():
                q=(p.parent if name.endswith('.receipt.json') else p.parents[1])/name
                require(q.resolve(strict=True)==q and sha256(q)==pin,'Phase 7 close')
        work[p]=now
    require(sum(p.stat().st_blocks*512 for p in work)>=deficit,'insufficient authorized space')
    # Protect projects addressed by a live process even if its files are not currently open.
    idle_owners(work)
    for p,r in work.items():
        require(identity(p)==r[1:] and sha256(p)==r[0] and identity(p)==r[1:],'restore source changed')
    return work,lock


def idle_owners(work):
    owners={p.parents[2] for p in work}
    for d in Path('/proc').iterdir():
        if not d.name.isdecimal() or int(d.name)==os.getpid():
            continue
        try:
            line=(d/'cmdline').read_bytes()
            cwd=(d/'cwd').resolve(strict=True)
            require(not any(str(k).encode() in line or cwd.is_relative_to(k) for k in owners),'active prior owner')
        except (FileNotFoundError,ProcessLookupError):
            continue


def sha256_local_json(data):
    import hashlib,json
    return hashlib.sha256((json.dumps(data,sort_keys=True,ensure_ascii=False,indent=2,
                                      allow_nan=False)+'\n').encode()).hexdigest()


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
    if 'admission' in req:
        require(read(SOURCE.parent/'DEPLOYED.json')['commit']==req['admission'],'CPU gate source')
        need=forecast()
    elif n=='formal':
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
    historical='historical' in req
    if historical:
        require(not work and req['ticket'].startswith('LEGACY_') and req['verified'],'B1 first')
        work,owner_lock=legacy_replicas(req,s,prior['root'])
        require(not owner_lock.closed,'legacy lock')
    no_open({(v[2],v[3]) for v in work.values()})
    seal(loc/'BEFORE.json',dict(origin=s,need=need,gaps=prior,approved=req['verified'],
                                 candidates={str(p):v for p,v in work.items()}))
    used=0
    for target,rec in sorted(work.items(),key=lambda x:('p7_20261215' in str(x[0]),-x[1][1])):
        live=snapshot()
        bind(live,s)
        if not gaps(live,need)['root']:
            break
        if historical:
            idle_owners([target])
        require(live['gpu'][2]==0 and live['gpu'][0]>=STO['min_gpu_mib'],'device occupied')
        token=loc/f'{used:04}'
        seal(token.with_suffix('.intent'),dict(path=str(target),identity=rec,at=time.time()))
        require(identity(target)==rec[1:] and sha256(target)==rec[0],'final compare')
        no_open({(rec[2],rec[3])})
        current=snapshot()
        bind(current,s)
        require(identity(target)==rec[1:] and gaps(current,need)['root']>0,'last identity or deficit')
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
