"""Drop only clean, recoverable cache pages via read-only POSIX file hints. No data mutation."""
from pathlib import Path
import json
import os
import re
import stat
import time
from .policy import ROOT,PIN,PY,GIB,STO,safe_id,read,require,sha256,seal,private
from .resources import snapshot,bind
from .rotation import PCH,identity,no_open


def allowed(member):
    return member==PCH or re.fullmatch(r'run/(checkpoints/E\d{3}\.pt|val/\d{3}_(MASTER|EMA)_(STANDARD|FIXED)\.npz)',member) is not None


def gap(s):
    from .resources import forecast
    return max(0,STO['free_ram']*GIB+12*GIB+forecast()['shm']-s['available'])


def hint(path,record):
    require(identity(path)==record[1:],'file metadata before advice')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(fd)
        require([s.st_size,s.st_dev,s.st_ino,s.st_mtime_ns,s.st_ctime_ns,s.st_mode]==record[1:] and
                stat.S_ISREG(s.st_mode) and s.st_nlink==1,'read-only file descriptor')
        os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    require(identity(path)==record[1:],'file metadata after advice')


def advise(request):
    import fcntl
    from .supervise import validate_sources
    from .authority import authority
    lock=(ROOT/'GPU.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(request['protocol']==PIN and request['authority']==authority(server=True) and
            request['deployment']==validate_sources()['commit'] and request['script']==_script_pin and
            not (ROOT/'accepted'/(safe_id(request['node'])+'.json')).exists(),'advice binding')
    require(all((p/'CLOSE.json').is_file() for p in (ROOT/'jobs').iterdir()),'open claim')
    initial=snapshot()
    bind(initial,request['host'])
    work=[]
    for key,r in request['closed'].items():
        job=ROOT/'jobs'/safe_id(key)
        c=read(job/'CLOSE.json')
        require(c['id']==key and c['manifest']==sha256(job/'MANIFEST.json')==r['manifest']
                and sha256(job/'CLOSE.json')==r['close'],'closed file inventory')
        if c['ok']:
            ack=read(ROOT/'accepted'/(safe_id(r['node'])+'.json'))
            require(ack['id']==key and ack['windows_index']==r['verified'],'Windows acceptance')
        else:
            require(read(ROOT/'repairs'/(key+'.json'))['failure']==r['verified'],'Windows failure proof')
        for name,record in read(job/'MANIFEST.json').items():
            src=job/name
            if allowed(name) and src.exists() and record[1]>=1024*1024:
                require(identity(src)==record[1:],'candidate identity')
                work.append((c['end'],record[1],key,name,record))
    no_open({(r[2],r[3]) for *_,r in work})
    log=[]
    for _,_,key,name,record in sorted(work,reverse=True):
        s=snapshot()
        bind(s,initial)
        if not gap(s):
            break
        require(s['gpu'][2]==0 and s['gpu'][0]>=STO['min_gpu_mib'],'active GPU owner')
        hint(ROOT/'jobs'/key/name,record)
        log.append([key,name,record[0],gap(s)])
    now=snapshot()
    return dict(before=gap(initial),remaining=gap(now),rows=log,files_removed=0,after=now)


def improve(deployment,node,host):
    import subprocess
    from .authority import authority
    from .coordinator import env,root_for
    from .link import remote
    source=Path(__file__).read_bytes()
    require(source==subprocess.check_output(['git','show','HEAD:scripts/pcss_phase9/cache_advice.py']),
            'uncommitted maintenance')
    root=private()
    closed={}
    for p in (root/'segments').glob('*/CLOSE.json'):
        name='VERIFIED.json' if read(p)['ok'] else 'FAILURE.json'
        key=p.parent.name
        path=p.parent/name
        proof=read(path)
        require(proof['id']==key and proof['manifest']==sha256(p.parent/'MANIFEST.json')
                and proof['close']==sha256(p),'private proof')
        closed[key]=dict(manifest=proof['manifest'],close=proof['close'],node=proof['node'],verified=sha256(path))
    req=dict(protocol=PIN,authority=authority(),deployment=deployment,script=sha256(Path(__file__)),node=node,
             closed=closed,host=host)
    loc=root/'ledger/cache_advice'/str(time.time_ns())
    seal(loc/'REQUEST.json',req)
    code=b'_script_pin='+repr(req['script']).encode()+b'\n__package__="scripts.pcss_phase9"\n'+source
    code+=b'\nprint(json.dumps(advise('+repr(req).encode()+b')))\n'
    data=json.loads(remote(env(root_for(deployment))+f'{PY} -B -',code,timeout=240))
    require(data['files_removed']==0 and all(key in closed and allowed(name) and n>0
            for key,name,_,n in data['rows']),'advice bounds')
    bind(data['after'],host)
    seal(loc/'RESULT.json',data)
    print('RAM_CACHE_ADVICE',len(data['rows']),data['before'],data['remaining'],flush=True)
    return data
