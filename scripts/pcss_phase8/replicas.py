"""Rotate verified P8 replica files only. Keep the MASTER parent and stage calibration dependencies."""
import json
import os
import re
import sys
from pathlib import Path
from tools.exp18.common import require,sha256,digest
from scripts.pcss_phase6b.remote import remote
from .delivery import PY,BASE,layout
from .mirror import mirror
from .policy import ARMS,GIB,arm_id
from .cache import budget
from .evaluate import save

OUT=Path('results/pcss_phase8').absolute()
KEYS=(0,5,50,100,185,190,195,200)


def read(path):
    return json.loads(path.read_bytes())


def freeze(task):
    require(task in ARMS,'authorized P8 arm')
    budget(BASE,GIB)
    ledger=mirror()
    require(not ledger['reserved'],'active reservation')
    packages={}
    done=arm_id(task)+'/DONE.json'
    for stage in ('smoke','formal'):
        doc=read(OUT/task/stage/'ARCHIVE.json')
        job=doc['job']
        n=5 if stage=='smoke' else ARMS[task]['epochs']
        require(re.fullmatch(task+'_'+stage+'_[0-9]{2}',job) and doc['status']=='VERIFIED'
                and doc['states']==n//5+1,'verified package')
        d=BASE/'packages'/job
        result=BASE/'ledger'/doc['closed']/'RESULT.json'
        record,=[r for r in ledger['rows'] if r['job']==doc['closed'] and r['status']=='PASS']
        require(record['receipt']==sha256(result) and read(d/'VERIFIED.json')==doc and
                sha256(d/'MANIFEST.json')==doc['inventory'],'verified index')
        meta=read(d/'TRANSFER.json')
        require(re.fullmatch(r'ARM[0-9]{2}\.tar\.gz',meta['file']) and
                sha256(d/meta['file'])==meta['sha256']==doc['sha256'],'archive identity')
        src=read(d/'MANIFEST.json')
        recovery=doc['closed'][-2:] if '_resume_' in doc['closed'] else None
        require(sorted(src)==layout(n,recovery,arm_id(task)) and src[done][0]==read(result)['summary']['done'],
                'expected member set')
        if stage=='formal':
            ev=read(OUT/task/'formal/REPLAY.json')
            require(ev['status']=='PASS_G8' and ev['archive']==doc['sha256']
                    and ev['done']==src[done][0],'formal AP verification')
        best=doc['best']['MASTER']
        require(best in range(5,n+1,5),'Best')
        keep=set()
        copies=set()
        if task in ('A01','A02') and stage=='formal':
            keep.add(f'j0/checkpoints/E{best:03}.pt')
            copies={f'j0/checkpoints/E{e:03}.pt' for e in KEYS}-keep
        selected={}
        for k,v in src.items():
            if not k.endswith(('.pt','.npz')) or k in keep:
                continue
            restored=d/'restored'/k
            require(restored.stat().st_size==v[1] and sha256(restored)==v[0],'restored copy')
            selected[k]=[v,k in copies]
        require(copies<=set(selected) and set(keep)<=set(src),'dependencies')
        packages[job]=dict(archive=doc['sha256'],inventory=doc['inventory'],receipt=src[done][0],
                           members=selected,keep={k:src[k] for k in sorted(keep)})
    index={p.parent.name:read(p) for p in sorted((BASE/'packages').glob('*/VERIFIED.json'))}
    frozen=BASE/'rotation'
    frozen.mkdir(exist_ok=True)
    pin=frozen/(digest(index)+'.json')
    save(pin,index)
    require(read(pin)==index and all(k in index for k in packages),'global archive index readback')
    plan=dict(task=task,packages=packages,index=sha256(pin))
    p=frozen/(task+'_PLAN.json')
    save(p,plan)
    require(read(p)==plan,'rotation roster')
    return plan


SERVER=r"""
import hashlib,json,stat,os,time,shutil,fcntl,re
from pathlib import Path
assert __debug__
os.umask(0o077)
root=Path('/root/p8_20261218')
volume=Path('/root/autodl-tmp')
assert root.resolve(strict=True)==root and volume.resolve(strict=True)==volume
task=plan['task']
assert task in ('A01','A02','A03','A04','B01','B02','C01','C02')
lock=(root/'GPU.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for d in (root/'jobs').iterdir():
    assert (d/'CLOSE.json').is_file()
def pin(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p,record):
    assert p.resolve(strict=True)==p
    s=p.lstat()
    assert stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==0
    assert [pin(p),s.st_size,s.st_dev,s.st_ino,s.st_ctime_ns,s.st_mtime_ns,s.st_mode]==record
    assert s.st_ctime_ns==p.lstat().st_ctime_ns
def space(v):
    s=os.statvfs(v)
    assert s.f_favail>=104096
    return s.f_frsize*s.f_bavail
def idle(p,record):
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or int(proc.name)==os.getpid():
            continue
        try:
            assert str(p).encode() not in (proc/'cmdline').read_bytes()
            for f in (proc/'fd').iterdir():
                try:
                    s=f.stat()
                except FileNotFoundError:
                    continue
                assert (s.st_dev,s.st_ino)!=tuple(record[2:4]),'in use'
            for line in (proc/'maps').read_text(errors='replace').splitlines():
                assert str(p) not in line and int(line.split(maxsplit=5)[4])!=record[3],'mapped'
        except (FileNotFoundError,ProcessLookupError):
            continue
def sync(d):
    fd=os.open(d,os.O_DIRECTORY|os.O_RDONLY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
def stamp(p,v):
    with p.open('x') as f:
        json.dump(v,f,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    sync(p.parent)
proof=root/('rotation_'+task)
target=volume/'p8_20261218/restore'/task
initial=space(root)
assert initial>8*2**30 and space(volume)>2**30
if apply:
    proof.mkdir(exist_ok=True)
    assert proof.resolve(strict=True)==proof
    if task in ('A01','A02'):
        for d in [volume/'p8_20261218',target.parent,target]:
            d.mkdir(exist_ok=True)
            assert d.resolve(strict=True)==d
entries=[]
copied=0
need=0
for job,item in sorted(plan['packages'].items()):
    assert re.fullmatch(task+'_(smoke|formal)_[0-9]{2}',job)
    owner=root/'jobs'/job
    assert owner.resolve(strict=True)==owner and pin(owner/('j0' if task[0]=='A' else 'j1')/'DONE.json')==item['receipt']
    for key,record in item['keep'].items():
        verify(owner/key,record)
    for key,(record,stage) in sorted(item['members'].items()):
        assert key.startswith('j0/' if task[0]=='A' else 'j1/') and re.fullmatch(r'j[01]/(checkpoints/E[0-9]{3}\.pt|predictions/[0-9]{3}_(MASTER|EMA)\.npz)',key)
        p=owner/key
        assert key not in item['keep'] and p.parent.resolve(strict=True)==p.parent
        dest=target/p.name if stage else None
        if dest:
            assert task in ('A01','A02') and '_formal_' in job and p.suffix=='.pt'
            if not dest.exists():
                need+=record[1]
            else:
                assert dest.resolve(strict=True)==dest and pin(dest)==record[0]
        receipt=proof/(job+'_'+p.name+'.json')
        evidence=dict(path=str(p),record=record,index=plan['index'],archive=item['archive'],
                      stage=str(dest) if dest else None)
        if receipt.exists():
            assert receipt.resolve(strict=True)==receipt and json.loads(receipt.read_bytes())==evidence
            assert not os.path.lexists(p) and (not dest or dest.exists())
            continue
        verify(p,record)
        idle(p,record)
        assert not receipt.with_suffix('.intent').exists()
        entries.append((p,record,dest,receipt,evidence))
assert space(volume)>2**30+need+2**25
if apply:
    for p,record,dest,receipt,evidence in entries:
        if dest:
            if not dest.exists():
                assert space(volume)>2**30+record[1]+2**25
                verify(p,record)
                with p.open('rb') as src,dest.open('xb') as f:
                    shutil.copyfileobj(src,f,2**20)
                    f.flush()
                    os.fsync(f.fileno())
                sync(dest.parent)
            assert dest.resolve(strict=True)==dest and pin(dest)==record[0]
            copied+=1
    for p,record,dest,receipt,evidence in entries:
        verify(p,record)
        idle(p,record)
        if dest:
            assert pin(dest)==record[0]
        fd=os.open(p.parent,os.O_DIRECTORY|os.O_RDONLY|os.O_NOFOLLOW)
        try:
            stamp(receipt.with_suffix('.intent'),evidence)
            s=os.stat(p.name,dir_fd=fd,follow_symlinks=False)
            assert (s.st_dev,s.st_ino,s.st_ctime_ns,s.st_nlink)==(*record[2:5],1)
            os.unlink(p.name,dir_fd=fd)
            os.fsync(fd)
        finally:
            os.close(fd)
        assert not os.path.lexists(p)
        stamp(receipt,evidence)
        assert json.loads(receipt.read_bytes())==evidence
print(json.dumps(dict(task=task,apply=apply,staged=copied,additional=need,files=len(entries),
                      before=initial,after=space(root),data=space(volume),index=plan['index'])))
"""


def main(task,action):
    require(action in ('inspect','rotate'),'rotation scope')
    plan=freeze(task)
    command='plan='+repr(plan)+'\napply='+repr(action=='rotate')+'\n'+SERVER
    result=json.loads(remote(f"CUDA_VISIBLE_DEVICES='' {PY} -B -",command.encode()))
    require(result['task']==task and result['index']==plan['index'],'rotation receipt')
    if result['apply']:
        save(BASE/'rotation'/(task+'_RESULT.json'),result)
    print(result)


if __name__=='__main__':
    main(*sys.argv[1:])
