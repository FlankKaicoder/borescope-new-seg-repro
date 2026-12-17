"""Narrow R5 for archived GCC headers only. Check first, rotate only a measured deficit."""
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
from .cache import WHITELIST,server,sha,budget
from .policy import ARMS,forecast,GIB,MIB
from .mirror import mirror
from tools.exp18.common import require,sha256,write_json_exclusive

INDEX='033ba8203d2978501889259e4f1c24a613f86720cfb21e61d939135d0a5a32fb'
R3='9f801d988e1dac89900037542f8330ac960c5438e2346a9d7928d9a2509e7498'
RETAIN='2c16fd1a1a9b6e7baa0676d9d2d49ac0773241627b73199f8f6594890fc3b719'
REMOTE=r"""
import fcntl,time
assert __debug__
root=Path('/root/p8_20261218')
assert root.resolve(strict=True)==root
assert receipt_folder in ('cache_receipts','legacy_smoke_receipts')
proof=root/receipt_folder
if rotate:
    lock=(root/'GPU.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    proof.mkdir(mode=0o700,exist_ok=True)
    assert proof.resolve(strict=True)==proof
    for job in (root/'jobs').iterdir():
        assert (job/'CLOSE.json').is_file()
def space():
    s=os.statvfs(root)
    return s.f_bavail*s.f_frsize
def stamp(path,body):
    with path.open('x') as stream:
        json.dump(body,stream,sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    fd=os.open(proof,os.O_RDONLY|os.O_DIRECTORY)
    os.fsync(fd)
    os.close(fd)
def idle(path,ref):
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or int(proc.name)==os.getpid():
            continue
        try:
            cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ')
            assert str(path.parents[3]).encode() not in cmd,'runtime owner active'
            assert not str((proc/'cwd').resolve(strict=True)).startswith(str(path.parents[3])+'/')
            for link in (proc/'fd').iterdir():
                try:
                    s=link.stat()
                except FileNotFoundError:
                    continue
                assert (s.st_dev,s.st_ino)!=tuple(ref['stat'][:2]),'in use'
            for line in (proc/'maps').read_text(errors='replace').splitlines():
                parts=line.split(maxsplit=5)
                assert str(path) not in line and int(parts[4])!=ref['stat'][1],'mapped'
        except (FileNotFoundError,ProcessLookupError):
            continue
current=space()
eligible=[]
removed=[]
for i,r in enumerate(rows):
    ref=r['source']
    p=Path(allowed[i])
    prior=proof/(str(i)+'.json')
    if prior.is_file():
        done=json.loads(prior.read_bytes())
        assert not os.path.lexists(p) and done['source']==ref and done['index']==index
        removed.append(i)
        continue
    assert ref['path']==str(p) and not (proof/(str(i)+'.intent')).exists()
    assert read(p)[0]==ref
    idle(p,ref)
    eligible.append(i)
assert current+sum(rows[i]['source']['stat'][6]*512 for i in eligible)>=target,'insufficient whitelist'
result=dict(start=current,eligible=eligible,previous=removed,rotated=[],target=target)
if rotate:
    sm=root/'jobs'/smoke/('j0' if task[0]=='A' else 'j1')/'DONE.json'
    assert hashlib.sha256(sm.read_bytes()).hexdigest()==smoke_sha
    for i in eligible:
        if space()>=target:
            break
        ref=rows[i]['source']
        p=Path(allowed[i])
        info=dict(source=ref,index=index,archive=rows[i]['archive_sha'],before=space(),at=time.time(),arm=task)
        assert read(p)[0]==ref
        idle(p,ref)
        fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            assert check(p)==ref['stat']
            stamp(proof/(str(i)+'.intent'),info)
            s=os.stat(p.name,dir_fd=fd,follow_symlinks=False)
            assert (s.st_dev,s.st_ino,s.st_ctime_ns,s.st_nlink)==(ref['stat'][0],ref['stat'][1],ref['stat'][4],1)
            os.unlink(p.name,dir_fd=fd)
            os.fsync(fd)
        finally:
            os.close(fd)
        assert not os.path.lexists(p)
        info.update(after=space())
        stamp(proof/(str(i)+'.json'),info)
        result['rotated'].append(i)
    assert space()>=target
result['end']=space()
print(json.dumps(result))
"""


def assess(task,rotate=False):
    root=Path(os.environ['P8_ARCH'])
    require(task in ARMS,'arm')
    budget(root,GIB)
    for name,pin in [('cache/INDEX.json',INDEX),('R3_G0_02.json',R3),('RETENTION_G0_02.json',RETAIN)]:
        require(sha256(root/name)==pin,'protection pin')
    frozen=json.loads((root/'R3_G0_02.json').read_bytes())
    live=json.loads((root/'RETENTION_G0_02.json').read_bytes())
    protected=set(frozen['files'])|{x[0] for rows in live.values() for x in rows}
    inode={(x['device'],x['inode']) for x in frozen['files'].values() if x.get('inode')}
    rows=json.loads((root/'cache/INDEX.json').read_bytes())
    require([r['source']['path'] for r in rows]==WHITELIST and len(rows)==11,'whitelist')
    for i,r in enumerate(rows):
        x=r['source']
        require(x['path'] not in protected and tuple(x['stat'][:2]) not in inode
                and not any(x['path'].startswith(p.rstrip('/')+'/') for p in frozen['protected_roots']),
                'protected cache')
        name=root/'cache'/f'cache{i:02}.gch.gz'
        require(sha256(name)==r['archive_sha'] and name.stat().st_size==r['bytes']
                and sha(gzip.decompress(name.read_bytes()))==x['sha256'],'archive unavailable')
    job=done=''
    pt=npz=0
    if rotate:
        book=mirror()
        record,=[r for r in book['rows'] if r['job'].startswith(task+'_smoke_') and r['status']=='PASS']
        require(not book['reserved'] and not any(r['job'].startswith(task+'_formal_') for r in book['rows']),
                'rotation dependency')
        job=record['job']
        result=json.loads((root/'ledger'/job/'RESULT.json').read_bytes())['summary']
        done,pt,npz=result['done'],result['max_pt'],result['max_npz']
    pairs=ARMS[task]['epochs']//5
    target=8*GIB+forecast(task,pairs+1,pairs,pt,npz,128*MIB)
    fields=dict(receipt_folder='cache_receipts',rows=rows,index=INDEX,rotate=rotate,task=task,smoke=job,smoke_sha=done,target=target)
    report=json.loads(server('\n'.join(k+'='+repr(v) for k,v in fields.items())+'\n'+REMOTE))
    if rotate:
        write_json_exclusive(root/'cache'/(task+'_ROTATION.json'),report)
    print(report)


if __name__=='__main__':
    require(len(sys.argv) in (2,3) and sys.argv[1] in ('inspect','rotate')
            and (len(sys.argv)==3 or sys.argv[1]=='inspect'),'scope')
    task=sys.argv[2] if len(sys.argv)==3 else 'A01'
    if sys.argv[1]=='rotate':
        proof=json.loads((Path(os.environ['P8_ARCH'])/'ledger'/
              next(v['job'] for v in mirror()['rows'] if v['job'].startswith(task+'_smoke_')
                   and v['status']=='PASS')/'RESULT.json').read_bytes())
        receipt=json.loads((Path('results/pcss_phase8')/task/'smoke/ARCHIVE.json').read_bytes())
        folder=Path(os.environ['P8_ARCH'])/'packages'/receipt['job']
        require(receipt['status']=='VERIFIED' and json.loads((folder/'VERIFIED.json').read_bytes())==receipt
                and sha256(folder/'restored/j0/DONE.json' if task[0]=='A' else folder/'restored/j1/DONE.json')==
                proof['summary']['done'],'Smoke verification before cache rotation')
    assess(task,sys.argv[1]=='rotate')
