"""Release only this run's temporary, SHA-addressed shared-memory probe inputs after readback."""
import json
import os
from pathlib import Path
import tarfile

from scripts.pcss_phase6b.remote import remote
from tools.exp18.common import sha256,require
from .paired import BASE,OUT,read
from .policy import arm_id
from .delivery import PY
from .evaluate import save
from .mirror import mirror

SERVER=r"""
import fcntl,hashlib,stat,os,json,re
from pathlib import Path
assert __debug__
root=Path('/root/p8_20261218')
tmp=Path('/dev/shm/p8_20261218_probes')
assert root.resolve(strict=True)==root and tmp.resolve(strict=True)==tmp
lock=(root/'GPU.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert all((job/'CLOSE.json').is_file() for job in (root/'jobs').iterdir())
def pin(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
assert pin(root/'READOUT.json')==index
assert pin(root/'jobs'/owner/'RESULT.json')==result
items=json.loads((root/'READOUT.json').read_bytes())['records']
assert all(r['temporary'] is True and re.fullmatch('[0-9a-f]{64}',r['sha256']) for r in items)
files=[tmp/(r['sha256']+'.pt') for r in items]
assert len(set(files))==len(files)==len(items) and set(files)==set(tmp.iterdir())
def verify(p):
    s=p.lstat()
    assert stat.S_ISREG(s.st_mode) and s.st_uid==0 and s.st_nlink==1 and s.st_dev==tmp.stat().st_dev
    assert p.resolve(strict=True)==p and pin(p)==p.stem
    return [s.st_dev,s.st_ino,s.st_ctime_ns,s.st_size]
def idle():
    keys={tuple(v[:2]) for v in frozen.values()}
    for q in Path('/proc').iterdir():
        if not q.name.isdecimal() or int(q.name)==os.getpid():
            continue
        try:
            assert str(tmp).encode() not in (q/'cmdline').read_bytes()
            assert str(tmp) not in (q/'maps').read_text(errors='replace')
            for fd in (q/'fd').iterdir():
                try:
                    s=fd.stat()
                except FileNotFoundError:
                    continue
                assert (s.st_dev,s.st_ino) not in keys
        except (FileNotFoundError,ProcessLookupError):
            continue
def record(name):
    with (root/name).open('x') as f:
        json.dump(dict(index=index,owner=owner,files=frozen),f,sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
frozen={p.name:verify(p) for p in files}
idle()
record('READOUT_RELEASE.intent')
fd=os.open(tmp,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
for p in files:
    assert verify(p)==frozen[p.name]
    s=os.stat(p.name,follow_symlinks=False,dir_fd=fd)
    assert [s.st_dev,s.st_ino,s.st_ctime_ns,s.st_size]==frozen[p.name] and s.st_nlink==1
    os.unlink(p.name,dir_fd=fd)
    assert not os.path.lexists(p)
os.fsync(fd)
os.close(fd)
assert not list(tmp.iterdir())
record('READOUT_RELEASE.json')
print(json.dumps(dict(count=len(files),bytes=sum(v[3] for v in frozen.values()),
                      inventory=index,receipt=pin(root/'READOUT_RELEASE.json'))))
"""


def main():
    import hashlib
    book=mirror()
    require(not book['reserved'],'open claims')
    result=read(OUT/'probe/matched.json')
    job=result['receipt']['job']
    require(result['status']=='PASS_TRAIN_READOUT' and job=='HISTORY_readout_01' and
            sha256(BASE/'ledger'/job/'readout.tar.gz')==result['archive'],'verified readout')
    roster=read(BASE/'READOUT.json')
    for r in roster['records']:
        era,t=r['task'].split('-')
        name=f"checkpoints/E{r['epoch']:03}.pt"
        if era=='P8':
            doc=read(OUT/t/'formal/ARCHIVE.json')
            d=BASE/'packages'/doc['job']
            require(read(d/'VERIFIED.json')==doc and sha256(d/'MANIFEST.json')==doc['inventory']
                    and sha256(d/'restored'/arm_id(t)/name)==r['sha256']==
                    read(d/'MANIFEST.json')[arm_id(t)+'/'+name][0],'P8 source')
        else:
            require(era=='P7' and t in ('F01','R01'),'historical sources')
            archive=Path(os.environ['P7_ARCH'])/'_packages'/(t.lower()+'-formal01')/'ARM.tar.gz'
            require(sha256(archive)==read(OUT/'g0/H1.json')[t]['archive'],'P7 archive')
            with tarfile.open(archive,'r:gz') as tar:
                member,=[m for m in tar if m.name.endswith('/'+name)]
                require(member.isfile() and hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                        ==r['sha256'],'P7 source')
    fields=dict(index=sha256(BASE/'READOUT.json'),owner=job,result=result['receipt']['receipt'])
    code='\n'.join(k+'='+repr(v) for k,v in fields.items())+'\n'+SERVER
    receipt=json.loads(remote(f"CUDA_VISIBLE_DEVICES='' {PY} -B -",code.encode()))
    require(receipt['count']==len(roster['records']),'temporary release')
    save(OUT/'probe/SHM.json',receipt)
    print(receipt)


if __name__=='__main__':
    main()
