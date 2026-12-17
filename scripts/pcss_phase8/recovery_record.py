"""Keep both halves of the B01 observer repair, over and above the normal ARM archive."""
import gzip
import io
import os
import tarfile
import json
import hashlib
from scripts.pcss_phase6b.remote import run
from tools.exp18.common import sha256,require
from .paired import BASE,OUT,read
from .evaluate import save
from .cache import budget
from .policy import GIB


def capture():
    budget(BASE,GIB)
    initial='B01_formal_01'
    job='B01_resume_01'
    old=BASE/'ledger'/initial
    home=BASE/'ledger'/job
    claim=read(home/'CLAIM.json')
    parent=claim['dependencies']['resume']
    closed=read(home/'CLOSE.json')
    require(parent['original']==sha256(old/'CLAIM.json')==read(old/'CLOSE.json')['claim']
            and parent['closed']==0 and parent['orphan']==[] and closed['status']=='PASS'
            and closed['receipt']==sha256(home/'RESULT.json')
            and closed['claim']==sha256(home/'CLAIM.json'),'recovery binding')
    files=[job+'/'+n for n in ('stdout','stderr','CLAIM.json','events.jsonl','CLOSE.json','RESULT.json')]
    files.extend(initial+'/'+n for n in ('j1/run/s01/in/POOL.json','j1/run/s01/u32/args.yaml',
                                        'j1/run/recovery_01/u32/args.yaml','stderr','CLOSE.json'))
    prefix='cd /root/p8_20261218/jobs && '
    names=' '.join(files)
    pins={s[66:]:s[:64] for s in run(prefix+'sha256sum -- '+names).decode().splitlines()}
    archive=home/'RECOVERY.tar.gz'
    if not archive.exists():
        data=run(prefix+'tar -czf - -- '+names)
        with archive.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    contents={}
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(archive.read_bytes())),mode='r:') as tar:
        for m in tar:
            require(m.isfile() and m.name in files and m.name not in contents,'recovery member')
            b=tar.extractfile(m).read()
            require(len(b)==m.size and hashlib.sha256(b).hexdigest()==pins[m.name],'recovery readback')
            contents[m.name]=b
    require(set(contents)==set(files) and pins[initial+'/stderr']==
            '42b160ef10e128ab46cbab6ea74a0a0c1c6f8301f44429ee28fff0bc74179a34'
            and pins[initial+'/CLOSE.json']==sha256(old/'CLOSE.json') and all(
            pins[job+'/'+p]==sha256(home/p) for p in ('CLAIM.json','CLOSE.json','RESULT.json')),
            'recovery metadata')
    result=dict(job=job,original=initial,original_code=read(old/'CLAIM.json')['code'],
                execution_code=claim['code'],original_source=parent['policy_source'],
                recovered_source=parent['execution_source'],boundary=0,
                archive=sha256(archive),members=pins,charge=closed['charge'])
    save(home/'SUPPLEMENT.json',result)
    save(OUT/'B01/RECOVERY.json',result)
    print(result['archive'],result['charge'])


if __name__=='__main__':
    capture()
