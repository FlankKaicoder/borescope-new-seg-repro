"""P7 Smoke PT. Separate live capture and independent Windows recovery before deficit-only R5."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import zipfile

from scripts.pcss_phase6b.remote import remote
from tools.exp18.common import sha256,require
from .cache import budget,PY,sha
from .storage import R3,RETAIN,REMOTE
from .evaluate import save
from .mirror import mirror
from .policy import GIB,MIB,forecast

BASE=Path(os.environ['P8_ARCH'])
DEST=BASE/'legacy_smoke'
P7=Path(os.environ['P7_ARCH'])
ROOT='/root/p7_20261215/'
TASKS=('R03','R04','B01','B02')
ALLOW=[ROOT+f'{t}/smoke01/j0/checkpoints/E{e:03}.pt' for t in TASKS for e in (0,5)]

SOURCE=r"""
import hashlib,os,sys,stat,json,gzip
from pathlib import Path
assert __debug__
assert allowed==[f'/root/p7_20261215/{t}/smoke01/j0/checkpoints/E{e:03}.pt'
                 for t in ('R03','R04','B01','B02') for e in (0,5)]
def check(p):
    assert p.resolve(strict=True)==p and str(p) in allowed
    s=p.lstat()
    assert stat.S_ISREG(s.st_mode) and s.st_uid==0 and s.st_nlink==1
    assert s.st_dev==os.stat('/root').st_dev and 25000000<s.st_size<51000000
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode,s.st_blocks]
def read(p):
    before=check(p)
    with p.open('rb') as f:
        assert os.fstat(f.fileno()).st_ino==before[1]
        data=f.read()
    assert check(p)==before and data.startswith(b'PK')
    h=hashlib.sha256(data).hexdigest()
    meta={}
    for path in (p.with_suffix('.receipt.json'),*(p.parents[1]/n for n in
                 ('START.json','DONE.json','RESUME.json','POLICY.json'))):
        assert path.resolve(strict=True)==path and path.is_file()
        meta[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    side=json.loads(p.with_suffix('.receipt.json').read_bytes())
    assert side['sha256']==h and side['bytes']==len(data)
    return dict(path=str(p),stat=before,sha256=h,meta=meta),data
"""


def read(p):
    return json.loads(p.read_bytes())


def server(code):
    return remote(PY,('allowed='+repr(ALLOW)+'\n'+SOURCE+code).encode())


def guard(rows):
    for name,pin in [('R3_G0_02.json',R3),('RETENTION_G0_02.json',RETAIN)]:
        require(sha256(BASE/name)==pin,'protection pin')
    frozen=read(BASE/'R3_G0_02.json')
    live=read(BASE/'RETENTION_G0_02.json')
    protected=set(frozen['files'])|{x[0] for rows in live.values() for x in rows}
    inode={(x['device'],x['inode']) for x in frozen['files'].values() if x.get('inode')}
    require([x['path'] for x in rows]==ALLOW and len(frozen['files'])==19402,'scope')
    for x in rows:
        require(x['path'] not in protected and tuple(x['stat'][:2]) not in inode and
                not any(x['path'].startswith(p.rstrip('/')+'/') for p in frozen['protected_roots']),
                'protected state')


def original(t):
    folder=P7/'_packages'/(t.lower()+'-smoke01')
    info=read(folder/'VERIFIED.json')
    archive=folder/'RESULTS.tar.gz'
    sums=folder/'LOCAL_SHA256SUMS'
    require(info['status']=='VERIFIED' and info['stage']==folder.name and
            sha256(archive)==info['sha256'] and archive.stat().st_size==info['archive_bytes']
            and sha256(sums)==info['local_member_manifest_sha256'],'old package')
    expected={line[66:]:line[:64] for line in sums.read_text().splitlines()}
    seen=set()
    with tarfile.open(archive,'r:gz') as tar:
        for m in tar:
            require(m.isfile() and m.name in expected and m.name not in seen and
                    m.name.startswith(t+'/smoke01/j0/') and '..' not in m.name,'old member')
            require(sha(tar.extractfile(m).read())==expected[m.name]==sha256(P7/m.name)
                    and (P7/m.name).stat().st_size==m.size,'old restore')
            seen.add(m.name)
    require(seen==set(expected) and len(seen)==info['member_count'],'old inventory')
    return info['sha256']


def capture(verify_only=False):
    import torch
    from tools.exp18.checkpoint import state_hash
    torch.set_num_threads(1)
    budget(BASE,GIB)
    DEST.mkdir(exist_ok=True)
    live=DEST/'LIVE.json'
    if not live.exists() and not verify_only:
        rows=json.loads(server('print(json.dumps([read(Path(p))[0] for p in allowed]))'))
        guard(rows)
        save(live,rows)
    rows=read(live)
    guard(rows)
    copies=[]
    for i,r in enumerate(rows):
        t=TASKS[i//2]
        if i%2==0:
            prior=original(t)
        path=P7/r['path'][len(ROOT):]
        d=path.parents[1]
        for name,h in r['meta'].items():
            require(sha256((path.parent if name.endswith('.receipt.json') else d)/name)==h,'metadata')
        side=read(path.with_suffix('.receipt.json'))
        start=read(d/'START.json')
        done=read(d/'DONE.json')
        require(start['bindings']['execution_id']==t and start['stage']==done['stage']=='smoke'
                and done['status']=='TRAIN_COMPLETE' and done['effective_updates']==105 and
                done['endpoint']['checkpoint']==read(d/'checkpoints/E005.receipt.json'),'closed Smoke')
        require(sha256(path)==r['sha256']==side['sha256'] and path.stat().st_size==r['stat'][2]
                ==side['bytes'],'live vs history')
        dst=DEST/(t+'_'+path.name+'.gz')
        if not dst.exists() and not verify_only:
            chunk=server(f"""
r,b=read(Path(allowed[{i}]))
assert r=={r!r}
z=gzip.compress(b,compresslevel=2,mtime=0)
sys.stdout.buffer.write(hashlib.sha256(z).digest()+z)
""")
            require(hashlib.sha256(chunk[32:]).digest()==chunk[:32] and
                    sha(gzip.decompress(chunk[32:]))==r['sha256'],'receive')
            with dst.open('xb') as f:
                f.write(chunk[32:])
                f.flush()
                os.fsync(f.fileno())
        with gzip.open(dst,'rb') as f:
            b=f.read()
        require(sha(b)==r['sha256'] and len(b)==r['stat'][2],'readback')
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            require(z.testzip() is None,'PT CRC')
        state=torch.load(io.BytesIO(b),weights_only=True,map_location='cpu')
        require(state['epoch']==side['epoch']==(i%2)*5 and state['step']==side['step']==(i%2)*105
                and state['bindings']==start['bindings'] and state_hash(state)==side['payload_state_sha256']
                and state_hash(state['state'])==side['role_state_sha256']['MASTER'] and
                state_hash(state['ema']['state'])==side['role_state_sha256']['EMA'],'PT state')
        copies.append(dict(source=r,archive=dst.name,archive_sha=sha256(dst),
                           bytes=dst.stat().st_size,legacy=prior))
        print(dst.name,'VERIFIED',flush=True)
    index=DEST/'INDEX.json'
    if not verify_only:
        save(index,copies)
    require(read(index)==copies,'new archive index')
    print('INDEX',sha256(index))
    return copies


def rotate(task,apply,index):
    require(task in ('C01','B02','C02'),'remaining arms')
    book=mirror()
    record,=[r for r in book['rows'] if r['job'].startswith(task+'_smoke_') and r['status']=='PASS']
    job=record['job']
    require(not book['reserved'] and not any(r['job'].startswith(task+'_formal_') for r in book['rows']),
            'no active claim')
    result=BASE/'ledger'/job/'RESULT.json'
    summary=read(result)['summary']
    proof=read(Path('results/pcss_phase8')/task/'smoke/ARCHIVE.json')
    folder=BASE/'packages'/job
    require(sha256(result)==record['receipt'] and proof==read(folder/'VERIFIED.json') and
            proof['status']=='VERIFIED' and sha256(folder/'restored/j1/DONE.json')==summary['done'],
            'verified Smoke')
    require(sha256(DEST/'INDEX.json')==index,'pin')
    copies=capture(True)
    # These four P7 Smoke runs have no downstream formal/restore dependencies in Phase 8.
    full=dict(p7_smoke=copies,p8={p.parent.name:read(p) for p in sorted(
              (BASE/'packages').glob('*/VERIFIED.json'))})
    pin=DEST/(task+'_INDEX.json')
    save(pin,full)
    require(read(pin)==full and job in full['p8'] and sha256(DEST/'INDEX.json')==index,'global readback')
    target=8*GIB+forecast(task,41,40,summary['max_pt'],summary['max_npz'],128*MIB)
    fields=dict(receipt_folder='legacy_smoke_receipts',rows=copies,index=index,
                rotate=apply,task=task,smoke=job,smoke_sha=summary['done'],target=target)
    out=json.loads(server('\n'.join(k+'='+repr(v) for k,v in fields.items())+'\n'+REMOTE))
    out.update(index=index,global_index=sha256(pin),job=job)
    if apply:
        save(DEST/(task+'_ROTATION.json'),out)
    print(out)


if __name__=='__main__':
    if sys.argv[1:]==['capture']:
        capture()
    else:
        op,task,index=sys.argv[1:]
        require(op in ('inspect','rotate'),'R5 operation')
        rotate(task,op=='rotate',index)
