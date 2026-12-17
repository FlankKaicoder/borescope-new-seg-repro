"""Read-only R5 cache capture. Never retire a file from this program."""
from pathlib import Path
import json
import os
import gzip
import hashlib
import shutil

from scripts.pcss_phase6b.remote import remote
from tools.exp18.common import require,sha256,write_json_exclusive,digest

BASE=Path('/root/p7_20261215')
SUFFIX='runtime/tmp/torchinductor_root/precompiled_headers/cylmy3yysf67n6jehyxeyrjk723cprcekhspzm54t5oiduzm5ejy.h.gch'
DIRS=['a02_hist42_01','a02_hist142_01','D01/l1_01','D01/smoke01/pcss/run/s01','D01/formal/pcss/run/s01',
      *(a+'/'+s+'/s01' for a in ('D02AP','D02NP') for s in ('l1_01','smoke01','formal'))]
WHITELIST=['/root/p7_20261215/'+p+'/'+SUFFIX for p in DIRS]
SERVER=r"""
import os,sys,gzip,hashlib,stat,json
from pathlib import Path
def check(p):
    assert p.resolve(strict=True)==p and str(p) in allowed
    s=p.lstat()
    assert stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==0
    assert s.st_size==115198612 and s.st_dev==os.stat('/root').st_dev
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_mode,s.st_blocks]
def read(p):
    before=check(p)
    with open(p,'rb') as f:
        assert os.fstat(f.fileno()).st_ino==before[1]
        data=f.read()
    assert check(p)==before and data.startswith(b'gpch')
    return dict(path=str(p),stat=before,sha256=hashlib.sha256(data).hexdigest()),data
"""
PY="CUDA_VISIBLE_DEVICES='' /root/p5env_y26_seed42_20261210/.venv/bin/python -B -"


def server(code):
    return remote(PY,('allowed='+repr(WHITELIST)+'\n'+SERVER+code).encode())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def budget(root,extra):
    used=sum(f.stat().st_size for f in root.rglob('*') if f.is_file())
    require(used+extra<60*2**30 and shutil.disk_usage(root).free-extra>80*2**30,'Windows cap')


def capture():
    root=Path(os.environ['P8_ARCH'])
    dest=root/'cache'
    dest.mkdir(exist_ok=True)
    frozen=json.loads((root/'R3_G0_02.json').read_bytes())
    live=json.loads((root/'RETENTION_G0_02.json').read_bytes())
    protected=set(frozen['files'])|{x[0] for rows in live.values() for x in rows}
    inode={(x['device'],x['inode']) for x in frozen['files'].values() if x.get('inode')}
    require(len(frozen['files'])==19402 and len(WHITELIST)==11,'inventory')
    budget(root,2*2**30)
    rows=json.loads(server("print(json.dumps([read(Path(x))[0] for x in allowed]))"))
    require([x['path'] for x in rows]==WHITELIST,'cache list')
    for x in rows:
        require(x['path'] not in protected and tuple(x['stat'][:2]) not in inode
                and not any(x['path'].startswith(r.rstrip('/')+'/') for r in frozen['protected_roots']),
                'protected cache')
    snapshot=dest/'INVENTORY.json'
    if not snapshot.exists():
        write_json_exclusive(snapshot,rows)
    require(json.loads(snapshot.read_bytes())==rows,'cache changed')
    copies=[]
    for j,r in enumerate(rows):
        path=dest/f'cache{j:02}.gch.gz'
        if not path.exists():
            code=f"""
row,data=read(Path(allowed[{j}]))
assert row=={r!r}
packed=gzip.compress(data,compresslevel=2,mtime=0)
sys.stdout.buffer.write(hashlib.sha256(packed).digest()+packed)
"""
            b=server(code)
            require(hashlib.sha256(b[32:]).digest()==b[:32] and sha(gzip.decompress(b[32:]))==r['sha256'],
                    'receipt')
            with path.open('xb') as f:
                f.write(b[32:])
                f.flush()
                os.fsync(f.fileno())
        with gzip.open(path,'rb') as f:
            raw=f.read()
            require(len(raw)==r['stat'][2] and sha(raw)==r['sha256'],'independent restore')
        copies.append(dict(source=r,archive=path.name,bytes=path.stat().st_size,archive_sha=sha256(path)))
        print('CACHE_VERIFIED',j,path.stat().st_size,flush=True)
    index=dest/'INDEX.json'
    if not index.exists():
        write_json_exclusive(index,copies)
    require(json.loads(index.read_bytes())==copies,'readback index')
    print('INDEX',sha256(index),sum(x['bytes'] for x in copies))


if __name__=='__main__':
    capture()
