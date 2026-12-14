"""Adapt the December 8 duplicate packet procedure to the three isolated J0 E131 rebuilds."""
import gzip
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile

AUDIT = r"""
import hashlib, json, os, stat, sys, re, tarfile
from pathlib import Path
base = '/root/p5h200_y26_seed42_20261210_fu2756'
paths = []
def record(p):
    assert p.resolve(strict=True)==p and p.is_file() and p.stat().st_nlink==1
    s=p.stat()
    with p.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
    assert s.st_mtime_ns==p.stat().st_mtime_ns and s.st_ino==p.stat().st_ino
    return dict(server_path=str(p),member=str(p)[1:],bytes=s.st_size,sha256=h,
                mode=oct(stat.S_IMODE(s.st_mode)),uid=s.st_uid,gid=s.st_gid,mtime_ns=s.st_mtime_ns,
                inode=s.st_ino,device=s.st_dev,nlink=s.st_nlink)
for suffix,term,state in [('r2','FORENSIC_RESULT','REPRODUCED'),('','FORENSIC_HOLD','HOLD'),('fix','SEMANTIC_REPAIR_RESULT','PASS')]:
    root=Path(base+suffix)
    assert json.loads((root/(term+'.json')).read_bytes())['status']==state
    cache=root/'fixtures/j0/epoch_cache'
    assert cache.resolve(strict=True)==cache
    p,=[x for x in cache.iterdir() if re.fullmatch(r'000000_[0-9a-f]{32}',x.name)]
    manifest=record(p/'manifest.json')
    data=json.loads((p/'manifest.json').read_bytes())
    assert data['epoch']==130 and len(data['packets'])==21
    if not suffix or suffix=='fix':
        assert data['packets']==orig
    else:
        orig=data['packets']
    for i,item in enumerate(data['packets']):
        assert item['file']==f'batch_{i:03}.packet'
        row=record(p/item['file'])
        assert all(row[k]==item[k] for k in ('sha256','bytes'))
        paths.append(row)
    paths.append(manifest)
if sys.argv[1]=='audit':
    print(json.dumps(paths))
else:
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz',compresslevel=1,bufsize=1024*1024) as tar:
        for i,row in enumerate(paths):
            if i<22 or i%22==21:
                tar.add(row['server_path'],arcname=row['member'],recursive=False)
"""
def sha(f):
    return hashlib.file_digest(f,'sha256').hexdigest()

def verify(path,rows):
    with gzip.open(path) as f:
        while f.read(2**20):
            pass
    with tarfile.open(path,'r|gz',bufsize=2**20) as tar:
        for row,x in zip(rows,tar,strict=True):
            assert x.isreg() and x.name==row['member'] and x.size==row['bytes']
            assert sha(tar.extractfile(x))==row['sha256']
    with path.open('rb') as f:
        return sha(f)

def main(dest,key):
    assert sys.flags.optimize==0
    dest.mkdir()
    ssh=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o','HostKeyAlias='+key,'borescope7']
    def call(mode,output=None):
        return subprocess.run(ssh+['/root/miniconda3/bin/python -B - '+mode],input=AUDIT.encode(),stdout=output or subprocess.PIPE,check=True).stdout
    rows=json.loads(call('audit'))
    (dest/'before.json').write_text(json.dumps(rows,indent=2))
    print('63 source hashes checked, streaming 21 unique E131 packets and three manifests',flush=True)
    temp=dest/'transfer.tar.gz'
    with temp.open('xb') as f:
        call('stream',f)
    expected=rows[:22]+[rows[43],rows[65]]
    transfer=verify(temp,expected)
    import shutil
    with tarfile.open(temp,'r|gz') as tar:
        for j,x in enumerate(tar):
            if j>=21: break
            with (dest/f'{j}.restore').open('xb') as out:
                shutil.copyfileobj(tar.extractfile(x),out)
    path=dest/'e131-rebuilds.tar.gz'
    with tarfile.open(temp,'r:gz') as src, tarfile.open(path,'x:gz',compresslevel=1) as out:
        for i,row in enumerate(rows):
            x=tarfile.TarInfo(row['member'])
            x.mode,x.uid,x.gid,x.size,x.mtime=int(row['mode'],8),row['uid'],row['gid'],row['bytes'],row['mtime_ns']//10**9
            with ((dest/f'{i%22}.restore').open('rb') if i%22!=21 else src.extractfile(row['member'])) as f:
                out.addfile(x,f)
    digest=verify(path,rows)
    assert rows==json.loads(call('audit'))
    (dest/'VERIFIED.json').write_text(json.dumps(dict(status='PASS',archive=path.name,sha256=digest,transfer_sha256=transfer,
        members=len(rows),unique_packets=21,uncompressed_bytes=sum(r['bytes'] for r in rows),archive_bytes=path.stat().st_size),indent=2))
    print('E131 complete',flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
