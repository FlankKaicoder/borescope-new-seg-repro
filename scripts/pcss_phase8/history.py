"""Verify only the six frozen H200/F50 archives. Never extract or unpickle."""
from pathlib import Path
import hashlib, os, io, zipfile, tarfile, gzip, json

def rd(path):
    return path.read_text(encoding="utf-8-sig")

def audit(root):
    pk=root/'_packages'
    tasks='B02 R01 F01 F02 F03 F04'.split()
    results={}
    if not __debug__:
        raise RuntimeError("Assertions required")
    for t in tasks:
        results[t]=check(root,pk,t)
    return results

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def check(root,pk,t):
    d=pk/(t.lower()+'-formal01')
    a=json.loads(rd(d/'REMOTE_INVENTORY.json'));v=json.loads(rd(d/'VERIFIED.json'))
    package=d/'ARM.tar.gz'
    assert v['sha256'] in rd(Path('results/pcss_phase7',t.lower(),'formal01','ARCHIVE.json'))
    assert v['remote_inventory_sha256']==sha(d/'REMOTE_INVENTORY.json') and v['sha256']==sha(package) and v['archive_bytes']==package.stat().st_size
    members={r['member']:r for r in a['members']}
    assert len(members)==v['member_count']==len(a['members'])
    assert all('test' not in key.lower() and '..' not in key.split('/') and not key.startswith('/') for key in members)
    assert all(Path(row['relative']).as_posix()==row['relative'] and not Path(row['relative']).is_absolute() and '..' not in Path(row['relative']).parts and key.endswith('/'+row['relative']) for key,row in members.items())
    pt=npz=0
    with gzip.open(package,'rb') as gz:
        with tarfile.open(mode='r|',fileobj=gz) as tar:
            for obj in tar:
                assert obj.isfile() and obj.name in members
                row=members.pop(obj.name)
                data=tar.extractfile(obj).read()
                assert len(data)==row['bytes']==obj.size and hashlib.sha256(data).hexdigest()==row['sha256']
                if obj.name.endswith(('.pt','.npz')):
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        assert z.testzip() is None and len(z.namelist())>0
                    if obj.name.endswith('.pt'):
                        pt+=1
                        rec=json.loads(rd((root/t/'input01'/row['relative']).with_suffix('.receipt.json')))
                        assert rec['sha256']==row['sha256'] and rec['bytes']==row['bytes']
                    else:
                        npz+=1
                        assert sha(root/t/'input01'/row['relative'])==row['sha256']
        while gz.read(2**20): pass
    assert not members and (pt,npz)==((11,20) if t.startswith('F') else (41,80))
    print(t,v['member_count'],pt,npz,'OK',flush=True)
    return dict(status='PASS_H1', archive=v['sha256'], inventory=v['remote_inventory_sha256'],
             members=v['member_count'], checkpoints=pt, predictions=npz, archive_bytes=v['archive_bytes'])

if __name__=='__main__':
    result=audit(Path(os.environ["P7_ARCH"]))
    with Path('results/pcss_phase8/g0/H1.json').open('x', encoding='utf-8', newline='\n') as f:
        print(json.dumps(result, indent=2),file=f)
