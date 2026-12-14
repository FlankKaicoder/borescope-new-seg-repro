"""Read-only inventory for the third pass. No recursive access to data roots."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REMOTE=r"""
import os,stat,sys,subprocess,re,hashlib,json,datetime,collections
from pathlib import Path
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def ident(p):
    s=p.lstat()
    return dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,allocated_bytes=s.st_blocks*512,
                mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,nlink=s.st_nlink)
old,requested=payload
out=dict(start=datetime.datetime.now().astimezone().isoformat(),old={},inventory={},terminals={},disk={},groups={})
for d in ['/','/root/autodl-tmp','/tmp','/dev/shm']:
    s=os.statvfs(d)
    out['disk'][d]=dict(available=s.f_bavail*s.f_frsize,total=s.f_blocks*s.f_frsize,device=os.stat(d).st_dev,free_inodes=s.f_ffree)
for path in old:
    p=Path(path)
    assert p.is_absolute() and '..' not in p.parts and not re.search(r'test|dataset|/images/|/labels/|损伤训练数据集',path,re.I)
    # Parent components verified separately, even on missing leaves.
    for parent in reversed(p.parents):
        if parent.is_symlink():raise ValueError('parent link')
    out['old'][path]=os.path.lexists(p)
for suffix,arms in [('',('j0',)),('_r2',('j0',)),('_r3',('j0','j1','pcss')),('_lambda12',('pcss',))]:
    base=Path('/root/p5h200_y26_seed42_20261210'+suffix)
    assert base.resolve(strict=True)==base
    launch=base/('admission_recovery/EXIT_CODE' if suffix=='_r3' else 'LAUNCH_EXIT.txt')
    assert int(launch.read_text())==int(suffix in ('','_r2'))
    smoke=json.loads((base/'SMOKE_EXIT.json').read_bytes())
    assert set(smoke)==({'pcss'} if suffix=='_lambda12' else {'pcss','j0','j1'}) and not any(smoke.values())
    out['terminals'][base.name]=dict(smoke=smoke,exit_code=int(launch.read_text()),formal={})
    for arm in arms:
        status=json.loads((base/('FORMAL_EXIT_'+arm+'.json')).read_bytes())
        term='HOLD.json' if suffix in ('','_r2') else 'DONE.json'
        assert status['terminal_file']==term and status['arm']==arm and status['returncode']==int(term=='HOLD.json')
        assert sha(base/'formal'/arm/term)==status['terminal_sha256']
        out['terminals'][base.name]['formal'][arm]=status
    for stage,names in [('formal',arms),('smoke',smoke)]:
        for name in names:
            owner=base/stage/name
            assert owner.resolve(strict=True)==owner
            if stage=='smoke':assert (owner/'DONE.json').is_file()
            for p in (owner/'checkpoints').iterdir():
                if p.suffix=='.pt':assert str(p) in requested
for path in requested:
    p=Path(path)
    assert re.fullmatch(r'/root/p5h200_y26_seed42_20261210[^/]*/.+',path) and not re.search('test|dataset|/images/|/labels/',path,re.I)
    assert p.resolve(strict=True)==p and stat.S_ISREG(p.lstat().st_mode)
    row=ident(p)
    row['sha256']=sha(p)
    if p.suffix=='.pt':
        rec=p.with_suffix('.receipt.json')
        x=json.loads(rec.read_bytes())
        assert x['file']=='checkpoints/'+p.name and x['epoch']==int(p.stem[1:]) and x['bytes']==row['bytes'] and x['sha256']==row['sha256']
        row['checkpoint_receipt_sha256']=sha(rec)
    assert all(row[k]==v for k,v in ident(p).items())
    proc=subprocess.run(['/usr/sbin/filefrag','-v',path],capture_output=True,text=True,check=True)
    lines=re.findall(r'^\s*\d+:\s*.*$',proc.stdout,re.M)
    row['extent_count']=len(lines)
    row['extent_sha256']=hashlib.sha256('\n'.join(lines).encode()).hexdigest()
    row['physical_ok']=bool(lines) and not re.search('shared|delalloc|unknown|unwritten|inline',proc.stdout,re.I)
    out['inventory'][path]=row
for d in sorted(os.listdir('/root')):
    if not re.fullmatch('p[2345][a-z0-9_]+',d):continue
    base='/root/'+d
    if os.path.islink(base):continue
    for root,ds,fs in os.walk(base,followlinks=False):
        ds[:]=[x for x in ds if not re.search('test|dataset|images|labels|raw|frozen|original',x,re.I) and not os.path.islink(root+'/'+x)]
        for x in fs:
            if 'test' in x.lower():continue
            p=root+'/'+x
            s=os.lstat(p)
            if not stat.S_ISREG(s.st_mode):continue
            k=d+'/'+p[len(base)+1:].split('/')[0]+' '+(os.path.splitext(x)[1] or '(none)')
            t=out['groups'].setdefault(k,[0,0,0]);t[0]+=1;t[1]+=s.st_size;t[2]+=s.st_blocks*512
out['gpu']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
out['tasks']=subprocess.check_output(['ps','-eo','pid,comm,etime'],text=True)
out['end']=datetime.datetime.now().astimezone().isoformat()
print(json.dumps(out))
"""
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def run(r,key):
    old=[]
    for name,sha in [('pcss-phase2-storage-governance-20261208','7d3a8f81d52c5b9e930101da5f1cd03c7fc0fc80d18d13d12b88f31bdbd60e9a'),
                     ('pcss-phase4-storage-governance-20261210','58bd8faaf8c4fa392a8e3642f2edc30b0257ae8b8661fc086bfc26aa7ca3de3a')]:
        p=r.parent/name/'authorized-cleanup/AUTHORIZED_MANIFEST.csv'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        old += [x['server_path'] for x in readcsv(p)]
    files=[x for x in readcsv(r.parents[1]/'files.csv') if x['server_path'].startswith('/root/p5h200_') and x['server_path'].endswith('.pt')]
    files += [x for x in readcsv(r/'supplement/files.csv') if x['server_path'].endswith('.gch')]
    files += [x for x in json.loads((r/'packets/before.json').read_bytes()) if x['server_path'].endswith('.packet')]
    paths={x['server_path']:x for x in files}
    assert len(old)==len(set(old))==462 and len(paths)==len(files)==312
    src='payload='+repr((old,list(paths)))+'\n'+REMOTE
    result=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no',
               '-o','HostKeyAlias='+key,'borescope7','/root/miniconda3/bin/python -B -'],input=src.encode(),stdout=subprocess.PIPE,check=True,timeout=300)
    data=json.loads(result.stdout)
    with (r/'LIVE_SWEEP.json').open('xb') as out:out.write(result.stdout)
    assert set(data['inventory'])==set(paths) and not data['gpu']
    assert not any(data['old'].values())
    for path,x in data['inventory'].items():
        assert x['sha256']==paths[path]['sha256'] and x['bytes']==int(paths[path]['bytes'])
    print(data['disk'],data['tasks'],len(paths),'matched')
if __name__=='__main__':
    if sys.flags.optimize:raise RuntimeError('Do not use -O')
    run(Path(sys.argv[1]),sys.argv[2])
