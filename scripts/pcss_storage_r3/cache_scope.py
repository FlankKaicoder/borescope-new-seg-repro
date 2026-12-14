"""Separate, versioned whitelist for retired, isolated TRAIN scan caches only."""
from governance import *
import subprocess
import re

REMOTE=r"""
import os,sys,re,hashlib,json,stat,subprocess
from pathlib import Path
from collections import Counter
pattern=re.compile(r'/root/(?:p2h200_seed42_20261207(?:_r2)?|p3h200_seed42_20261208|p4h200_seed142_20261208_r2|p5h200_y26_seed42_20261210(?:_r[23]|_lambda12)?)/(formal|smoke)/(j[01]|c[0-4]|pcss)/epoch_cache/(\d{6})_[a-f0-9]{32}/dataset/labels_[a-f0-9]{32}\.cache')
def evidence(p):
    assert p.is_file() and p.resolve(strict=True)==p
    return p.read_bytes()
def digest(raw):
    return hashlib.sha256(raw).hexdigest()
def source(p):
    s=p.lstat()
    assert stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_dev==os.stat('/').st_dev
    return dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,allocated_bytes=s.st_blocks*512,nlink=s.st_nlink,
                mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
def examine(path):
    match=pattern.fullmatch(path)
    assert match
    stage,arm,gen=match.groups()
    p=Path(path)
    assert p.resolve(strict=True)==p
    folder=p.parent.parent
    owner=folder.parent.parent
    if stage=='formal' and owner.parent.parent.name in ('p5h200_y26_seed42_20261210','p5h200_y26_seed42_20261210_r2'):
        return dict(hold='failure context')
    done=evidence(owner/'DONE.json')
    terminal=json.loads(done)
    assert terminal['TEST']==0 and terminal['arm']==arm and terminal['effective_updates']==(4200 if stage=='formal' else (105 if path.startswith('/root/p5') else 21))
    raw=evidence(folder/'manifest.json')
    m=json.loads(raw)
    assert len(m['packets'])==21 and m['epoch']==int(gen)
    tag={'manifest_sha256':digest(json.dumps(m,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())}
    checks=(folder/'retire_begin.json',folder/'retire_commit.json',folder.parent/'_commits'/(folder.name+'.json'))
    assert all(json.loads(evidence(x))==tag for x in checks)
    assert all(x['file']==f'batch_{i:03d}.packet' and not os.path.lexists(folder/x['file']) for i,x in enumerate(m['packets']))
    identity=source(p)
    assert identity['bytes']==508957 and digest(evidence(p))=='e3827df07b3cb8baa7a1f478c0d0f492be62f93f096d4b8e265d4d69e5565b9e'
    frag=subprocess.check_output(['/usr/sbin/filefrag','-v',path],text=True,timeout=10)
    extents=re.findall(r'^\s*\d+:\s*.*$',frag,re.M)
    assert extents and not re.search(r'shared|delalloc|unknown|unwritten|inline',frag,re.I) and source(p)==identity
    return dict(**identity,extent_count=len(extents),extent_sha256=digest('\n'.join(extents).encode()),
                done_sha256=digest(done),generation_sha256=digest(raw))
"""
def survey(r,key):
    files=roster(r)
    ssh=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no',
         '-o','HostKeyAlias='+key,'borescope7','/root/miniconda3/bin/python -B -']
    body=REMOTE+'\npaths='+repr(list(files))+'\n'+"""
observed={}
for path in paths:
    try:
        observed[path]=examine(path)
    except (AssertionError,KeyError,ValueError,OSError,subprocess.SubprocessError) as err:
        observed[path]=dict(hold=type(err).__name__+':'+str(err)[:80],line=sys.exc_info()[-1].tb_next.tb_lineno)
print(json.dumps(observed))
"""
    proc=subprocess.run(ssh,input=body.encode(),stdout=subprocess.PIPE,check=True,timeout=240)
    z=json.loads(proc.stdout)
    check(set(z)==set(files),'Scan scope')
    save(r/'cache-sweep.json',z)
    print(Counter((x.get('hold','CLEAR'),x.get('line')) for x in z.values()))

def roster(r):
    files=[x for x in rows(r.parents[1]/'files.csv') if re.match('exp18/pcss-phase[2-5]-',x['archive']) and x['server_path'].endswith('.cache')]
    check(len(files)==len(set(x['server_path'] for x in files))==3088,'Inventory drift')
    check(all(x['sha256']=='e3827df07b3cb8baa7a1f478c0d0f492be62f93f096d4b8e265d4d69e5565b9e'
            and int(x['bytes'])==508957 and x['server_path'].endswith('/'+x['member']) for x in files),'Identity drift')
    return {x['server_path']:x for x in files}

if __name__=='__main__' and sys.argv[1]=='survey':
    survey(Path(sys.argv[2]),os.environ['R3_KEY'])

def bind(r):
    root=r.parents[1]
    q=r/'cache-verification/verified'
    report=load(q/'summary.json')
    first=load(r/'index/RETENTION_STATUS_UPDATE.json')
    check(report['status']=='PASS' and sha(q/'packages.json')==report['packages_sha256'] and
          report['index_sha256']==load(r/'index/PUBLISHED.json')['after'],'Wrong catalogue')
    check(first['before_sha256']==report['index_sha256']['files.csv'] and first['after_sha256']==sha(root/'files.csv') and
          sha(root/'index.csv')==first['package_index_sha256'],'Transition chain')
    pkgs=load(q/'packages.json')
    data=load(r/'cache-sweep.json')
    inventory=roster(r)
    old=load(r/'protection/PROTECTED_AFTER.json')
    avoid={(x['device'],x['inode']) for x in old['files'].values()}
    check(old['status']=='PASS' and load(r/'protection/PROTECTED_INDEPENDENT_DIFF.json')['status']=='PASS','Protection drift')
    plans=[]; by_path={}; used={}
    for p,x in sorted(inventory.items()):
        z=data[p]
        if 'hold' in z:continue
        check(p not in old['files'] and not any(p.startswith(d+'/') for d in old['protected_roots'])
              and (z['device'],z['inode']) not in avoid,'Protected overlap')
        pkg=pkgs[x['archive']]
        check(pkg['status']=='PASS' and pkg['gzip_crc'] and pkg['restore'] and pkg['cache_members']>0,'Archive gate')
        file=root/x['archive']
        st=file.stat()
        stamp=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
        check(stamp==[pkg[k] for k in ('device','inode','bytes','mtime_ns','ctime_ns')] and file.resolve(strict=True)==file,'Changed package')
        used[x['archive']]=dict(archive=x['archive'],archive_path=file.as_posix(),expected_sha256=pkg['sha256'],stamp=stamp,**pkg)
        x1=dict(server_path=p,source='phase_'+p[7]+'_train_cache',archive=x['archive'],member=x['member'],mount='/',
            sha256=x['sha256'],archive_sha256=pkg['sha256'],archive_verified='PATH_SIZE_SHA256_VERIFIED',
            dependency='TRAIN isolation only; fresh UUID required; retired generation, closed arm',**z)
        plans.append(x1)
        by_path[p]=dict(**x1,observed_bytes=z['bytes'],observed_sha256=x['sha256'],status='PASS')
    check(len(plans)==len({(x['device'],x['inode']) for x in plans})==2861 and
          len(data)==3088 and len(used)==35,'Unreviewed roster')
    buf=csv_bytes(list(plans[0]),plans)
    items={x['server_path']:x for x in csv.DictReader(io.StringIO(buf.decode()))}
    future,_,n=change(root,items,set(items),(root/'files.csv').read_bytes())
    receipt=dict(status='PASS',csv_sha256=digest(buf),row_count=len(plans),packages=list(used.values()),item_by_path=by_path,
        verified_count=len(plans),source_receipt_sha256=sha(q/'packages.json'))
    gate=dict(status='PASS',count=len(plans),manifest_sha256=digest(buf),allocated=sum(x['allocated_bytes'] for x in plans),
        index={'files.csv':first['after_sha256'],'index.csv':first['package_index_sha256']},files_before=n,
        protected_sha256=sha(r/'protection/PROTECTED_AFTER.json'),inventory_sha256=sha(r/'cache-sweep.json'),
        protected_endpoint_sha256=sha(r/'protection/PROTECTED_ENDPOINTS_LIVE.csv'),prospective_sha256=digest(future))
    dest=r/'cache-cleanup'
    dest.mkdir()
    save(dest/'AUTHORIZED_MANIFEST.csv',buf)
    save(dest/'LOCAL_ARCHIVE_PREFLIGHT.json',receipt)
    save(dest/'GATE.json',gate)
    save(r/'retired_candidates.csv',buf)
    save(r/'cache-holds.csv',csv_bytes(['server_path','reason'],[dict(server_path=p,reason=z['hold']) for p,z in data.items() if 'hold' in z]))
    print(gate,sha(dest/'GATE.json'),sha(dest/'LOCAL_ARCHIVE_PREFLIGHT.json'))

if __name__=='__main__' and sys.argv[1]=='freeze':
    bind(Path(sys.argv[2]))
