"""Collect the final private server ledger after unblinding. No lifecycle commands."""
from pathlib import PurePosixPath
import json
from .policy import ROOT,PY,OUT,PIN,private,read,sha256,require,seal,digest
from .link import remote
from .coordinator import cpu_count,env,root_for,retry
from .study_index import CompletedStudy
from .archive import read_index,receive,clean_name
from .resources import windows_space

SNAP=r"""
from scripts.pcss_phase9.policy import *
from scripts.pcss_phase9.supervise import account,accepted,validate_sources
from scripts.pcss_phase9.resources import bind,snapshot
from scripts.pcss_phase9.authority import authority
from scripts.pcss_phase9.queue import graph
import fcntl,json,os
lock=(ROOT/'GPU.lock').open('rb')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
s=snapshot()
bind(s,origin)
require(s['gpu'][2]==0 and s['gpu'][0]>=STO['min_gpu_mib'],'GPU not idle')
src=validate_sources()
engine=authority(server=True)
physical,clock=account(cpu)
roster={key:accepted(key) for key in graph()['order']}
entries={}
def put(file):
    rel=file.relative_to(ROOT).as_posix()
    st=file.lstat()
    require(file.resolve(strict=True)==file and file.is_file() and st.st_nlink==1 and rel not in entries,
            'nonregular or duplicate metadata '+rel)
    entries[rel]=[sha256(file),st.st_size]
def tree(folder):
    require(folder.resolve(strict=True)==folder and folder.is_dir(),'unsafe control path')
    for p in sorted(folder.iterdir()):
        require(p.name.lower()!='test' and not p.is_symlink(),'unexpected control entry')
        if p.is_dir():
            tree(p)
        else:
            put(p)
for p in sorted(ROOT.iterdir()):
    key=p.name
    if key=='GPU.lock':
        continue
    if key in ('START_V2.json','ENGINEERING_V3.json','GOAL_RESUMED.json','LAMBDA.json'):
        put(p)
    elif key in ('dispatch','admission','repairs','accepted','rotations','packet_retirement','transport','mail',
                 'diagnostic_cache'):
        tree(p)
    elif key in ('jobs','diagnostics'):
        for job in sorted(p.iterdir()):
            if key=='jobs' and not (job/'CLAIM.json').exists():
                require(not list(job.iterdir()),'incomplete job '+job.name)
                continue
            for f in ('MANIFEST.json','CLOSE.json','CLAIM.json'):
                put(job/f)
    elif key=='history':
        for seed in (42,142):
            for name in ['train.json','reference.json']+[f'E{e:03}.pt' for a,e in PLAN['historic_val'] if a==seed]:
                put(p/str(seed)/name)
    elif key.startswith('src_') and len(key)==16:
        for name in ('DEPLOYED.json','SOURCES','source.tar.gz'):
            put(p/name)
    else:
        raise ValueError('unaccounted server directory '+key)
print(json.dumps(dict(index=entries,targets=roster,physical=physical,seconds=clock['gpu_seconds'],
                      source=src,authority=engine)))
"""


def expected(home):
    ledger=home/'ledger'
    table={'START_V2.json':ledger/'ops-v2/START_V2.json',
           'GOAL_RESUMED.json':ledger/'ops-v2/GOAL_RESUMED.json',
           'ENGINEERING_V3.json':ledger/'engineering_v3/ENGINEERING_V3.json'}
    for path in sorted((home/'accepted').glob('*.json')):
        table['accepted/'+path.name]=path
    for job in sorted((home/'segments').iterdir()):
        run=job/'restored'
        tag='jobs/'+job.name+'/'
        table[tag+'CLAIM.json']=run/'CLAIM.json'
        for f in ('CLOSE.json','MANIFEST.json'):
            table[tag+f]=job/f
        if (job/'REPAIR.json').exists():
            table['repairs/'+job.name+'.json']=job/'REPAIR.json'
        if read(run/'CLAIM.json')['stage']=='calibrate' and read(job/'CLOSE.json')['ok']:
            table['LAMBDA.json']=run/'run/LAMBDA.json'
    for probe in sorted((home/'diagnostics').iterdir()):
        tag='diagnostics/'+probe.name+'/'
        for name in ('MANIFEST.json','CLOSE.json'):
            table[tag+name]=probe/name
        table[tag+'CLAIM.json']=probe/'restored/CLAIM.json'
    return table


def reconcile(home,local,index):
    for key,file in expected(home).items():
        require(index[key]==[sha256(file),file.stat().st_size],'cross-host bytes '+key)
    for kind,folder in [('dispatch',home/'ledger/dispatch'),('accepted',home/'accepted')]:
        require({p.name for p in folder.glob('*.json')}==
                {PurePosixPath(k).name for k in index if k.startswith(kind+'/') and k.endswith('.json')},
                'remote '+kind+' mismatch')
    for path in sorted((home/'ledger/dispatch').glob('*.json')):
        require(read(local/'dispatch'/path.name)==read(path),'attempt identity '+path.stem)
    for path in sorted((home/'ledger/rejections').glob('*.json')):
        base='dispatch/'+path.stem
        require(read(path)['raw']==[index[base+x][0] for x in ('.json','.error','.log')],'dispatch rejection')
    for path in sorted((home/'ledger').glob('deploy_*.json')):
        base=local/('src_'+path.stem[7:])
        d=read(base/'DEPLOYED.json')
        require(read(path)==d and d['files']==sha256(base/'SOURCES') and d['package']==sha256(base/'source.tar.gz'),
                'source archive '+base.name)
    for k in index:
        if k.startswith('history/') and not k.endswith('/train.json'):
            require(sha256(home/k)==index[k][0],'history mismatch')


def collect():
    from .authority import authority
    study=CompletedStudy()
    home=private()
    job=study.receipts['formal_SP_142_200']['id']
    args=read(home/'ledger/dispatch'/(job+'.json'))
    origin=read(home/'ledger'/('gate_'+args['gate']+'.json'))['host']
    header=f'cpu={cpu_count()!r}\norigin={origin!r}\n'
    def capture():
        return json.loads(remote(env(root_for(args['commit']))+f'{PY} -B -',(header+SNAP).encode(),timeout=300))
    data=retry(capture)
    index=data['index']
    for key in index:
        clean_name(key)
    require(data['targets']=={k:v['id'] for k,v in study.receipts.items()} and
            data['source']['commit']==args['commit'] and data['authority']==authority(),'server identity')
    unblind=read(home/'ledger/UNBLIND.json')
    require(data['physical']==unblind['physical'] and data['seconds']+unblind['probe']['seconds']==
            unblind['telemetry']['gpu_seconds'],'account totals')
    dst=home/'server_evidence'
    packed=dst/'restored'
    windows_space(home,sum(r[1] for k,r in index.items() if not (packed/k).exists())+2**21)
    receive(ROOT,packed,index)
    content=read_index(packed,index)
    reconcile(home,packed,index)
    require(data==retry(capture),'server inventory changed during transmission')
    meta=seal(dst/'INDEX.json',data)
    proof=seal(dst/'VERIFIED.json',dict(content=content,index=meta,unblind=study.pin))
    return seal(OUT/'engineering/FINAL_SERVER_ARCHIVE.json',dict(protocol=PIN,unblind=study.pin,source=args['commit'],
               entries=len(index),bytes=sum(r[1] for r in index.values()),index=meta,content=content,verification=proof,
               dispatch=len(list((home/'ledger/dispatch').glob('*.json'))),accepted=len(study.receipts),
               physical=data['physical'],telemetry=unblind['telemetry'],status='SERVER_ARCHIVE_MATCH'))


if __name__=='__main__':
    print(collect())
