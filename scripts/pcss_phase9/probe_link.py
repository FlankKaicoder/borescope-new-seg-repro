"""Durable engineering probes, kept separate from QUEUE_V3 and its effective counts."""
import argparse
import collections
import json
import time
from .authority import authority
from .coordinator import (private,local_policy,OPS_PIN,env,root_for,remote,seal,read,sha256,safe_id,require,readback)
from .link import upload
from .archive import restore_package,read_index,clean_name
from .policy import ROOT,OUT,PLAN,PY,PIN,GIB,digest
from .resources import admit,bind,snapshot,windows_space
from .operations import local_root,server_dispatch

HERE=ROOT/'diagnostics'
CASES={'P0_U1':('P0',1),'A0_U1':('A0',1),'SP_U1':('SP',1),'S0_U106':('S0',106),
       'S0_U1':('S0',1),'S1_U1':('S1',1)}


def collect_case(name,offload):
    arm,u=CASES[name]
    home=private()
    src='smoke_'+arm+'_142'
    held=home/'ledger/holds'/(src+'.json')
    state=read(held if held.exists() else home/'accepted'/held.name)['id']
    raw=state if u==106 or arm in ('P0','A0','SP') else read(home/'ledger/holds/smoke_SP_142.json')['id']
    folder=home/'fault_inputs'/raw
    inv=read(folder/'INDEX.json')
    proof=read(folder/'VERIFIED.json')
    require(proof['u']==u and proof['content']==read_index(folder/'restored',inv['index'])
            and proof['index']==sha256(folder/'INDEX.json'),'isolated inputs')
    base=home/'segments'/state
    ck='run/checkpoints/E%03d.json'%((u-1)//21)
    require(sha256(base/'restored'/ck)==read(base/'MANIFEST.json')[ck][0],'state manifest')
    return dict(label=name,u=u,arm=arm,state=state,state_close=sha256(base/'CLOSE.json'),side=sha256(base/'restored'/ck),
                offload=offload,source=dict(id=raw,role='c0' if u==106 else 'c2',directory=inv['directory'],
                 packet=inv['index'][inv['directory']+'/batch_000.packet'][0],close=sha256(home/'segments'/raw/'CLOSE.json')))


def request(key,commit,names,offload=False):
    key=safe_id(key)
    local=private()/'diagnostics'/key
    require(key.startswith('probe_') and not local.exists() and names and set(names)<=CASES.keys()
            and len(set(names))==len(names),'unowned diagnostic')
    code=root_for(commit)
    inputs=[collect_case(n,offload) for n in names]
    prev=read(private()/'ledger/gate_e4e136d01d65_1.json')
    require(prev['pass_cpu'] and prev['operations']==OPS_PIN,'parent gate')
    args=dict(id=key,commit=commit,cases=inputs,protocol=PIN,operations=OPS_PIN,start=local_policy(),
              engineering=authority(),permit=sha256(local_root()/'GOAL_RESUMED.json'),
              parent=sha256(private()/'ledger/gate_e4e136d01d65_1.json'),weights=read(OUT/'engineering/G5_DECISION.json')['weights'])
    seal(local/'REQUEST.json',args)
    dst=HERE/key
    remote(f'test ! -e {dst} && mkdir -p {HERE} && mkdir {dst}')
    upload(dst/'REQUEST.json',(local/'REQUEST.json').read_bytes())
    seal(local/'INTENT.json',dict(request=sha256(local/'REQUEST.json'),when=time.time()))
    pid=remote(env(code)+f'''set -o noclobber
nohup setsid {PY} -B -u -m scripts.pcss_phase9.probe_link supervise {key} </dev/null >{dst}/launch.log 2>&1 &
printf '%s' "$!"''').decode().strip()
    require(pid.isdigit(),'unconfirmed remote launch')
    seal(local/'PID.json',dict(pid=pid))
    return key,pid


def supervise(key):
    import fcntl
    from .supervise import execute,validate_sources,account,tree,accepted
    from .recovery import math_id
    gate=(ROOT/'GPU.lock').open('a')
    fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    job=HERE/safe_id(key)
    x=read(job/'REQUEST.json')
    server_dispatch(x)
    require(job.resolve(strict=True)==job and x['id']==key and x['protocol']==PIN and
            x['engineering']==authority(server=True) and validate_sources()['commit']==x['commit'],'probe authority')
    g=ROOT/'admission/e4e136d01d65_1/PASS.json'
    require(sha256(g)==x['parent'] and read(g)['pass_cpu'],'prior gate')
    parent=ROOT/'jobs'/accepted('calibrate')/'run/LAMBDA.json'
    require(sha256(parent)==sha256(ROOT/'LAMBDA.json')==read(ROOT/'accepted/calibrate.json')['decision']
            and read(parent)['weights']==x['weights'] and read(parent)['math']==math_id(),'calibration')
    require(all(CASES[v['label']]==(v['arm'],v['u']) for v in x['cases']),'case identity')
    require(all((i/'CLOSE.json').is_file() for i in (ROOT/'jobs').iterdir()),'open study job')
    live=snapshot()
    bind(live,read(g)['host'])
    admit(live,dict(root=GIB//2,data=0,shm=0))
    start=time.time()
    c=dict(**x,seed=142,begin=start,deadline=start+2400,resources=live,telemetry=dict(gpu_seconds=0))
    seal(job/'CLAIM.json',c)
    ok,elapsed,reason=execute(job,c,gate,'numerical_probe')
    events=job/'run/events.jsonl'
    counts=collections.Counter(json.loads(t)['kind'] for t in events.read_bytes().splitlines()) if events.exists() else {}
    if ok:
        done=read(job/'run/DONE.json')
        require(done['claim']==sha256(job/'CLAIM.json') and done['events']==sha256(events)
                and done['adamw']==done['val']==0,'probe close')
    files=tree(job)
    index=seal(job/'MANIFEST.json',files)
    seal(job/'CLOSE.json',dict(id=key,claim=sha256(job/'CLAIM.json'),ok=ok,manifest=index,seconds=elapsed,
         reason=reason,events=counts,adamw=0,val=0,when=time.time()))


def fetch(key):
    job=HERE/safe_id(key)
    local=private()/'diagnostics'/key
    close=readback(job/'CLOSE.json')
    idx=readback(job/'MANIFEST.json')
    require(seal(local/'MANIFEST.json',idx)==close['manifest'] and close['id']==key,'probe inventory')
    size=sum(x[1] for x in idx.values())
    require(size<GIB,'archive size')
    for n in idx:
        clean_name(n)
    windows_space(private(),size)
    stage=local/'restored'
    if not (local/'VERIFIED.json').exists():
        blob=remote(f'cd {job}; tar -cf - --no-recursion --null -T -',
                   b''.join(k.encode()+b'\0' for k in sorted(idx)),timeout=900)
        restore_package(blob,stage,idx)
        del blob
    val=read_index(stage,idx)
    require(read(local/'REQUEST.json')==read(stage/'REQUEST.json') and close==readback(job/'CLOSE.json')
            and close['claim']==sha256(stage/'CLAIM.json'),'probe identity')
    seal(local/'CLOSE.json',close)
    return seal(local/'VERIFIED.json',dict(closed=sha256(local/'CLOSE.json'),content=val,members=len(idx),bytes=size))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('supervise','launch','fetch'))
    p.add_argument('key')
    p.add_argument('--commit')
    p.add_argument('--cases',nargs='+',choices=CASES)
    p.add_argument('--offload',action='store_true')
    opt=p.parse_args()
    if opt.action=='supervise':
        supervise(opt.key)
    elif opt.action=='fetch':
        print(fetch(opt.key))
    else:
        print(request(opt.key,opt.commit,opt.cases or list(CASES),opt.offload))
