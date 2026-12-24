"""Single-GPU supervisor. Survives SSH termination. A process never appends to a previous claim."""
from pathlib import Path
import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import time
import traceback
from .policy import ROOT,SOURCE,PLAN,OUT,PY,TMP,PIN,STO,LIMITS,CAL,GIB,require,read,seal,latest,digest,sha256,safe_id,sync
from .queue import graph,physical_counts
from .operations import OPS_PIN,server_policy,server_dispatch,telemetry
from .resources import snapshot,bind,forecast,admit


def validate_sources():
    d=read(SOURCE.parent/'DEPLOYED.json')
    listing=SOURCE.parent/'SOURCES'
    require(d['protocol']==PIN and d.get('operations')==OPS_PIN and d.get('start')==server_policy()
            and d['files']==sha256(listing) and
            d['package']==sha256(SOURCE.parent/'source.tar.gz'),'source receipt')
    subprocess.run(['sha256sum','--check','--strict','--quiet',str(listing)],cwd=SOURCE,check=True)
    return d


def environment(out,seed,gpu):
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONOPTIMIZE','TORCH_CUSTOM_PYTHONPATH')}
    tmp=out/'init'
    tmp.mkdir()
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED=str(seed),YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',
               CUDA_VISIBLE_DEVICES='0' if gpu else '',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
               XDG_CACHE_HOME=str(tmp),YOLO_CONFIG_DIR=str(tmp/'yolo'),PYTHONPATH=str(SOURCE),
               MPLCONFIGDIR=str(tmp/'mpl'),TORCH_HOME=str(tmp/'torch'),TMPDIR=str(tmp),CUDA_CACHE_PATH=str(tmp/'cuda'))
    return env


def atomic_input(path):
    x=read(path)
    require(path.resolve(strict=True)==path and path.stat().st_nlink==1,'unsafe input')
    return x


def accepted(key):
    item=atomic_input(ROOT/'accepted'/f'{safe_id(key)}.json')
    where=ROOT/'jobs'/safe_id(item['id'])
    close=atomic_input(where/'CLOSE.json')
    require(item['protocol']==PIN and item['close']==sha256(where/'CLOSE.json') and close['ok']
            and item['node']==key==read(where/'CLAIM.json')['node'] and
            item['manifest']==close['manifest'] and len(item['windows_index'])==64,'unverified dependency')
    return item['id']


def account(cpu):
    charged={'engineering':cpu}
    seconds=0
    require(type(cpu) is int and cpu>=6,'signed CPU steps')
    latest_cpu=0
    for p in sorted((ROOT/'jobs').iterdir()):
        if not (p/'CLAIM.json').exists():
            require(not (p/'run').exists(),'unknown unclaimed job')
            continue
        c=read(p/'CLAIM.json')
        latest_cpu=max(latest_cpu,c['cpu'])
        require((p/'CLOSE.json').exists(),'reconcile previous supervisor first')
        r=read(p/'CLOSE.json')
        require(r['claim']==sha256(p/'CLAIM.json'),'prior claim drift')
        if r['ok']:
            require(c['protocol']==PIN,'prior protocol drift')
        for key,v in r['charges'].items():
            require(key in LIMITS and key not in ('physical','all_val') and type(v) is int and v>=0,'invalid prior counter')
            charged[key]=charged.get(key,0)+v
        require(type(r['seconds']) is int and r['seconds']>=0,'invalid job duration')
        seconds+=r['seconds']
    require(cpu>=latest_cpu,'local ledger regressed')
    return physical_counts(charged,{}),telemetry(seconds)


def limits(node):
    # Wall limits include packet preparation, all four VAL passes and cold setup.
    s=node['stage']
    return {'legacy':1200,'disabled':1500,'smoke':1500,'cold':450,'history':480,
            'formal':3600 if node['arm'] in ('J0','S0','S1') else 4500,'calibrate':9600}[s]


def request(args):
    require(args['protocol']==PIN and args['graph']==digest(graph()),'queue drift')
    node=args['node']
    task=graph()['nodes'][node].copy()
    key=safe_id(args['id'])
    require(key.startswith(node+'_') and not (ROOT/'accepted'/f'{node}.json').exists(),'duplicate node')
    for deps in task['deps']:
        accepted(deps)
    for kind in ('compare','previous'):
        task[kind]=accepted(task[kind+'_key']) if task[kind+'_key'] else None
    from .recovery import inspect,math_id
    from .qualification import compatible,qualified,N2
    task['observer']=qualified()
    require(args['observer']==task['observer'],'observer revision')
    task['math']=math_id()
    repeats=[]
    for past in (ROOT/'jobs').glob('*/CLAIM.json'):
        prior=read(past)
        if prior['node']==node:
            close=read(past.parent/'CLOSE.json')
            require(not close['ok'] and not (past.parent/'run/DONE.json').exists()
                    and (ROOT/'repairs'/f"{prior['id']}.json").exists(),'prior launch requires reconciliation')
            record=atomic_input(ROOT/'repairs'/f"{prior['id']}.json")
            require(record['close']==sha256(past.parent/'CLOSE.json') and record['manifest']==close['manifest'] and
                    record['protocol']==PIN and record['id']==prior['id'] and len(record['failure'])==64
                    and all(record[n] for n in ('cause','repair','regression')),'fault or regression evidence')
            require(compatible(prior['math'],task['math']) and record.get('observer',task['observer'])==task['observer'],
                    'unqualified recovery')
            repeats.append((prior['begin'],past.parent,record))
    if repeats:
        _,owner,fix=max(repeats)
        require(fix['commit']==args['commit'] or fix.get('observer')==task['observer'],'unverified repair')
        task.update(inspect(owner))
        task['remediation']=sha256(ROOT/'repairs'/f'{owner.name}.json')
    server_dispatch(args)
    from .authority import authority
    require(args.get('engineering')==authority(server=True),'authorization revision')
    d=validate_sources()
    require(d['commit']==args['commit'],'worker version')
    path=ROOT/'admission'/safe_id(args['gate'])/'PASS.json'
    g=read(path)
    require(g['pass_cpu'] and g['protocol']==PIN and g.get('operations')==OPS_PIN and g.get('start')==d['start']
            and g['source']==d['commit'] and sha256(path)==args['gate_sha'],'G1')
    s=snapshot()
    bind(s,g['host'])
    stage=task['stage']
    if stage=='calibrate':
        need=forecast(0,0)
        need['shm']+=STO['server_cache_gib']*GIB
    elif stage=='formal':
        count=5+int(task['start']==0)
        need=forecast(count,10,pt=args['max_pt'],standard=args['max_standard'],fixed=args['max_fixed'])
    else:
        need=forecast(2 if stage in ('smoke','legacy','disabled') else 0,int(stage=='history'),packets=stage!='history')
    admit(s,need)
    start=time.time()
    used,runtime=account(args['cpu'])
    allotted=limits(task)
    physical_counts(used,task['reserve'])
    task['weights']=[]
    if task['arm']!='J0' and stage not in ('disabled','calibrate'):
        src=ROOT/'jobs'/accepted('calibrate')/'run'
        cal=read(ROOT/'LAMBDA.json')
        require(sha256(ROOT/'LAMBDA.json')==read(ROOT/'accepted/calibrate.json')['decision']
                ==sha256(src/'LAMBDA.json')==read(src/'DONE.json')['decision'],'decision receipt')
        require(cal['status']=='PASS' and cal['protocol']==PIN and compatible(cal['math'],task['math']) and sha256(src/'LAMBDA.json')==N2['decision'] and cal['weights']==N2['lambda'] and not (ROOT/'INVALID.json').exists(),'invalid weights')
        task.update(weights=cal['weights'],decision=digest(cal))
    return dict(**task,id=key,node=node,protocol=PIN,commit=d['commit'],cpu=args['cpu'],used=used,resources=s,need=need,
                operations=OPS_PIN,engineering=args['engineering'],policy_start=d['start'],permit=args['permit'],telemetry=runtime,
                gate=args['gate_sha'],init=g['identities'][task['task']],begin=start,deadline=start+allotted)


def tree(path):
    rows={}
    for p in sorted(path.rglob('*')):
        st=p.lstat()
        require(p.resolve(strict=True)==p and st.st_dev==path.stat().st_dev,'mount or path')
        if stat.S_ISDIR(st.st_mode):
            continue
        require(stat.S_ISREG(st.st_mode) and st.st_nlink==1,'other type '+str(p))
        rows[p.relative_to(path).as_posix()]=[sha256(p),st.st_size,st.st_dev,st.st_ino,st.st_mtime_ns,st.st_ctime_ns,st.st_mode]
    return rows


def close(job,c,ok,seconds,reason):
    r=job/'run'
    charges={}
    if (r/'charges.jsonl').exists():
        for line in (r/'charges.jsonl').read_bytes().splitlines():
            k=json.loads(line)['kind']
            charges[k]=charges.get(k,0)+1
    if ok:
        rec=read(r/'DONE.json')
        require(rec['claim']==sha256(job/'CLAIM.json') and rec['charges']==sha256(r/'charges.jsonl')
                and charges==rec['counts'],'incomplete claim')
        if c['stage']=='calibrate':
            require(0<charges['combinations']<=140 and charges['virtual']<=1540
                    and rec['decision']==sha256(r/'LAMBDA.json'),'incomplete calibrator')
        else:
            require(charges==c['reserve'],'incomplete claim')
    table=tree(job)
    sig=seal(job/'MANIFEST.json',table)
    seal(job/'CLOSE.json',dict(id=c['id'],ok=ok,claim=sha256(job/'CLAIM.json'),end=time.time(),reason=reason,
                              manifest=sig,charges=charges,seconds=seconds))


def supervise(args):
    import fcntl
    jobs=ROOT/'jobs'
    jobs.mkdir(exist_ok=True)
    TMP.mkdir(mode=0o700,exist_ok=True)
    lock=(ROOT/'GPU.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=request(args)
    job=jobs/c['id']
    job.mkdir()
    seal(job/'CLAIM.json',c)
    ok,seconds,reason=execute(job,c,lock,'calibrate_run' if c['stage']=='calibrate' else 'worker_entry')
    if c.get('repair') and (ok or (job/'run/charges.jsonl').exists() and (job/'run/charges.jsonl').stat().st_size):
        try:
            from .recovery import publish_prefix
            publish_prefix(c,job/'run')
        except Exception:
            ok=False
            reason='archive prefix error'
            seal(job/'PREFIX_ERROR.json',dict(trace=traceback.format_exc()))
    close(job,c,ok,seconds,reason)


def execute(job,c,lock,entry):
    require(entry in ('calibrate_run','worker_entry','numerical_probe'),'worker type')
    start=time.monotonic()
    env=environment(job,c['seed'],True)
    ok=False
    reason=''
    with (job/'worker.log').open('xb') as log, (job/'health.jsonl').open('x') as health:
        child=subprocess.Popen([str(PY),'-B','-u','-m','scripts.pcss_phase9.'+entry,str(job)],cwd=SOURCE,
                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                pass_fds=(lock.fileno(),))
        birth=Path(f'/proc/{child.pid}/stat').read_text().split()[21]
        seal(job/'BEGIN.json',dict(pid=child.pid,birth=birth,supervisor=os.getpid(),begin=time.time()))
        while child.poll() is None:
            try:
                s=snapshot()
                bind(s,c['resources'])
                s.update(pid=child.pid,birth=birth,
                         telemetry=telemetry(c['telemetry']['gpu_seconds']+math.ceil(time.monotonic()-start)))
                health.write(json.dumps(s)+'\n')
                health.flush()
                os.fsync(health.fileno())
                latest(job/'HEARTBEAT.json',s)
                admit(s,dict(root=0,data=0,shm=0),gpu=False,mem=0)
            except Exception as err:
                reason=str(err)
                if not (job/'STOP.json').exists():
                    seal(job/'STOP.json',dict(error=reason))
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                if time.time()>=c['deadline'] and child.poll() is None:
                    import signal
                    require(Path(f'/proc/{child.pid}/stat').read_text().split()[21]==birth,'pid reused')
                    os.killpg(child.pid,signal.SIGTERM)
                    reason='hard deadline'
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
        ok=child.returncode==0 and not reason
        if not ok and not reason:
            reason='worker exit '+str(child.returncode)
    return ok,math.ceil(time.monotonic()-start),reason


if __name__=='__main__':
    name=safe_id(sys.argv[1])
    args=atomic_input(ROOT/'dispatch'/(name+'.json'))
    require(args['id']==name,'dispatch name')
    try:
        supervise(args)
    except Exception:
        seal(ROOT/'dispatch'/(name+'.error'),dict(time=time.time(),trace=traceback.format_exc()))
        raise
