"""One isolated GPU job per durable claim. Linux supervisor stays alive without SSH."""
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from tools.exp18.common import sha256,require,digest
from .policy import ARMS,seed_for,ROOT,SOURCE,GIB,PIN,check,quota,arm_id,capacity,resources,forecast

JOBS=ROOT/'jobs'


def read(path):
    return json.loads(path.read_bytes())


def publish(path,value,replace=False):
    body=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    with tmp.open('xb') as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    if replace:
        os.replace(tmp,path)
    else:
        os.link(tmp,path)
        tmp.unlink()
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def event(out,name,**data):
    with (out/'events.jsonl').open('a',encoding='utf8') as f:
        print(json.dumps(dict(at=time.time(),event=name,**data),sort_keys=True),file=f)
        f.flush()
        os.fsync(f.fileno())


def ledger():
    used=[]
    for d in sorted(JOBS.iterdir()):
        require(d.is_dir() and not d.is_symlink(),'claim directory')
        claim=read(d/'CLAIM.json')
        require(claim['plan']==PIN and d.name==claim['id'],'claim integrity')
        # Never free a reservation on PID disappearance. A closed receipt is necessary.
        close=d/'CLOSE.json'
        require(close.exists(),'unreconciled claim '+d.name)
        record=read(close)
        require(record['claim']==sha256(d/'CLAIM.json'),'unbound close')
        actual=record['charge']
        require(set(actual)==set(claim['reserve']) and all(actual[k]<=v for k,v in claim['reserve'].items()),
                'budget inconsistency')
        used.append(actual)
    return used


def require_pass(task,stage):
    matches=[]
    candidates=list(JOBS.glob(task+'_'+stage+'_*'))
    if stage=='formal':
        candidates.extend(JOBS.glob(task+'_resume_*'))
    for d in sorted(candidates):
        if (d/'CLOSE.json').exists() and read(d/'CLOSE.json')['status']=='PASS':
            require(sha256(d/'RESULT.json')==read(d/'CLOSE.json')['receipt'],'receipt edited')
            matches.append(d)
    require(len(matches)==1,'expected one PASS '+task+' '+stage)
    return matches[0]


def gates(task,stage,*,resume_source=None):
    if stage=='resume':
        from .resume import inspect
        proof=inspect(task)
        return dict(**gates(task,'formal',resume_source=proof['policy_source']),resume=proof)
    if task in ('A03','A04') and stage=='fcheck':
        from .fcheck import audit
        policy,start,parent,rows=audit(task)
        return dict(policy=digest(policy),e000=digest(start),parent=parent['sha256'],steps=digest(rows))
    if (task,stage)==('HISTORY','readout'):
        from .readout import inventory
        return inventory()
    if (task,stage)==('HISTORY','probe'):
        from .probe import inventory
        return dict(roster=inventory())
    if stage=='calibrate':
        require(task=='A01','joint calibration identity')
        evidence=dict(decision=sha256(ROOT/'INITIALIZATION_DECISION.json'))
        for arm in ('A01','A02'):
            seed=ARMS[arm]['seed']
            proof=ROOT/'admission'/f'seed{seed}.json'
            require(read(proof)['calibration_eligible'] and
                    read(proof)['receipt']==gates(arm,'pair')['cpu'],'frozen choices')
            evidence[arm]=sha256(proof)
            for path in ('late','off','zero'):
                job=require_pass(arm,path)
                require(read(job/'CLAIM.json')['dependencies']['decision']==evidence['decision'],
                        'J0 binding')
                evidence[arm+'_'+path]=sha256(job/'RESULT.json')
        return evidence
    # Only stages implemented by this release may reserve GPU time.
    fine=task in ('A03','A04')
    aux=task in ('B01','C01','B02','C02')
    require((task in ('A01','A02') and stage in ('pair','early','late','off','zero','l1','smoke','formal'))
            or ((fine or aux) and stage in ('l1','smoke','formal')),'unsupported worker')
    seed=ARMS[task]['seed']
    replay=ROOT/('replay42_02' if seed==42 else 'replay142_01')
    g=read(replay/'DONE.json')
    require(g['status']=='PASS_G2' and g['seed']==seed and g['batches']==4200
            and g['ledger']==sha256(replay/'BATCHES.jsonl'),'G2')
    evidence=dict(cpu=sha256(replay/'DONE.json'))
    if stage in ('late','off','zero'):
        decision=ROOT/'INITIALIZATION_DECISION.json'
        require(read(decision)['selected'] in ('COCO','DINO'),'J0 unresolved')
        evidence['decision']=sha256(decision)
        for a in ('A01','A02'):
            for gate in ('pair','early','formal'):
                evidence[a+'_'+gate]=sha256(require_pass(a,gate)/'RESULT.json')
        if stage!='late':
            evidence['late']=sha256(require_pass(task,'late')/'RESULT.json')
        return evidence
    if aux:
        proof=require_pass('A01','calibrate')
        code=read(proof/'RESULT.json')['summary']
        require(code['status']=='PASS_G3_C' and code==read(proof/'LAMBDA.json')
                and code['inputs']==gates('A01','calibrate'),'calibration evidence')
        evidence['lambda']=sha256(proof/'LAMBDA.json')
        evidence['decision']=code['inputs']['decision']
        order=('B01','C01','B02','C02')
        prior=order[:order.index(task)]
        for p in prior:
            evidence[p]=sha256(require_pass(p,'formal')/'RESULT.json')
    elif fine:
        decision=ROOT/'INITIALIZATION_DECISION.json'
        require(read(decision)['selected'] in ('COCO','DINO'),'initialization not decided')
        evidence['decision']=sha256(decision)
        evidence['fcheck']=sha256(require_pass(task,'fcheck')/'RESULT.json')
        for parent in ('A01','A02'):
            evidence[parent]=sha256(require_pass(parent,'formal')/'RESULT.json')
        if task=='A04':
            evidence['A03']=sha256(require_pass('A03','formal')/'RESULT.json')
    else:
        if stage!='pair':
            evidence['pair']=sha256(require_pass(task,'pair')/'RESULT.json')
        if stage in ('l1','smoke','formal'):
            evidence['early']=sha256(require_pass(task,'early')/'RESULT.json')
    if stage in ('smoke','formal'):
        l1=require_pass(task,'l1')
        evidence['l1']=sha256(l1/'RESULT.json')
        require(read(l1/'RESULT.json')['summary']['margin']>=GIB,'L1 device pressure')
    if stage=='formal':
        trial=require_pass(task,'smoke')
        smoke=read(trial/'RESULT.json')['summary']
        require(read(trial/'CLAIM.json')['source']==(resume_source or sha256(SOURCE/'SOURCE.SHA256'))
                and smoke['steps']==105 and smoke['eval']==4 and smoke['margin']>=GIB
                and smoke['done']==sha256(trial/arm_id(task)/'DONE.json'),'Smoke state or release')
        evidence['smoke']=sha256(trial/'RESULT.json')
        if task=='A02':
            evidence['A01']=sha256(require_pass('A01','formal')/'RESULT.json')
    return evidence


def process_info(pid):
    return dict(pid=pid,start=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])


def monitor(out,claim):
    start=time.monotonic()
    budget=claim['reserve']['gpu_seconds']
    proc=None
    failure=None
    status='FAILED'
    with (out/'stdout').open('xb') as stdout,(out/'stderr').open('xb') as stderr:
        try:
            env=dict(os.environ,PYTHONHASHSEED=str(claim['seed']),CUDA_VISIBLE_DEVICES='0',
                     P8_JOB=out.name,P8_CLAIM=sha256(out/'CLAIM.json'))
            proc=subprocess.Popen([sys.executable,'-B','-u','-m','scripts.pcss_phase8.worker'],
                    stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,env=env,start_new_session=True)
            pid=process_info(proc.pid)
            event(out,'STARTED',**pid)
            next_poll=0
            while proc.poll() is None:
                t=time.monotonic()-start
                require(t<budget-15,'supervision timeout')
                if t>=next_poll:
                    x=resources(True)
                    pulse=dict(elapsed=t,wall=time.time(),usage=x,**pid)
                    event(out,'HEARTBEAT',**pulse)
                    publish(out/'HEARTBEAT.json',pulse,True)
                    capacity(x)
                    require(x['oom']==claim['entry']['oom'],'cgroup OOM')
                    progress=max((f.stat().st_mtime for f in [out/'stdout',out/'progress.json'] if f.exists()))
                    require(time.time()-progress<900,'15min without progress')
                    next_poll=t+45
                time.sleep(1)
            require(proc.returncode==0 and read(out/'RESULT.json')['status']=='PASS','worker exit or receipt')
            status='PASS'
        except BaseException:
            failure=traceback.format_exc()[-1800:]
        finally:
            if proc and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
    charge=dict(claim['reserve'])
    charge['gpu_seconds']=max(1,math.ceil(time.monotonic()-start))
    if 'virtual_steps' in charge:
        # Atomic markers precede each measured graph and virtual optimizer call.
        # A pre-measurement engineering failure cannot consume the whole roster.
        entered=len(list(out.glob('seed*/ENTER_*.json')))
        virtual=len(list(out.glob('ADAMW_*.json')))
        if status=='PASS' and (entered!=112 or virtual!=read(out/'RESULT.json')['summary']['virtual_steps']):
            status,failure='FAILED','inconsistent calibration telemetry'
        charge.update(calibration=entered,virtual_steps=virtual)
    if 'probe_seconds' in charge:
        charge['probe_seconds']=charge['gpu_seconds']
        if status!='PASS':
            # Count every state whose readout may have started, including the last failed state.
            charge['probe_states']=len(list(out.glob('ENTER_*.json')))
    final=dict(status=status,claim=sha256(out/'CLAIM.json'),charge=charge,finished=time.time(),
               receipt=sha256(out/'RESULT.json') if status=='PASS' else None,error=failure)
    event(out,status,**final)
    publish(out/'CLOSE.json',final)
    print(json.dumps(final),flush=True)
    return status=='PASS'


def run(task,stage):
    os.umask(0o077)
    require(ROOT.resolve(strict=True)==ROOT and SOURCE.parent==ROOT and SOURCE.resolve()==SOURCE
            and (ROOT/'PROTOCOL').read_text().strip()=='02b380e06ba318aec60da8380ac63b55658519ac','workspace')
    with (ROOT/'GPU.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        JOBS.mkdir(exist_ok=True)
        require(JOBS.resolve()==JOBS,'jobs root')
        old=ledger()
        deps=gates(task,stage)
        reserve=quota(task,stage)
        remaining=check(old,reserve)
        prior=list(JOBS.glob(task+'_'+stage+'_*'))
        require(len(prior)<(1 if stage=='formal' else 2 if stage=='resume' else 3) and
                not any(read(d/'CLOSE.json')['status']=='PASS' for d in prior),'attempt policy')
        x=resources(True)
        if stage=='calibrate':
            require(not any(list(d.glob('seed*/ENTER_*.json')) for d in prior),'partial calibration hold')
        if stage=='fcheck':
            capacity(x,parallel=True)
        if stage in ('probe','readout'):
            require(not any(list(d.glob('ENTER_*.json')) for d in prior),'partial probe needs reconciliation')
            capacity(x,parallel=True)
        estimated=int(.8*GIB)
        if stage=='smoke':
            estimated=forecast(task,2,1)
        if stage in ('formal','resume'):
            smoke=read(require_pass(task,'smoke')/'RESULT.json')['summary']
            pairs=(ARMS[task]['epochs']-deps.get('resume',{}).get('closed',0))//5
            estimated=forecast(task,pairs+1,pairs,smoke['max_pt'],smoke['max_npz'],extra=128*2**20)
            require(remaining['gpu_seconds']>=600,'reserve for closure')
        capacity(x,root=estimated,admit=True)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                       text=True,timeout=10)
        require(not active.strip(),'other GPU jobs')
        out=JOBS/f'{task}_{stage}_{len(prior)+1:02}'
        claim=dict(plan=PIN,id=out.name,task=task,stage=stage,seed=seed_for(task),
                   code=(SOURCE/'COMMIT').read_text().strip(),source=sha256(SOURCE/'SOURCE.SHA256'),
                   dependencies=deps,entry=x,supervisor=process_info(os.getpid()),started=time.time(),
                   reserve=reserve,remaining=remaining,previous=digest(old),storage_projection=estimated)
        out.mkdir()
        publish(out/'CLAIM.json',claim)
        return monitor(out,claim)


if __name__=='__main__':
    sys.exit(0 if run(*sys.argv[1:]) else 1)
