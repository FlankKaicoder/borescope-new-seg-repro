"""Strict recovery of an interrupted P8 arm. No second formal slot or new selection."""
from pathlib import Path
import json
import os
import re

from tools.exp18.common import require,sha256,digest
from .policy import ARMS,ROOT,SOURCE,arm_id
from .supervise import JOBS,read,publish,process_info


def owner(task):
    d=JOBS/(task+'_formal_01')
    require(task in ARMS and d.resolve(strict=True)==d and d.parent==JOBS,'owner')
    return d


def inspect(task):
    d=owner(task)
    claim=read(d/'CLAIM.json')
    release=sha256(SOURCE/'SOURCE.SHA256')
    if claim['source']!=release:
        from .diagnostic_repair import verify
        verify(task,d,claim)
    require(claim['task']==task and claim['stage']=='formal' and
            read(d/'CLOSE.json')['status']=='FAILED','immutable release and interrupted formal')
    for attempt in [d,*sorted(JOBS.glob(task+'_resume_*'))]:
        if not (attempt/'CLOSE.json').exists():
            require(os.environ.get('P8_JOB')==attempt.name,'other active resume')
            continue
        for info in [read(attempt/'CLAIM.json')['supervisor'],read(attempt/'HEARTBEAT.json')]:
            pid=info['pid']
            require(not Path(f'/proc/{pid}').exists() or process_info(pid)['start']!=info['start'],'still running')
    home=d/arm_id(task)
    require(home.resolve(strict=True)==home and not (home/'DONE.json').exists(),'closed or ambiguous owner')
    policy=read(home/'POLICY.json')
    start=read(home/'START.json')
    require(start['bindings']['approval_sha256']==digest(policy) and start['p8_task']==task,'owner bindings')
    def lines(name):
        raw=(home/name).read_bytes()
        require(not raw or raw.endswith(b'\n'),'incomplete journal record')
        return [json.loads(x) for x in raw.splitlines()]
    steps,epochs=lines('steps.jsonl'),lines('epochs.jsonl')
    closed=len(epochs)//5*5
    require([r['step'] for r in steps]==list(range(1,len(steps)+1)) and
            [r['epoch'] for r in epochs]==list(range(1,len(epochs)+1)) and
            closed<ARMS[task]['epochs'] and len(epochs)*21<=len(steps)<=(len(epochs)+1)*21 and
            len(steps)-closed*21<=105,'uncommitted step count')
    check=epochs[closed-1]['checkpoint'] if closed else start['e0_checkpoint']
    p=home/'checkpoints'/f'E{closed:03}.pt'
    require(read(p.with_suffix('.receipt.json'))==check and sha256(p)==check['sha256'],'last committed PT')
    pending=[]
    for begin in (home/'val').glob('begin_*.json'):
        name=begin.name
        require(re.fullmatch(r'begin_[0-9]{3}_(MASTER|EMA)_(STANDARD|FIXED)\.json',name),'evaluation name')
        if (begin.parent/name.replace('begin_','validation_')).exists():
            continue
        meta=read(begin)
        epoch=closed+5
        target=home/'checkpoints'/f'E{epoch:03}.pt'
        require(meta['epoch']==epoch and meta['stage']=='formal' and meta['execution_id']==task
                and meta['checkpoint_sha256']==sha256(target) and
                read(target.with_suffix('.receipt.json'))['sha256']==meta['checkpoint_sha256']
                and meta['split']=='VAL','orphan identity')
        require(not any((home/'predictions'/f"{epoch:03}_{meta['role']}.{ext}").exists()
                for ext in ('npz','json')) or meta['mode']=='FIXED','existing output')
        pending.append([name,sha256(begin)])
    require(len(pending)<=1,'ambiguous evaluation')
    return dict(original=sha256(d/'CLAIM.json'),policy_source=claim['source'],execution_source=release,
                policy=sha256(home/'POLICY.json'),closed=closed,
                pin=check['sha256'],suffix=len(steps)-21*closed,orphan=pending)


def prepare(out,claim):
    info=claim['dependencies']['resume']
    task=claim['task']
    require(info==inspect(task),'changed recovery inputs')
    home=owner(task)/arm_id(task)
    session=home/'run'/('recovery_'+out.name[-2:])
    session.mkdir()
    for name,pin in info['orphan']:
        src=home/'val'/name
        require(sha256(src)==pin and src.resolve(strict=True)==src,'recheck incomplete evaluation')
        dst=session/name
        require(not dst.exists() and dst.parent.resolve()==session,'exclusive recovery receipt')
        src.rename(dst)
        require(sha256(dst)==pin and not src.exists(),'retain unfinished attempt')
    publish(session/'RECOVERY.json',info)
    return session
