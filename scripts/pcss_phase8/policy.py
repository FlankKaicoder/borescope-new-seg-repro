"""Fail-closed resource and run limits shared by supervisor and worker."""
import json
import math
import os
from pathlib import Path
import subprocess
from collections import Counter
from tools.exp18.common import sha256, require

ROOT=Path('/root/p8_20261218')
DATA=Path('/root/autodl-tmp')
SOURCE=Path(__file__).resolve().parents[2]
POLICY=SOURCE/'configs/pcss_phase8/budget.json'
PIN='d18d4df737dbb4fb4ef001fdd24d0a9952799bb67fc6aaaf30898d30262d0f73'
require(sha256(POLICY)==PIN,'approval identity')
RULES=json.loads(POLICY.read_bytes())
LIMITS=RULES['limits']
ARMS=RULES['arms']
GIB=2**30
MIB=2**20


def free(p):
    fs=os.statvfs(p)
    return fs.f_bavail*fs.f_frsize,fs.f_favail


def resources(gpu=False):
    cg=Path('/sys/fs/cgroup')
    memory=dict(v.split() for v in (cg/'memory.stat').read_text().splitlines())
    anon=int(memory['anon'])
    maximum=int((cg/'memory.max').read_text())
    current=int((cg/'memory.current').read_text())
    x=dict(root=free(ROOT),data=free(DATA),shm=free('/dev/shm'),anon=anon,current=current,
           available=maximum-current+int(memory['inactive_file']),
           oom=int(dict(v.split() for v in (cg/'memory.events').read_text().splitlines())['oom_kill']))
    if gpu:
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.free,utilization.gpu',
                     '--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()
        require(len(lines)==1,'GPU topology')
        name,total,unused,util=lines[0].split(', ')
        require(name=='NVIDIA GeForce RTX 3080 Ti' and int(total)==12288,'target accelerator')
        x.update(gpu_free=int(unused),util=int(util))
    return x


def capacity(x,root=0,data=0,*,admit=False,parallel=False):
    for volume,delta in (('root',root),('data',data),('shm',0)):
        n,i=x[volume]
        require(delta>=0 and n>=GIB*RULES['floors_gib'][volume]+delta and i>=104096,
                volume+' storage or inodes')
    require(x['anon']<(22 if parallel else 25 if admit else 27)*GIB
            and x['available']>=(4 if admit or parallel else 2)*GIB,'RAM')
    if admit:
        require(x['gpu_free']>=11264,'GPU already occupied')


def forecast(task,states,pairs,pt=0,npz=0,extra=0):
    # Archive maxima P7 B02/R01, F01..04, plus observed smoke or formal high watermarks.
    aux=ARMS[task]['aux']!='none'
    short=ARMS[task]['epochs']==50
    p=max(pt,50405306 if aux or short else 50000654)
    z=max(npz,851305 if short else 4808289)
    require(min(states,pairs,extra)>=0,'forecast')
    return math.ceil(states*1.15*p+2*pairs*1.35*z+.8*GIB+extra)


def arm_id(task):
    return 'j0' if ARMS[task]['aux']=='none' else 'j1'


def seed_for(task):
    return 42 if task=='HISTORY' else ARMS[task]['seed']


def quota(task,stage):
    if task=='HISTORY' and stage=='readout':
        n=len(json.loads((ROOT/'READOUT.json').read_bytes())['records'])
        require(0<n<=44,'remaining states')
        return dict(gpu_seconds=900,probe_seconds=900,probe_states=n)
    if task=='HISTORY' and stage=='probe':
        return dict(gpu_seconds=900,probe_seconds=900,probe_states=16)
    arm=ARMS[task]
    epochs=arm['epochs']
    if stage=='calibrate':
        require(task=='A01','single joint calibration')
        return dict(gpu_seconds=1800,calibration=112,virtual_steps=336)
    if stage=='pair':
        require(task in ('A01','A02'),'pair')
        return dict(gpu_seconds=240)
    if stage in ('early','late','off','zero','fcheck'):
        require((task in ('A03','A04'))==(stage=='fcheck') and task.startswith('A'),'native check')
        n=107 if stage in ('early','fcheck') else 106 if stage=='late' else 109
        return dict(gpu_seconds=480,equivalence_steps=n,engineering_steps=n)
    if stage=='l1':
        return dict(gpu_seconds=240,engineering_steps=1)
    if stage=='smoke':
        return dict(gpu_seconds=600,engineering_steps=107,engineering_eval=4)
    if stage=='resume':
        return dict(gpu_seconds=math.ceil(3600*arm['hours'][1])+600,recovery_steps=105,recovery_eval=4)
    if stage=='formal':
        return dict(gpu_seconds=math.ceil(3600*arm['hours'][1])+600,formal=1,
                    formal_updates=21*epochs,formal_eval=epochs//5*4,
                    formal_states=epochs//5+1,formal_predictions=epochs//5*2,
                    **({'diagnostic':len(RULES['observe'])} if arm_id(task)=='j1' else {}))
    raise ValueError('unsupported stage')


def check(charges,reserve):
    total=Counter()
    for items in [*charges,reserve]:
        for k,n in items.items():
            require(k in LIMITS and type(n) is int and n>=0,'unknown or negative amount')
            total[k]+=n
            require(total[k]<=LIMITS[k],k+' exhausted')
    return {k:LIMITS[k]-total[k] for k in LIMITS}
