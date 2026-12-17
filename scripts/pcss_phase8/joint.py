"""One joint, non-search TRAIN calibration. Gradients live only in anonymous shared files."""
from contextlib import ExitStack
from copy import deepcopy
import gc
import os
import subprocess
import sys
import tempfile

from tools.exp18.common import digest,sha256,require,write_json_exclusive
from .policy import ROOT,capacity,resources,GIB
from .supervise import read
from .calibration import SEEDS,DOMAINS,schedule,coefficient,estimate,ramp
from .reference import Reference
from .gradients import virtual
from .u32 import native


def choices():
    return {s:read(ROOT/'admission'/f'seed{s}.json')['choices'] for s in SEEDS}


def inputs(out):
    import torch
    observed={}
    with ExitStack() as stack:
        files={}
        for seed in SEEDS:
            x=resources()
            capacity(x,parallel=True)
            require(x['shm'][0]>5*GIB,'anonymous buffer headroom')
            f=stack.enter_context(tempfile.TemporaryFile(dir='/dev/shm'))
            files[seed]=f
            subprocess.run([sys.executable,'-B','-u','-m','scripts.pcss_phase8.measure',str(seed),
                            str(f.fileno()),str(os.getpid())],pass_fds=(f.fileno(),),check=True,
                           env=dict(os.environ,PYTHONHASHSEED=str(seed)))
            observed[seed]=read(out/f'seed{seed}/OBSERVATIONS.json')
            require(0<f.tell()<2*GIB and observed[seed]['seed']==seed,'gradient cache')
        buffers={}
        for seed,f in files.items():
            capacity(resources(),parallel=True)
            f.seek(0)
            buffers[seed]=torch.load(f,weights_only=True,map_location='cpu')
            require(len(buffers[seed]['vectors'])==56,'gradient count')
        return observed,buffers


def calibrate(out,claim):
    import torch
    guide=choices()
    require(len(schedule(guide))==claim['reserve']['calibration']==112,'registered schedule')
    raw,buffers=inputs(out)
    observed=[v for s in SEEDS for v in raw[s]['rows']]
    initial=coefficient(guide,observed)
    write_json_exclusive(out/'LAMBDA0.json',initial)
    calls=0
    def simulate(payload,head,y,s,value,step):
        nonlocal calls
        require(calls<claim['reserve']['virtual_steps'],'virtual step limit')
        calls+=1
        write_json_exclusive(out/f'ADAMW_{calls:03}.json',dict(step=step,coefficient=value,lr=native.lr(step)))
        return virtual(payload,head,y,s,value,native.lr(step),'cuda:0')
    projections={s:raw[s]['projection'] for s in SEEDS}
    decisions=[]
    for trial in (0,1):
        value=initial['lambda0']/(2**trial)
        for seed in SEEDS:
            ref=Reference(seed)
            head=torch.nn.Sequential(torch.nn.Linear(64,128),torch.nn.ReLU(),torch.nn.Linear(128,128))
            head.load_state_dict(buffers[seed]['projection'],strict=True)
            last=None
            for row,(y,s) in zip(raw[seed]['rows'],buffers[seed]['vectors'],strict=True):
                if row['epoch']!=last:
                    capacity(resources(),parallel=True)
                    last=row['epoch']
                    payload=ref.payload(last)
                step=row['step']
                if trial==0:
                    row['original']=simulate(payload,head,y,s,0.,step)
                    row['joint']=[]
                row['joint'].append(simulate(payload,head,y,s,value*ramp(step),step))
                for name,field in row['domains'].items():
                    field['D0']=row['original']['D'][name]
                    field['D1']=[j['D'][name] for j in row['joint']]
                    field['absolute_loss']=[field['D0']-v for v in field['D1']]
            print('ADAMW',seed,trial,calls,flush=True)
        write_json_exclusive(out/f'MEASURED{trial}.json',dict(rows=observed,calls=calls))
        report=estimate(guide,observed,trial,value)
        decisions.append(report)
        write_json_exclusive(out/f'TRIAL{trial}.json',report)
        if report['status']!='HALVE_ONCE':
            break
    require(report['status']=='PASS' and calls in (224,336),'G3-C blocked')
    result=dict(status='PASS_G3_C',initial=initial,coefficient=report['coefficient'],
                choices=digest({str(k):v for k,v in guide.items()}),observations=112,virtual_steps=calls,
                projections={str(s):p for s,p in projections.items()},halved=len(decisions)==2,
                inputs=claim['dependencies'],results=digest(observed),decisions=digest(decisions))
    write_json_exclusive(out/'LAMBDA.json',result)
    return result
