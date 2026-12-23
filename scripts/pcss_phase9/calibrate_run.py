"""G5 collection and one closed-form joint decision. Ends before any assistant arm can start."""
import os
from pathlib import Path
import sys
import time
import torch
from .policy import ROOT,TMP,SOURCE,PIN,CAL,require,read,seal,sha256,digest,safe_id
from .training import Meter
from .calibration import decide,projections
from .measurement import choose,collect,save_cache,fetch_cache
from .packets import Packets
from .state import build,load
from .cache import Exchange
from .supervise import accepted
from .virtual import evaluate


def checkpoint(seed,e):
    end=max(25,((e+24)//25)*25)
    node=f'formal_J0_{seed}_{end:03}'
    job=ROOT/'jobs'/accepted(node)
    path=job/f'run/checkpoints/E{e:03}.pt'
    require(read(job/'MANIFEST.json')[f'run/checkpoints/{path.name}'][0]==sha256(path),'parent checkpoint')
    return path


def groups(values,n=4):
    for i in range(0,len(values),n):
        yield values[i:i+n]


def cache_name(s,e,u,kind='g'):
    return f'{kind}_{s}_{e:03}_{u:04}'


def compute(out,c,meter):
    exch=Exchange(out,c)
    choices={}
    scope={}
    all_rows={}
    manifests={}
    for seed in CAL['seeds']:
        for e in CAL['states']:
            path=checkpoint(seed,e)
            scope[seed,e]=sha256(path)
            d=out/f'eligibility_{seed}_{e:03}'
            d.mkdir()
            packs=Packets(d,c['id']+f'_q{seed}_{e}',seed,'SP')
            rows,plan=choose(packs,e)
            choices[seed,e]=plan
            all_rows[seed,e]=rows
            seal(d/'FROZEN.json',dict(population=rows,plan=plan,state=scope[seed,e]))
            packs.close(d/'FROZEN.json')
            print('eligibility',seed,e,len(plan['intersection']),flush=True)
    frozen=seal(out/'FROZEN.json',{f'{s}_{e}':dict(plan=v,state=scope[s,e]) for (s,e),v in choices.items()})
    records=[]
    for (seed,e),plan in choices.items():
        path=checkpoint(seed,e)
        require(sha256(path)==scope[seed,e],'source changed')
        state=load(path)
        a=build('SP',seed)
        d=out/f'collect_{seed}_{e:03}'
        d.mkdir()
        packs=Packets(d,c['id']+f'_m{seed}_{e}',seed,'SP')
        packs.open(e)
        block={}
        for i in range(21):
            pkt=packs.take()
            u=e*21+i+1
            if u not in plan['selected']:
                continue
            meter.charge('combinations',[seed,e,u])
            stats,vec=collect(a,state,pkt,all_rows[seed,e][i],u==plan['selected'][0])
            name=cache_name(seed,e,u)
            item=save_cache(exch.stage/(name+'.pt'),vec)
            del vec
            manifests[name]=block[name]=item
            records.append(stats)
            if len(block)==4 or u==plan['selected'][-1]:
                exch.transfer('put',block)
                exch.retire(block)
                block={}
            del pkt
        seal(d/'MEASURED.json',dict(rows=[r for r in records if r['seed']==seed and r['epoch']==e]))
        packs.close(d/'MEASURED.json')
        del a,state
    require(all(any(r['reconstruction'] for r in records if (r['seed'],r['epoch'])==k) for k in choices),'joint verification')
    initial=decide(choices,records)
    seal(out/'INITIAL.json',initial)
    by_key={(r['seed'],r['u']):r for r in records}
    for trial in (0,1):
        weights=[x/(2**trial) for x in initial['weights']]
        for (seed,e),plan in choices.items():
            path=checkpoint(seed,e)
            require(sha256(path)==scope[seed,e],'trial parent')
            state=load(path)
            a=build('SP',seed)
            for batch in groups(plan['selected'],2 if trial else 4):
                work={cache_name(seed,e,u,k):manifests[cache_name(seed,e,u,k)] for u in batch
                      for k in (('g','j') if trial else ('g',))}
                exch.transfer('get',work)
                shifts={}
                for u in batch:
                    def fetch(kind):
                        n=cache_name(seed,e,u,kind)
                        return fetch_cache(exch.stage/(n+'.pt'),manifests[n])
                    data=fetch('g')
                    orig=fetch('j') if trial else None
                    reports,j0=evaluate(a,state,data,u,weights,trial,meter.charge,orig)
                    by_key[seed,u].setdefault('updates',[]).append(reports)
                    if trial==0:
                        name=cache_name(seed,e,u,'j')
                        shifts[name]=manifests[name]=save_cache(exch.stage/(name+'.pt'),j0)
                    del data,orig,j0
                exch.retire(work)
                if shifts:
                    exch.transfer('put',shifts)
                    exch.retire(shifts)
            del a,state
        result=projections(choices,records,trial)
        seal(out/f'VIRTUAL_{trial}.json',dict(weights=weights,decision=result,inputs=frozen,records=records))
        if result['status']!='HALVE_ONCE':
            break
    require(result['status']=='PASS','scientific weight HOLD')
    return dict(status='PASS',protocol=PIN,weights=weights,trial=trial,source=c['commit'],inputs=frozen,
                cache_manifest=seal(out/'CACHE.json',manifests),evidence=sha256(out/f'VIRTUAL_{trial}.json'),
                combinations=len(records),virtual=meter.counts['virtual'],initial=sha256(out/'INITIAL.json'),
                bytes=exch.size,packets=exch.n)


def run(job):
    from tools.pcss_v04 import pilot_run
    from tools.pcss_phase2.run import approved_val
    from tools.exp18.guards import CPUExecutionGuard,TrainOnlyGuard
    from tools.pcss_phase4.initialize import _environment
    from tools.exp18.common import require
    from .state import profile
    from ultralytics.utils.tal import TaskAlignedAssigner
    from unittest.mock import patch
    c=read(job/'CLAIM.json')
    require(c['node']=='calibrate' and job==ROOT/'jobs'/safe_id(c['id']) and c['protocol']==PIN,'calibration only')
    out=job/'run'
    out.mkdir()
    scratch=pilot_run.set_scratch(out)
    os.chdir(scratch/'tmp')
    lease=TMP/c['id']
    lease.mkdir(exist_ok=False)
    leases=tuple(TMP/(c['id']+f'_{kind}{seed}_{e}') for seed in CAL['seeds'] for e in CAL['states'] for kind in ('q','m'))
    class Guard(pilot_run.PilotIO):
        def __init__(self):
            self.root=out
            self.cpu=CPUExecutionGuard((out,lease,*leases),raw_roots=('/root/autodl-tmp/损伤训练数据集',))
            self.train=TrainOnlyGuard((out,),raw_roots=('/root/autodl-tmp/损伤训练数据集',))
            self.active=False
        def _read(self,value):
            self.train.check_read(value)
    guard=Guard()
    meter=Meter(out,c)
    original=TaskAlignedAssigner._forward
    def cuda_only(assigner,scores,*args):
        require(scores.is_cuda,'no CPU fallback')
        return original(assigner,scores,*args)
    with guard.scope(),patch.object(TaskAlignedAssigner,'_forward',cuda_only):
        final=compute(out,c,meter)
    meter.file.close()
    require(meter.counts['virtual']==(6+5*final['trial'])*meter.counts['combinations'],'virtual count')
    seal(out/'LAMBDA.json',final)
    seal(out/'DONE.json',dict(id=c['id'],protocol=PIN,claim=sha256(job/'CLAIM.json'),counts=meter.counts,
                              at=time.time(),charges=sha256(out/'charges.jsonl'),decision=sha256(out/'LAMBDA.json')))


if __name__=='__main__':
    run(Path(sys.argv[1]))
