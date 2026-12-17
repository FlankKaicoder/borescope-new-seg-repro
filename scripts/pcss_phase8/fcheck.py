"""F01/F03 equivalence against pre-VAL CPU readbacks. No new inference."""
import gc
import json
from pathlib import Path
from tools.exp18.common import digest,require,sha256,write_json_exclusive
from .policy import SOURCE,GIB,resources,capacity
from .initialization import BASELINES,PINS,sealed,old
from . import finetune as ft
from .snapshots import hashes

PAIRS={'A03':'F01','A04':'F03'}


def audit(task):
    t=PAIRS[task]
    policy=sealed(t,'POLICY.json')
    start=sealed(t,'START.json')
    cfg=policy['config']
    seed=cfg['seed']
    spec=start['p7_stage_identity']['start']
    prior=BASELINES[seed]
    best=sealed(prior,'DONE.json')['endpoint']['best']['MASTER']
    epoch=best['epoch']
    path=Path(cfg['p7_stage']['checkpoint'])
    require(path.resolve(strict=True)==path and path.name==f'E{epoch:03}.pt'
            and spec['parent']==f'{prior}/{path.name}' and spec['epoch']==epoch and
            sha256(path)==spec['sha256']==best['checkpoint']['sha256'],'parent')
    parent=dict(task=prior,epoch=epoch,seed=seed,sha256=spec['sha256'],master=spec['source_master'],path=str(path))
    steps=old(t)/'steps.jsonl'
    require(sha256(steps)==PINS[t]['steps.jsonl']==sealed(t,'DONE.json')['steps_sha256'],'A0 batches')
    rows=[json.loads(x) for x in steps.read_bytes().splitlines()]
    require(len(rows)==1050 and policy['schedule']=='F50' and digest(cfg)==start['config_sha256']
            and cfg['recipe']=='A0' and cfg['test_authorized'] is False,'F50 settings')
    for u,r in enumerate(rows,1):
        absolute=epoch+(u-1)//21
        require(r['step']==u==r['ema_updates'] and r['lr']==ft.point(u)['lr']
                and r['criterion']['o2m']==ft.weights(absolute) and r['stage_clocks']['aux']==0
                and r['stage_clocks']['native']==21*epoch+u and r['stage_clocks']['absolute_closed']==absolute
                and r['images']==(28 if u%21==0 else 32) and r['amp_skips']==0,'clock U'+str(u))
    return policy,start,parent,rows


def historical(out,claim):
    import torch
    from scripts.pcss_phase6b.b02.isolation import train_io
    from scripts.pcss_phase6b.engine import worker as w
    from scripts.pcss_phase6b.engine.prefetch import ReplayPool
    from tools.pcss_phase5 import runtime as rt
    t=PAIRS[claim['task']]
    policy,start,parent,rows=audit(claim['task'])
    cfg=policy['config']
    ft.install(cfg,parent)
    checkpoints=json.loads((SOURCE/'configs/pcss_phase8/fine_snapshots.json').read_bytes())[t]
    bound=dict(start['bindings'],approval_sha256=digest(claim),stage='equivalence',code_commit=claim['code'],
               source_sha256=claim['source'],execution_id=claim['id'])
    owned=out/'j0'
    (owned/'checkpoints').mkdir(parents=True)
    def boundary(epoch):
        receipt=rt.checkpoint(owned,a,bound,epoch,epoch*21)
        actual=hashes(rt.read_checkpoint(owned,bound,receipt))
        expected=checkpoints[str(epoch)]
        bad=sorted(k for k in actual.keys()|expected.keys() if actual.get(k)!=expected.get(k))
        write_json_exclusive(owned/f'E{epoch:03}.json',dict(actual=actual,differences=bad))
        require(not bad,'historical snapshot '+str(bad))
        return receipt
    guard=train_io(out)
    with guard.scope():
        capacity(resources(),root=int(.65*GIB),parallel=True)
        a,ident=ft.initialize('j0',cfg)
        require(all(ident['p8_stage_identity'][k]==start['p7_stage_identity'][k]
                    for k in ('optimizer','native_moments','fresh_ema','initial_scale')),'mapped state')
        boundary(0)
        progress={}
        checked=[]
        with ReplayPool(Path(policy['root']),policy['manifest'],out/'in','j0',
                        workers=5,last_epoch=5,ram_mib=6144,timeout=420) as feed:
            for e in range(1,6):
                rt.enter_epoch(a,e)
                for i,(packet,selected) in enumerate(feed.epoch(e-1)):
                    step=21*(e-1)+i+1
                    require(step==len(checked)+1 and step<=105,'engineering cap')
                    observed=w.row_identity(rt.update(a,packet,'j0',cfg,step,selected,progress=progress,smoke=False))
                    expected=w.row_identity(rows[step-1])
                    bad=[k for k in observed.keys()|expected.keys() if observed.get(k)!=expected.get(k)]
                    require(not bad,f'historical U{step} '+str(bad))
                    checked.append(digest(observed))
                rt.close_epoch(a,e)
                print('F_EQ',t,e,step,flush=True)
            require(len(checked)==105,'short segment')
            saved=boundary(5)
            before=w.snapshot(a,5)
            cont=w.preview(a,feed,'j0',cfg,progress)
            del a
            gc.collect()
            torch.cuda.empty_cache()
            a,fresh=ft.initialize('j0',cfg)
            require(ident==fresh,'new adapter identity')
            rt.restore(owned,a,bound,saved)
            require(w.snapshot(a,5)==before,'E005 resume')
            restored=w.preview(a,feed,'j0',cfg,progress)
            require(restored==cont,'U106 continuity')
        require(not any(guard.train.events.values()),'guard')
        return dict(historical=t,updates=107,eval=0,parent=parent['epoch'],rows=digest(checked),
                    e005=digest(before),u106=digest(cont))
