"""Phase 8 native H200 admission. Inherits P7 trainer callbacks and evaluator."""
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import json
from unittest.mock import patch

from tools.exp18.common import require,digest,sha256,write_json_exclusive
from .u32 import Native,native,official,u32_data
from .initialization import BASELINES,config,sealed,EVALUATOR
from .policy import ARMS,ROOT,GIB,capacity,resources,forecast,PIN
from .supervise import read,require_pass
from .snapshots import hashes


def treatment(task,claim):
    seed=ARMS[task]['seed']
    require(task in ('A01','A02') and ARMS[task]['parent']=='COCO','A U32 only')
    proof=require_pass(task,'pair')/'PAIR.json'
    paired=read(proof)
    require(paired['seed']==seed and paired['status']=='E000_PAIRED','initialization receipt')
    cfg=config(seed,'COCO')
    cfg.pop('p7_task')
    cfg.pop('r01',None)
    cfg.update(allow_one_optional_h200=False,p8_task=task,p8_initial=paired['states']['COCO'],p8_pair_sha256=sha256(proof))
    origin=sealed(BASELINES[seed],'POLICY.json')
    return dict(task=task,arm='j0',implementation=dict(source=claim['source'],base=origin['implementation']),
        code_commit=claim['code'],config=cfg,native_sha256=claim['dependencies']['cpu'],
        manifest=origin['manifest'],plan_sha=PIN,assignment=ARMS[task],controls=BASELINES[seed],
        protocol='U32_H200',evaluator=EVALUATOR)


def room(task,states,pairs,pt=0,npz=0,large=False):
    x=resources()
    capacity(x,root=forecast(task,states,pairs,pt,npz))
    if large:
        require(x['anon']<25*GIB and x['available']>=4*GIB,'large-object hold')


class Training(Native):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.task=self.cfg['p8_task']
        self.pt,self.npz=0,0
        if self.smoke_done:
            self.e005=self.smoke_done['e005_fields']
            self.pt=self.smoke_done['max_pt']
            self.npz=self.smoke_done['max_npz']
        self.stream=read(ROOT/('replay42_02' if self.seed==42 else 'replay142_01')/'DONE.json')
        self.branch='COCO'
        self.wall=monotonic()

    def start(self,trainer):
        original=native.write_json_exclusive
        def publish_start(path,doc):
            require(path==self.owned/'START.json' and doc is self.start_doc,'start output')
            doc.update(from_fresh_coco=True,p8_task=self.task,p8_initialization=self.branch)
            return original(path,doc)
        with patch.object(native,'write_json_exclusive',publish_start):
            super().start(trainer)
        if not self.probing and not self.reload:
            self.pt=max(self.pt,self.start_doc['e0_checkpoint']['bytes'])

    def begin_epoch(self,trainer):
        capacity(resources())
        super().begin_epoch(trainer)

    def record(self,row):
        self.memory(row)
        if self.step==1 and not self.probing and self.trial:
            probe=read(require_pass(self.task,'l1')/'RESULT.json')['summary']
            require(digest(self.worker.row_identity(row))==probe['row'],'L1 vs Smoke')
        super().record(row)

    def boundary(self):
        remain=(self.horizon-self.epoch)//5
        room(self.task,remain+1,remain+1,self.pt,self.npz,large=True)
        super().boundary()
        e=self.epoch
        self.pt=max(self.pt,self.saved['bytes'])
        self.npz=max(self.npz,*[(self.owned/'predictions'/f'{e:03d}_{role}.npz').stat().st_size
                                for role in ('MASTER','EMA')])
        if e==5:
            payload=self.rt.read_checkpoint(self.owned,self.sealed,self.saved)
            probe=hashes(payload)
            if not self.trial:
                require(probe==self.smoke_done['e005_fields'],'formal E005 state differs')
            self.e005=probe
        room(self.task,remain,remain,self.pt,self.npz)

    def end_epoch(self,trainer):
        super().end_epoch(trainer)
        elapsed=monotonic()-self.wall
        print('P8_PROGRESS',self.task,self.step,self.horizon*21,
              round(elapsed*(self.horizon-self.epoch)/self.epoch),flush=True)

    def finish(self,guard,start_clock):
        from tools.exp18.storage_journal import fsync_directory
        w,io,owned=self.worker,self.io,self.owned
        resume_hash=self.verify_reload() if self.trial else None
        self.ctx.postcheck()
        rows=w.lines(owned/'steps.jsonl')
        observed=(official.audit if self.seed==142 else u32_data.supply.audit)(rows,self.horizon)
        live=digest(self.live_inputs)
        require(live==observed['observed_native_sha256'] and len(rows)==21*self.horizon,'inputs')
        stats=w.validate_journals(owned,dict(self.policy,native_sha256=live),self.horizon,0)
        require(guard.cpu.events['blocked_TEST']==guard.train.events['blocked_TEST']==0 and
                set(self.best)=={'MASTER','EMA'} and self.saved['step']==len(rows),'closure')
        stats['seconds_this_session']=monotonic()-start_clock
        stats['seconds']=sum(r['seconds'] for r in w.lines(owned/'epochs.jsonl'))
        write_json_exclusive(self.session/'FINISHED.json',dict(seconds=stats['seconds_this_session'],
                             pool=sha256(self.session/'in/POOL.json'),end=w.sample('close')))
        end=dict(checkpoint=self.saved,val=self.jobs,best=self.best)
        doc=dict(status='TRAIN_COMPLETE',arm=self.policy['arm'],task=self.task,stage=self.stage,seed=self.seed,
                 started_at=self.start_doc['started_at'],finished_at=io.now(),effective_updates=len(rows),
                 val_passes=self.horizon//5*4,TEST=0,amp_skips=0,policy_sha256=digest(self.policy),
                 start_sha256=sha256(owned/'START.json'),endpoint=end,resume_sha256=resume_hash,
                 e2e_endpoints={},max_pt=self.pt,max_npz=self.npz,margin=self.headroom,
                 e005_fields=self.e005,**observed,**stats)
        pin=write_json_exclusive(owned/'DONE.json',doc)['sha256']
        fsync_directory(owned)
        return dict(done=pin,steps=len(rows),eval=doc['val_passes'],margin=self.headroom,
                    max_pt=self.pt,max_npz=self.npz,peak=self.peak)


def run_training(out,claim):
    from scripts.pcss_phase6b.b02.isolation import train_io
    from scripts.pcss_phase6b.engine.evaluation import Validation
    from tools.pcss_phase5.run import approved_val
    from tools.pcss_phase5.eval import frozen_evaluator
    from tools.pcss_v04 import pilot_run as io
    task,stage=claim['task'],claim['stage']
    if task in ('A01','A02'):
        policy=treatment(task,claim)
        cls=Training
    else:
        from .auxiliary import method,Auxiliary
        policy=method(task,claim)
        cls=Auxiliary
    arm=policy['arm']
    cfg=policy['config']
    initial=cfg['p8_initial']
    if stage=='l1':
        guard=train_io(out)
        with guard.scope():
            run=cls(cfg,out,out,{},initial=initial)
            run.launch()
            run.ctx.postcheck()
            require(not any(guard.train.events.values()),'train guard')
            return dict(updates=1,eval=0,margin=run.headroom,peak=run.peak,
                        row=digest(run.worker.row_identity(run.probe_row)),initial=initial,
                        post=run.worker.snapshot(run.adapter,0))
    require(stage in ('smoke','formal','resume'),'stage')
    trial=require_pass(task,'smoke') if stage!='smoke' else None
    smoke=read(trial/arm/'DONE.json') if trial else None
    if trial:
        require(smoke['policy_sha256']==digest(policy) and smoke['effective_updates']==105
                and smoke['val_passes']==4 and smoke['resume_sha256']==sha256(trial/arm/'RESUME.json'),
                'smoke policy or reload')
    args=SimpleNamespace(stage=stage,task=task,commit=claim['code'],arm=arm,trial=trial.name if trial else '')
    if stage=='resume':
        from .resume import owner
        owned=owner(task)/arm
        session=owned/'run'/('recovery_'+out.name[-2:])
        args.resume_pin=claim['dependencies']['resume']['pin']
        require(read(owned/'POLICY.json')==policy,'resume policy')
    else:
        owned=out/arm
        session=owned/'run/s01'
        write_json_exclusive(owned/'POLICY.json',policy)
    require(session.resolve(strict=True)==session,'session root')
    val,identity=approved_val(cfg)
    require(frozen_evaluator(val)==identity and digest(identity)==EVALUATOR,'frozen evaluation')
    guard=io.PilotIO(owned,val)
    start=monotonic()
    with guard.scope():
        run=cls(cfg,owned,session,{},args=args,policy=policy,smoke_done=smoke,initial=initial)
        run.val_identity=identity
        run.validator=Validation(output=owned/'val',scratch=owned/'val_runtime',
                                 frozen=val,guard=guard,bindings=run.sealed)
        run.launch()
        return run.finish(guard,start)
