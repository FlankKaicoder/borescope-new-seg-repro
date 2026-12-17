"""Reuse the exact P7 trainer in an isolated P8 process. No package edits."""
from contextlib import contextmanager
import gc
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

from tools.exp18.common import require,digest,write_json_exclusive
from scripts.pcss_phase7.baselines import u32 as native
from scripts.pcss_phase7.replication import official
from . import u32_data
from .initialization import BASELINES,config,sealed
from .policy import SOURCE,capacity,resources,GIB
from .snapshots import hashes


class Native(native._Run):
    def __init__(self,cfg,owned,session,progress,*,initial,args=None,policy=None,smoke_done=None,context=None):
        from scripts.pcss_phase6b.engine import worker
        from tools.pcss_phase5 import runtime
        from tools.pcss_v04 import pilot_run
        self.seed=cfg['seed']
        self.parent=BASELINES[self.seed]
        require(os.environ['PYTHONHASHSEED']==str(self.seed) and cfg['clip_global_norm']==10
                and cfg['recipe']=='A0','U32 binding')
        self.worker,self.rt,self.io=worker,runtime,pilot_run
        self.cfg,self.owned,self.session,self.progress=cfg,owned,session,progress
        self.args,self.policy,self.smoke_done=args,policy,smoke_done
        self.probing=args is None
        self.stage='probe' if self.probing else ('smoke' if args.stage=='smoke' else 'formal')
        self.trial=self.stage=='smoke'
        self.resuming=not self.probing and args.stage=='resume'
        self.horizon=5 if self.trial else 200
        self.open_step,self.preview=None,{}
        self.expected=initial
        self.p7=sealed(self.parent,'START.json')
        self.ctx=u32_data.build(self.seed,session/'in') if context is None else context
        self.original=u32_data.history(self.seed)
        self.peak=0
        self.headroom=2**60
        if not self.probing:
            self.sealed=worker.binding(policy,self.stage)

    def loader(self,trainer,ctx):
        from .policy import ROOT
        from tools.exp18.common import sha256
        d=ROOT/('replay42_02' if self.seed==42 else 'replay142_01')
        path=d/'BATCHES.jsonl'
        require(sha256(path)==json.loads((d/'DONE.json').read_bytes())['ledger'],'G2 ledger')
        trainer.p8_stream=[json.loads(row) for row in path.read_bytes().splitlines()]
        return u32_data.Loader(trainer,ctx,self.seed,self.original,tracked=False)

    @contextmanager
    def treatment(self):
        options=dict(native.OPTIONS,seed=self.seed)
        require(options==self.p7['u32']['options'],'option drift')
        supply=SimpleNamespace(data=u32_data.supply.data,Loader=self.loader,
                 audit=official.audit if self.seed==142 else u32_data.supply.audit)
        with patch.multiple(native,T02=self.expected,OPTIONS=options,supply=supply):
            yield

    def launch(self,*,reload=False):
        with self.treatment():
            super().launch(reload=reload)

    def start(self,trainer):
        super().start(trainer)
        for k in ('u32','adamw_group_parameter_tensors','native_adamw_signature_sha256','proto_fp32',
                  'semantic_precision','coco_sha256','post_native_cpu_rng_sha256'):
            require(self.identity[k]==self.p7[k],'native setup '+k)
        require(self.identity['adamw_group_parameter_tensors']==dict(weight=154,bn=134,bias=154),'group sizes')

    def memory(self,row):
        import torch
        free,_=torch.cuda.mem_get_info()
        reserved=torch.cuda.memory_reserved()
        self.peak=max(self.peak,row['peak_reserved_bytes'])
        self.headroom=min(self.headroom,free+reserved-row['peak_reserved_bytes'])
        require(self.headroom>=GIB,'insufficient device margin')


class Historical(Native):
    # This path never constructs a validator and never credits formal work.
    def __init__(self,seed,out,claim):
        self.proof=json.loads((SOURCE/'configs/pcss_phase8/snapshots.json').read_bytes())[BASELINES[seed]]
        init=sealed(BASELINES[seed],'START.json')['initial_native_state_sha256']
        super().__init__(config(seed,'DINO'),out/'j0',out,{},initial=init)
        self.probing=False
        self.trial=True
        self.horizon=5
        self.stage='early'
        self.live_inputs=[]
        self.sealed=dict(self.p7['bindings'],approval_sha256=digest(claim),code_commit=claim['code'],
                         execution_id=claim['id'],stage='equivalence',source_sha256=claim['source'])
        self.rows=[]
        self.checked={}
        (self.owned/'checkpoints').mkdir(parents=True)

    def compare_state(self,epoch):
        capacity(resources(),root=int(.6*GIB),admit=False)
        saved=self.rt.checkpoint(self.owned,self.adapter,self.sealed,epoch,21*epoch)
        x=hashes(self.rt.read_checkpoint(self.owned,self.sealed,saved))
        ref=self.proof[str(epoch)]
        bad=sorted(k for k in x.keys()|ref.keys() if x.get(k)!=ref.get(k))
        write_json_exclusive(self.owned/f'E{epoch:03}.json',dict(actual=x,differences=bad))
        require(not bad,'full state mismatch '+str(bad))
        self.checked[str(epoch)]=digest(x)
        return saved

    def start(self,trainer):
        self.probing=True
        try:
            super().start(trainer)
        finally:
            self.probing=False
        if self.reload:
            self.rt.restore(self.owned,self.adapter,self.sealed,self.saved)
            require(self.worker.snapshot(self.adapter,5)==self.before,'E005 restore')
            trainer.start_epoch=5
        else:
            self.compare_state(0)

    def record(self,row):
        self.memory(row)
        step=self.step
        require(1<=step<=106 and (not self.reload or step==106),'short update cap')
        observed=self.worker.row_identity(row)
        expected=self.worker.row_identity(self.original[step-1])
        bad=[k for k in observed.keys()|expected.keys() if observed.get(k)!=expected.get(k)]
        if bad:
            write_json_exclusive(self.owned/'DIVERGENCE.json',dict(step=step,keys=bad,row=row))
            raise RuntimeError('U'+str(step)+' differs '+str(bad))
        self.rows.append(digest(observed))
        self.costs.append(row['seconds'])
        if step==106:
            self.preview[self.reload]=self.worker.snapshot(self.adapter,5)
            raise native._Finished('U106')

    def end_epoch(self,trainer):
        require(not self.reload and self.index==21 and trainer.ema.updates==self.step==21*self.epoch
                and 1<=self.epoch<=5,'epoch')
        self.rt.criterion_state(self.adapter.model,self.epoch)
        print('EQUIVALENT',self.seed,self.epoch,self.step,flush=True)
        if self.epoch==5:
            self.saved=self.compare_state(5)
            self.before=self.worker.snapshot(self.adapter,5)


def early(seed,out,claim):
    import torch
    from scripts.pcss_phase6b.b02.isolation import train_io
    guard=train_io(out)
    with guard.scope():
        run=Historical(seed,out,claim)
        run.launch()
        del run.adapter
        gc.collect()
        torch.cuda.empty_cache()
        run.launch(reload=True)
        run.ctx.postcheck()
        require(len(run.rows)==107 and run.preview[False]==run.preview[True]
                and not any(guard.train.events.values()),'early closure')
        return dict(updates=107,eval=0,states=run.checked,rows=digest(run.rows),
                    u106=digest(run.preview[True]),peak=run.peak,margin=run.headroom)
