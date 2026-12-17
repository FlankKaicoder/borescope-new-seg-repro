"""Full H200 paired SupCon with the native U32 YOLO trainer and one joint clip."""
from contextlib import contextmanager
from unittest.mock import patch
import math

from tools.exp18.common import require,sha256,digest,write_json_exclusive
from .training import Training
from .u32 import native
from .policy import ARMS,RULES,PIN,ROOT
from .supervise import require_pass,read
from .initialization import EVALUATOR,sealed,BASELINES
from .reference import Reference
from .equivalence import short_circuit
from .calibration import ramp
from . import gradients,regions


def method(task,claim):
    require(task in ('B01','C01','B02','C02'),'paired task')
    seed=claim['seed']
    arm=ARMS[task]
    ref=Reference(seed)
    path=require_pass('A01','calibrate')/'LAMBDA.json'
    calibration=read(path)
    require(calibration['status']=='PASS_G3_C' and sha256(path)==claim['dependencies']['lambda']
            and calibration['inputs']['decision']==sha256(ROOT/'INITIALIZATION_DECISION.json')
            and arm['seed']==seed and arm['aux']==('polygon' if task[0]=='B' else 'box'),'method pin')
    origin=sealed(BASELINES[seed],'POLICY.json')
    # A recovered job has a new execution release. Preserve the original policy
    # identity bound inside its checkpoint. The resume claim records both pins.
    if claim['stage']=='resume':
        from .resume import owner
        prior=read(owner(task)/'CLAIM.json')
        require(prior['source']==claim['dependencies']['resume']['policy_source']
                and prior['dependencies']=={k:v for k,v in claim['dependencies'].items() if k!='resume'},
                'unaltered supervised policy')
        claim=prior
    cfg=ref.cfg.copy()
    cfg.pop('p7_task')
    cfg.pop('r01',None)
    cfg.update(allow_one_optional_h200=False,p8_task=task,p8_initial=ref.initial,p8_kind=ref.kind,
               p8_projection=calibration['projections'][str(seed)],p8_mode=arm['aux'],
               p8_factory_weight=cfg['supcon'],supcon=calibration['coefficient'],p8_lambda_sha256=sha256(path))
    return dict(task=task,arm='j1',implementation=dict(source=claim['source'],base=origin['implementation']),
                code_commit=claim['code'],config=cfg,native_sha256=claim['dependencies']['cpu'],
                manifest=origin['manifest'],plan_sha=PIN,assignment=arm,controls=ref.task,
                protocol='U32_H200_P3',evaluator=EVALUATOR)


def clocks(torch,a,step,active_head):
    from tools.pcss_phase2.runtime import finite_payload
    require(active_head==a.ema.head_active_updates==0 and a.ema.updates==step,'native EMA clock')
    expected_projection=a.p8_prefix[step]
    counters={}
    for name,p in a.model.named_parameters():
        expected=expected_projection if name.startswith('region_projection.') else step
        state=a.optimizer.state.get(p)
        if not expected:
            require(state is None,'inactive projection acquired optimizer state')
            continue
        require(state is not None and p.requires_grad,'missing parameter state')
        counters.setdefault(expected,[]).append(state['step'])
    for u,values in counters.items():
        require(bool(torch.stack(values).eq(u).all()),'AdamW clock')
    finite_payload(torch,[x for state in a.optimizer.state.values() for x in state.values()])
    for model in (a.model,a.ema.ema):
        finite_payload(torch,[*model.parameters(),*model.buffers()])


class Auxiliary(Training):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.branch=self.cfg['p8_kind']
        self.mode=self.cfg['p8_mode']
        self.maximum=self.cfg['supcon']
        self.region=None
        self.ledger=None
        self.diagnostic=None

    @contextmanager
    def treatment(self):
        from scripts.pcss_phase6b.engine import initialize as factory
        original=factory.initialize
        def initialize(arm,cfg):
            require(arm=='j0' and cfg is self.cfg,'U32 setup')
            # P5 accepts only its original scalar during model construction. No step is
            # performed until the joint scalar is attached to the live model and receipt.
            a,info=original('j1',dict(cfg,supcon=cfg['p8_factory_weight']))
            require(info['initial_native_state_sha256']==self.expected and
                    info['initial_projection_sha256']==cfg['p8_projection'] and
                    info['initial_decoder_sha256'] is None,'E000 paired initialization')
            info['supcon_weight']=a.model._phase5_supcon=self.maximum
            return a,info
        with super().treatment(),patch.object(factory,'initialize',initialize),patch.object(
                self.rt,'assert_optimizer_clocks',clocks):
            yield

    def loader(self,trainer,ctx):
        base=super().loader(trainer,ctx)
        parent=self
        class Paired(type(base)):
            def __iter__(self):
                for batch in super().__iter__():
                    _,r=batch.pop('_p8')
                    require(parent.region is None,'unconsumed eligibility')
                    parent.region=r
                    yield batch
        return Paired(trainer,ctx,self.seed,self.original,tracked=True)

    def start(self,trainer):
        from tools.exp18.checkpoint import state_hash,_tree
        from tools.pcss_v04.integration_cuda import optimizer_signature
        a,w,io=self.adapter,self.worker,self.io
        a.p8_prefix=[0]
        for row in trainer.p8_stream:
            a.p8_prefix.append(a.p8_prefix[-1]+int(row['anchors']>0))
        require(len(a.p8_prefix)==4201 and a.p8_prefix[-1]>0,'active projection prefix')
        sig=optimizer_signature(a.model,a.optimizer)
        core=[dict(g,params=[n for n in g['params'] if n.startswith('model.')]) for g in sig]
        counts={g['param_group']:len(g['params']) for g in sig}
        require(counts==dict(weight=156,bn=134,bias=156) and digest(core)==self.p7['native_adamw_signature_sha256']
                and not a.optimizer.state and a.scaler.get_scale()==1 and
                all(p.requires_grad for p in a.model.parameters()),'native optimizer identity')
        self.identity.update(recipe='U32',adamw_signature_sha256=digest(sig),
                             native_adamw_signature_sha256=digest(core),adamw_group_parameter_tensors=counts,
                             u32=self.p7['u32'],p8_mode=self.mode,p8_lambda=self.maximum)
        require(self.identity['proto_fp32'] and self.identity['semantic_precision'] and
                self.identity['post_native_cpu_rng_sha256']==self.p7['post_native_cpu_rng_sha256'],
                'native precision and RNG')
        master=_tree(a.model.state_dict(),native=True)
        require(state_hash({n:v for n,v in master.items() if n.startswith('model.')})==self.expected
                and state_hash(master)==state_hash(_tree(a.ema.ema.state_dict(),native=True)),
                'raw weight identity')
        if self.probing:
            return
        if self.reload:
            require(self.trial and self.identity == self.initial, "U106 initialization")
            self.restored = self.rt.restore(self.owned, a, self.sealed, self.saved)
            require(w.snapshot(a, 5) == self.before, "Restored E005 differs")
            trainer.start_epoch = 5
            return
        self.initial = self.identity
        self.existing, self.history, self.best = [], [], {}
        owned, args = self.owned, self.args
        if self.resuming:
            closed, self.existing, self.history, self.best, self.saved = w.replay_start(
                owned, self.policy, a, self.sealed, args)
            self.start_doc = io.json_read(owned/"START.json")
            require(closed < 200 and all(self.start_doc[k] == v for k, v in self.identity.items()),
                    "Recovery initialization or clock")
            trainer.start_epoch = closed
        else:
            (owned/"checkpoints").mkdir()
            self.saved = self.rt.checkpoint(owned, a, self.sealed, 0, 0)
            self.start_doc = dict(arm="j1", stage=self.stage, started_at=io.now(), code_commit=args.commit,
                                  config_sha256=digest(self.cfg), bindings=self.sealed, from_fresh_coco=False,
                                  **self.identity, e0_checkpoint=self.saved, evaluator_sha256=digest(self.val_identity))
            if not self.trial:
                prior = io.json_read(owned.parents[1]/args.trial/"j1"/"START.json")
                require(all(prior[k] == v for k, v in self.identity.items()) and
                        prior["e0_checkpoint"]["role_state_sha256"] == self.saved["role_state_sha256"],
                        "Smoke initialization differs")
            self.start_doc.update(p8_task=self.task,p8_initialization=self.branch,from_fresh_coco=self.branch=="COCO")
            write_json_exclusive(owned/"START.json", self.start_doc)
        self.reference = [] if self.trial else w.lines(owned.parents[1]/args.trial/"j1"/"steps.jsonl")
        require(self.trial or len(self.reference) == 105, "Smoke trajectory required")
        self.live_inputs = [(r["native_batch_sha256"], r["trace_sha256"])
                            for r in self.existing[:trainer.start_epoch*21]]
        self.steps = self.stack.enter_context(w.journal(owned/"steps.jsonl", self.existing))
        self.epochs = self.stack.enter_context(w.journal(owned/"epochs.jsonl", self.history))
        print("ADMITTED", self.stage, self.task, "j1", digest(self.policy), w.sample("start"), flush=True)

        if not self.reload:
            self.pt=max(self.pt,self.start_doc['e0_checkpoint']['bytes'])

    def begin_step(self,trainer,inputs):
        import torch
        super().begin_step(trainer,inputs)
        r=self.region
        require(r is not None and r.record['identity']==trainer.p8_stream[self.step-1]['identity'],'matched input')
        self.active=bool(r.anchors.any())
        self.value=self.maximum*ramp(self.step)
        self.aux=None
        self.raw=None
        self.diagnostic=None
        self.observed=False
        features=[]
        def objective(model,args,output):
            require(not self.observed and len(features)==1 and features[0].requires_grad,'P3 capture')
            self.observed=True
            native_loss,parts=output
            y=native_loss.sum()
            self.raw=float(y.detach())
            require(math.isfinite(self.raw),'raw native objective')
            if not self.active:
                return output
            aux=regions.loss(features[0],args[0],r,model.region_projection,self.mode)
            require(aux.dtype==torch.float32 and aux.ndim==0 and aux.isfinite(),'auxiliary arithmetic')
            self.aux=float(aux.detach())
            if self.stage=='formal' and self.step in RULES['observe']:
                path=self.owned/f'gradient_{self.step:04}.json'
                if path.exists():
                    require(self.resuming,'duplicate diagnostic')
                    self.diagnostic=read(path)
                    require(self.diagnostic['step']==self.step and self.diagnostic['mode']==self.mode and
                            self.diagnostic['identity']==r.record['identity'] and self.diagnostic['loss']==self.aux,
                            'diagnostic suffix mismatch')
                else:
                    # Keep a separate copy of the native observer output for this VJP.
                    # The real backward must independently satisfy the original observer.
                    evidence=self.precision.evidence
                    require(not evidence['a_backward'],'prior backward')
                    with torch.autocast(device_type='cuda',enabled=False):
                        g,h=gradients.gradients(y,aux,model,model.region_projection,self.scaler['scale'])
                        diag=gradients.diagnostic(self.step,self.mode,g,h,self.maximum)
                        del g,h
                    self.precision.backward_receipt(scale=self.scaler['scale'])
                    diag.update(identity=r.record['identity'],loss=self.aux,vjp=dict(evidence['a_backward']))
                    # The audited wrapper's hooks retain the original dict by reference.
                    evidence['a_backward'].clear()
                    self.diagnostic=diag
                    write_json_exclusive(path,diag)
            combined=y+short_circuit(self.value,lambda:aux)
            return combined,parts
        model=trainer.model
        handle=model.model[16].register_forward_hook(lambda m,args,out:features.append(out))
        self.open_step.callback(handle.remove)
        end=model.register_forward_hook(objective)
        self.open_step.callback(end.remove)

    def credit(self,trainer,official_step):
        import torch
        head=trainer.model.region_projection
        require(self.observed and all((p.grad is not None)==self.active for p in head.parameters()),
                'projection gradient connectivity')
        require(all(p.grad is not None for n,p in trainer.model.named_parameters() if n.startswith('model.')),
                'native gradient continuity')
        require(self.active==(self.aux is not None),'missing supervision')
        if self.active:
            require(any(bool(p.grad.count_nonzero()) for p in head.parameters()),'zero projection gradient')
        super().credit(trainer,official_step)

    def record(self,row):
        expected=self.raw+(self.aux or 0.)*self.value
        require(math.isclose(row['loss'],expected,abs_tol=1e-5,rel_tol=1e-6),'objective applied more than once')
        row.update(yolo_loss=self.raw,supcon_loss=self.aux,loss_weights=dict(yolo=1.,supcon=self.value,pcss=0.),
                   projection_updates=self.adapter.p8_prefix[self.step],p8=self.region.record,
                   projection_active=self.active,geometry=self.mode)
        self.region=None
        super().record(row)

    def finish(self,guard,start_clock):
        files=sorted(self.owned.glob('gradient_*.json'))
        wanted=[] if self.trial else sorted(f'gradient_{u:04}.json' for u in RULES['observe'])
        require([p.name for p in files]==wanted,'sparse observations')
        return super().finish(guard,start_clock)
