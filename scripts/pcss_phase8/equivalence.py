"""J0 replay, including the actual close-Mosaic transition. No validator."""
import gc
from tools.exp18.common import require,digest,write_json_exclusive
from .reference import Reference
from .u32 import Native,native,u32_data


def identical(run,epoch):
    from tools.exp18.checkpoint import state_hash
    value=run.worker.snapshot(run.adapter,epoch)
    ref=run.ref.payload(epoch)
    fields={k:state_hash(ref['state' if k=='master' else k]) for k in ('master','ema','optimizer',
                                                                       'scheduler','scaler','rng')}
    fields.update(criterion=ref['criterion'],backend=ref['backend'])
    require(value==fields,'native state E'+str(epoch))
    return digest(value)


class Segment(Native):
    def __init__(self,ref,out,mode,start,stop,context):
        self.ref=ref
        self.mode=mode
        self.first,self.last=start,stop
        require(start in (0,5,185,190,200) and 0<=stop-start*21<=106,'short segment cap')
        self.lines=[]
        self.checks={}
        self.token=None
        super().__init__(ref.cfg,out,out,{},initial=ref.initial,context=context)

    def loader(self,trainer,ctx):
        loader=super().loader(trainer,ctx)
        if self.mode=='native':
            return loader
        loader.tracked=True
        parent=self
        class Controlled(type(loader)):
            def __iter__(self):
                for batch in super().__iter__():
                    _,regions=batch.pop('_p8')
                    parent.token=regions.record['identity']
                    # Both zero and off preserve the native graph and parameter set.
                    if parent.mode=='zero':
                        require(short_circuit(0.,None) is None,'zero-loss branch')
                    yield batch
        return Controlled(trainer,ctx,self.seed,self.original,tracked=True)

    def start(self,trainer):
        super().start(trainer)
        if self.first:
            self.ref.restore(self.adapter,self.first)
            trainer.start_epoch=self.first
        self.checks[self.first]=identical(self,self.first)
        if self.first==200:
            raise native._Finished('L1')

    def record(self,row):
        self.memory(row)
        expected=self.worker.row_identity(self.ref.rows[self.step-1])
        measured=self.worker.row_identity(row)
        require(self.step==self.first*21+len(self.lines)+1<=self.last and measured==expected,
                'reference update '+str(self.step))
        require((self.token is None)==(self.mode=='native'),'tracking mode')
        self.lines.append(digest(measured))
        self.costs.append(row['seconds'])
        self.token=None
        if self.step==self.last:
            self.preview=self.worker.snapshot(self.adapter,self.epoch-1)
            raise native._Finished('L1')

    def end_epoch(self,trainer):
        require(self.index==21 and self.step==trainer.ema.updates==self.epoch*21,'credit')
        if self.epoch%5==0:
            self.checks[self.epoch]=identical(self,self.epoch)
        print('MATCH',self.mode,self.epoch,flush=True)


def short_circuit(weight,fn):
    if weight==0:
        return None
    require(weight>0 and callable(fn),'auxiliary weight')
    return weight*fn()


def compare(out,claim):
    import torch
    from scripts.pcss_phase6b.b02.isolation import train_io
    stage=claim['stage']
    mode='native' if stage=='late' else stage
    require(mode in ('native','off','zero'),'equivalence mode')
    blocks=[(185,3991),(200,4200)] if mode=='native' else [(0,106),(5,106),(185,3886),(190,3991),(200,4200)]
    guard=train_io(out)
    records=[]
    with guard.scope():
        ref=Reference(claim['seed'])
        context=u32_data.build(ref.seed,out/'in')
        for j,(e,u) in enumerate(blocks):
            d=out/f's{j}'
            d.mkdir()
            run=Segment(ref,d,mode,e,u,context)
            run.launch()
            run.ctx.postcheck()
            require(len(run.lines)==u-21*e,'segment length')
            records.append(dict(start=e,stop=u,steps=len(run.lines),digest=digest(run.lines),
                                matches=run.checks,preview=digest(run.preview)))
            del run
            gc.collect()
            torch.cuda.empty_cache()
        if mode!='native':
            require(records[0]['preview']==records[1]['preview'],'continuous/restored U106')
        require(not any(guard.train.events.values()),'TRAIN only')
    return dict(mode=mode,updates=sum(r['steps'] for r in records),segments=records,eval=0)
