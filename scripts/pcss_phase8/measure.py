"""TRAIN-only frozen observations under the selected J0. No live optimizer steps."""
from pathlib import Path
import ctypes
import gc
import json
import os
import signal
import sys

from tools.exp18.common import require,sha256,digest,write_json_exclusive
from .policy import ROOT,capacity,resources,GIB
from .reference import Reference
from .equivalence import identical
from .u32 import Native,native,u32_data
from . import gradients,regions
from .calibration import MODES,EPOCHS
from .supervise import read,process_info,JOBS


def projection(ref):
    from scripts.pcss_phase6b.engine.initialize import initialize
    from tools.exp18.checkpoint import state_hash
    a,info=initialize('j1',ref.cfg)
    head=a.model.region_projection
    require(info['initial_native_state_sha256']==ref.initial and info['initial_decoder_sha256'] is None
            and info['post_native_cpu_rng_sha256']==ref.start['post_native_cpu_rng_sha256']
            and sum(p.numel() for p in head.parameters())==24832,'auxiliary initialization')
    return head,info['initial_projection_sha256']


def pack(vector):
    return {k:t.detach().cpu().clone() for k,t in vector.items()}


class Observe(Native):
    def __init__(self,ref,d,choice,head,rows,vectors,context):
        self.ref,self.choice,self.head=ref,choice,head
        self.rows,self.vectors=rows,vectors
        super().__init__(ref.cfg,d,d,{},initial=ref.initial,context=context)

    def loader(self,trainer,ctx):
        obj=super().loader(trainer,ctx)
        obj.tracked=True
        return obj

    def start(self,trainer):
        import torch
        from tools.exp18.checkpoint import _rng_for_safe_pickle,_restore_rng
        super().start(trainer)
        epoch=self.choice['epoch']
        payload=self.ref.restore(self.adapter,epoch)
        pin=identical(self,epoch)
        trainer.epoch=epoch
        loader=trainer.train_loader
        if epoch==190:
            loader.reset()
        wanted=self.choice['regular']+[self.choice['stress']]
        checks=[]
        for batch in loader:
            meta=batch.pop('_u32')
            u=epoch*21+meta['batch_index']+1
            if u not in wanted:
                continue
            checks.append(u)
            _,r=batch.pop('_p8')
            require(r.anchors.any(),'missing anchor support')
            rng=_rng_for_safe_pickle(native=True)
            try:
                native_batch=super(type(trainer),trainer).preprocess_batch(batch)
                pair=[]
                for mode in MODES:
                    trainer.model.load_state_dict(payload['state'],strict=True)
                    trainer.model.train()
                    _restore_rng(payload['rng'])
                    result,y,s=self.measure(trainer,native_batch,r,u,mode)
                    pair.append(result['native'])
                    self.rows.append(dict(seed=self.seed,epoch=epoch,step=u,mode=mode,identity=r.record['identity'],
                                          state=pin,inputs=meta['native_batch_sha256'],connected=True,**result))
                    self.vectors.append((y,s))
                require(pair[0]==pair[1],'unpaired native objective')
            finally:
                _restore_rng(rng)
            if len(checks)==4:
                break
        require(sorted(checks)==sorted(wanted) and not any(p.grad is not None for p in trainer.model.parameters()),
                'measurement closure')
        raise native._Finished('L1')

    def measure(self,trainer,batch,r,step,mode):
        import torch
        marker=self.owned.parent/f'ENTER_{step:04}_{mode}.json'
        write_json_exclusive(marker,dict(step=step,mode=mode,seed=self.seed,identity=r.record['identity']))
        model=trainer.model
        scale=trainer.scaler.get_scale()
        require(scale==self.ref.rows[21*trainer.epoch]['amp_scale'],'frozen scaler')
        features=[]
        torch.cuda.reset_peak_memory_stats()
        with self.adapter.precision as observer:
            observer.begin_step(step)
            hook=model.model[16].register_forward_hook(lambda m,args,out:features.append(out))
            try:
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    loss,parts=model(dict(batch))
                    yolo=loss.sum()
            finally:
                hook.remove()
            observer.forward_receipt(expect_normal=False)
            require(len(features)==1 and features[0].requires_grad,'fused P3')
            aux=regions.loss(features[0],batch,r,self.head,mode)
            y,s=gradients.gradients(yolo,aux,model,self.head,scale)
            observer.backward_receipt(scale=scale)
        stats,proto=gradients.describe(y,s)
        self.memory(dict(peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        return dict(native=float(yolo.detach()),aux=float(aux.detach()),domains=stats,proto=proto,
                    scale=scale,margin=self.headroom,peak=self.peak),pack(y),pack(s)


def sample(seed,folder,descriptor):
    import torch
    from scripts.pcss_phase6b.b02.isolation import train_io
    from tools.exp18.checkpoint import state_hash
    guard=train_io(folder)
    with guard.scope():
        ref=Reference(seed)
        choices=read(ROOT/'admission'/f'seed{seed}.json')['choices']
        require([r['epoch'] for r in choices]==list(EPOCHS),'snapshot list')
        context=u32_data.build(seed,folder/'in')
        proj,init=projection(ref)
        frozen=pack(proj.state_dict())
        rows,vectors=[],[]
        for choice in choices:
            e=choice['epoch']
            capacity(resources(),parallel=True)
            dest=folder/f'E{e:03}'
            dest.mkdir()
            run=Observe(ref,dest,choice,proj,rows,vectors,context)
            run.launch()
            run.ctx.postcheck()
            require(len(rows)==len(vectors)<=56 and state_hash(pack(proj.state_dict()))==state_hash(frozen),
                    'fixed readout or charge')
            print('OBSERVED',seed,e,len(rows),flush=True)
            del run
            gc.collect()
            torch.cuda.empty_cache()
        require(len(rows)==56 and not any(guard.train.events.values()),'TRAIN observations')
    with os.fdopen(descriptor,'wb') as f:
        torch.save(dict(projection=frozen,vectors=vectors),f)
        f.flush()
    write_json_exclusive(folder/'OBSERVATIONS.json',dict(seed=seed,projection=init,rows=rows))


def main():
    require(ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)==0,'parent')
    seed=int(sys.argv[1])
    out=JOBS/os.environ['P8_JOB']
    claim=read(out/'CLAIM.json')
    require(seed in (42,142) and os.environ['PYTHONHASHSEED']==str(seed) and
            claim['stage']=='calibrate' and os.getppid()==int(sys.argv[3]) and
            sha256(out/'CLAIM.json')==os.environ['P8_CLAIM'] and not (out/'CLOSE.json').exists(),'claim')
    d=out/f'seed{seed}'
    d.mkdir()
    with native._scratch(d):
        sample(seed,d,int(sys.argv[2]))


if __name__=='__main__':
    main()
