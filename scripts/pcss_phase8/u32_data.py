"""Exact P7 U32 path with per-occurrence annotations. Serial host loader only."""
import json
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from scripts.pcss_phase7.baselines import u32_data as supply, u32
from scripts.pcss_phase7.replication import official
from tools.exp18.common import require, sha256, digest
from tools.exp18.data import SIX_TENSORS, tensor_summary
from .identity import observe
from .regions import inspect

HISTORY = {
    42: ('B02','460afbcee1c11d4f04e6a4e96ecf6afe4a203410b109a3152afc734a156fe158'),
    142: ('R01','98c1bc6c43ecbf1c0268d04be539557a442d360ad4ba599305f1e75f7158fd08'),
}


def history(seed):
    name, expected = HISTORY[seed]
    path = Path('/root/p7_20261215')/name/'formal/j0/steps.jsonl'
    require(sha256(path)==expected,'historical journal pin')
    rows = [json.loads(x) for x in path.read_bytes().splitlines()]
    (official.audit if seed==142 else supply.audit)(rows,200)
    return rows


def build(seed, out):
    require(seed in HISTORY,'seed')
    return official._build(out) if seed==142 else supply.build(out)


class Loader(supply.Loader):
    def __init__(self,trainer,ctx,seed,reference,tracked=True):
        super().__init__(trainer,ctx)
        self.ctx, self.seed, self.reference, self.tracked = ctx,seed,reference,tracked
        self.frozen=getattr(trainer,'p8_stream',None)

    def __iter__(self):
        e = self.trainer.epoch+1
        trace = observe(self.ctx,self.seed,e) if self.tracked else None
        rebind = patch.object(supply,'data',official._SeededData()) if self.seed==142 else nullcontext()
        with rebind, (trace.scope() if trace else nullcontext()):
            for batch in super().__iter__():
                meta = batch['_u32']
                step = (e-1)*21+meta['batch_index']+1
                ref = self.reference[step-1]
                require(all(v==ref[k] for k,v in meta.items()),f'P7 source or native digest U{step}')
                if trace:
                    ids,signature = trace.bind(batch)
                    region = inspect(batch,ids,signature)
                    batch['_p8'] = (ids,region)
                if self.frozen is not None:
                    record=self.frozen[step-1]
                    require(record['step']==step and record['native']==meta['native_batch_sha256']
                            and record['source']==meta['trace_sha256'],'frozen CPU digest')
                    for k,info in record['tensors'].items():
                        require(str(batch[k].dtype)==info['dtype'] and list(batch[k].shape)==info['shape'],
                                'frozen six tensor layout')
                    if trace:
                        require(all(record[k]==v for k,v in region.record.items()),'frozen eligibility')
                yield batch


def tensors(batch):
    return {k:tensor_summary(batch[k]) for k in SIX_TENSORS}


def replay(seed,out):
    import torch
    from ultralytics.cfg import get_cfg
    from scripts.pcss_phase6b.b02.isolation import train_io
    from tools.exp18.common import write_json_exclusive
    import os
    import shutil
    from time import monotonic
    from collections import Counter
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized(),'CPU replay')
    guard = train_io(out)
    trainer = SimpleNamespace(args=get_cfg(overrides=dict(u32.OPTIONS,seed=seed)),epoch=0)
    ref = history(seed)
    summaries, total, exposures = [], Counter(), Counter()
    started = monotonic()
    with guard.scope():
        ctx = build(seed,out/'in')
        loader = Loader(trainer,ctx,seed,ref)
        with (out/'BATCHES.jsonl').open('x') as log:
            for epoch in range(200):
                trainer.epoch = epoch
                if epoch==190:
                    loader.reset()
                require(shutil.disk_usage(out).free>8.25*2**30 and
                        int(Path('/sys/fs/cgroup/memory.current').read_text())-
                        int(dict(x.split() for x in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())['file']) < 25*2**30,
                        'host capacity')
                for batch in loader:
                    meta = batch['_u32']
                    ids,r = batch['_p8']
                    step = len(summaries)+1
                    row = dict(step=step,**r.record,native=meta['native_batch_sha256'],source=meta['trace_sha256'])
                    summaries.append(row)
                    for k in ('instances','valid','anchors','relations','positives','repeats'):
                        total[k]+=row[k]
                    if epoch<190:
                        s=meta['sources']
                        total['repeated_mosaics']+=sum(len(set(s[j:j+4]))<4 for j in range(0,len(s),4))
                    for j,idx in enumerate(r.positions):
                        v=ids[idx]
                        exposures[(v.source_id,v.polygon_ordinal,'active' if r.anchors[j] else 'candidate')]+=1
                    print(json.dumps(dict(**row,tensors=tensors(batch)),separators=(',',':')),file=log)
                require(len(summaries)==21*(epoch+1),'epoch length')
                log.flush()
                os.fsync(log.fileno())
                print('EPOCH',seed,epoch+1,len(summaries),round(monotonic()-started,1),flush=True)
        ctx.postcheck()
        require(not torch.cuda.is_initialized() and not any(guard.train.events.values()),'TRAIN guard')
        require(total['repeated_mosaics']=={42:6603,142:6806}[seed],'repeat audit')
        write_json_exclusive(out/'EXPOSURE.json',{'counts':[[*k,v] for k,v in sorted(exposures.items())]})
        peak = {k:max(summaries,key=lambda row:row[k])['step'] for k in ('instances','valid','peak_image','relations')}
        report = dict(status='PASS_G2',seed=seed,batches=len(summaries),totals=dict(total),peak_steps=peak,
                      ledger=sha256(out/'BATCHES.jsonl'),digest=digest(summaries),seconds=monotonic()-started)
        write_json_exclusive(out/'DONE.json',report)
        print(json.dumps(report),flush=True)


if __name__=='__main__':
    import sys
    import os
    from tools.pcss_v04.pilot_run import set_scratch
    seed = int(sys.argv[1])
    folder = Path(sys.argv[2])
    require(folder.parent==Path('/root/p8_20261218') and folder.resolve()==folder
            and folder.name in (f'replay{seed}_01',f'replay{seed}_02'),'private root')
    os.chdir(set_scratch(folder)/'tmp')
    replay(seed,folder)
