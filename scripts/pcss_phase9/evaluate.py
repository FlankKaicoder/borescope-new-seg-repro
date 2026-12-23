"""A side-channel on each authorized original native VAL pass. Never re-sort scores."""
import hashlib
import json
import os
from unittest.mock import patch
import numpy as np
from .policy import (PLAN,ROOT,HEADS,require,seal,sha256,digest,sync,read)

EVALUATOR='7332fdfe473f44ba9cb51e9958fcf5995d613b4d816409d39286548664f8596c'


class ObservedNumpy:
    def __init__(self,source,conf):
        self.source,self.conf,self.seen=source,conf,[]

    def __getattr__(self,attr):
        return getattr(self.source,attr)

    def argsort(self,values,*args,**kwargs):
        idx=self.source.argsort(values,*args,**kwargs)
        if values.shape==self.conf.shape and np.array_equal(values,-self.conf):
            self.seen.append(idx.copy())
        return idx


def observe_ap(lib,records):
    native=lib.ap_per_class
    def compute(*args,**kwargs):
        conf=args[1] if len(args)>1 else kwargs['conf']
        obj=ObservedNumpy(lib.np,conf)
        with patch.object(lib,'np',obj):
            value=native(*args,**kwargs)
        require(len(obj.seen)==1,'missing or ambiguous native AP order')
        records.append((conf.copy(),obj.seen[0],np.asarray(value[5]).copy(),np.asarray(value[6]).copy()))
        return value
    return compute


def save_predictions(path,rows,ranked,metrics,mode):
    from scripts.pcss_phase6b.engine.evaluation import _index
    index=_index(rows)
    scores=np.concatenate([r['conf'] for r in rows])
    require(len(ranked)==2 and np.array_equal(ranked[0][1],ranked[1][1]),'Box/Mask order')
    data={}
    for domain,(conf,order,ap,ids) in zip(('box','mask'),ranked,strict=True):
        require(np.array_equal(scores,conf) and np.array_equal(np.sort(order),np.arange(len(order)))
                and np.all(np.diff(conf[order])<=0),'native order and confidence identity')
        require(np.array_equal(ids,np.arange(7)) and ap.shape==(7,10)
                and np.allclose(ap.mean(1),[r[domain+'_ap50_95'] for r in metrics['per_class']],atol=1e-12,rtol=0)
                and abs(ap.mean()-metrics[domain+'_map'])<=1e-12,'AP capture')
        data['ap_'+domain]=ap
    data['order']=order.astype('<i4')
    data['native_conf']=conf
    for i,row in enumerate(rows):
        for k,v in row.items():
            if mode=='STANDARD' or k in ('image_id','gt_ordinals','target_cls','pred_cls','conf','mask_iou','box_iou','tp_m','tp','gt_area'):
                data[f'{i:03d}_{k}']=v
    with path.open('xb') as f:
        np.savez_compressed(f,**data)
        f.flush()
        os.fsync(f.fileno())
    sync(path.parent)
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)==set(data) and np.array_equal(z['order'],order),'rank persistence')
    return dict(file=path.name,sha=sha256(path),bytes=path.stat().st_size,numpy=np.__version__,
                images=digest(index),count=len(scores),scores=hashlib.sha256(conf.tobytes()).hexdigest(),
                order=hashlib.sha256(data['order'].tobytes()).hexdigest())


def evaluate(a,out,binding,guard,val,epoch,role,mode,pt,charge,*,historical=None):
    from ultralytics.utils import metrics as lib
    from tools.exp18 import validation
    from tools.pcss_v04 import pilot_val
    from scripts.pcss_phase6b.engine.evaluation import _factory
    from scripts.pcss_phase6.evaluation.replay import METRICS_SHA
    from .state import numeric,snapshot
    seed=binding['seed']
    require(epoch in range(5,201,5) and role in ('MASTER','EMA') and mode in ('STANDARD','FIXED')
            and sha256(lib.__file__)==METRICS_SHA,'VAL contract')
    ident=digest(pilot_val._frozen_evaluator(val))
    require(ident==EVALUATOR,'frozen evaluator')
    state=numeric(snapshot(a))
    tag=f'{epoch:03}_{role}_{mode}'
    proof=dict(binding=binding,epoch=epoch,role=role,mode=mode,checkpoint=pt['sha'],evaluator=ident)
    if historical is not None:
        require([seed,epoch] in PLAN['historic_val'] and role=='MASTER' and mode=='STANDARD'
                and historical['binding']['checkpoint_sha256']==pt['sha']
                and historical['binding']['evaluation_state_sha256']==state['state'],'historical scope')
    root=out/'val'
    root.mkdir(exist_ok=True)
    begin=root/(tag+'.claim')
    require(not begin.exists(),'VAL already claimed')
    seal(begin,proof)
    rows,orders=[],[]
    original=validation.make_observed_validator
    native=validation._run_isolated
    def strip(callback,adapter,**kwargs):
        def clean(clone,**where):
            for name in HEADS:
                if hasattr(clone,name[:-1]):
                    delattr(clone,name[:-1])
            require(len(clone.state_dict())==561 and all(k.startswith('model.') for k in clone.state_dict()),
                    'inference graph')
            return callback(clone,**where)
        return native(clean,adapter,**kwargs)
    with patch.multiple(pilot_val,EPOCHS=tuple(range(5,201,5)),ARMS=(binding['arm_id'],)), \
         patch.object(validation,'make_observed_validator',_factory(original,rows)), \
         patch.object(validation,'_run_isolated',strip), \
         patch.object(lib,'ap_per_class',observe_ap(lib,orders)):
        runner=pilot_val.PilotValidation(output=root,scratch=out/'val_runtime',frozen=val,guard=guard,bindings=binding)
        charge('history_val' if historical is not None else 'val',tag)
        result=runner._run_pass(a,epoch,role,mode)
    require(state==numeric(snapshot(a)),'VAL modified training state')
    if historical is not None:
        require(result==historical['evaluation'] and digest(result)==historical['evaluation_sha256'],'old VAL identity')
    aux=save_predictions(root/(tag+'.npz'),rows,orders,result,mode)
    return seal(root/(tag+'.json'),dict(**proof,evaluation=result,predictions=aux,
                evaluation_sha256=digest(result),unchanged=state))
