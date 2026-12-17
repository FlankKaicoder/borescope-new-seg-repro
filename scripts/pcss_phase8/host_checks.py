"""Zero-update pre-admission checks. No model instantiation."""
import os
import json
from tools.exp18.common import require
from .policy import quota,check,LIMITS,GIB,capacity,forecast,resources,ARMS
from .initialization import config,BASELINES,sealed
from .supervise import gates


def rejected(fn):
    try:
        fn()
    except (KeyError,ValueError):
        return
    raise AssertionError('invalid admission accepted')


def main():
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU')
    from scripts.pcss_phase7.baselines import u32
    from .u32 import Historical
    import torch
    from tools.pcss_phase5.run import approved_val
    from tools.pcss_phase5.eval import frozen_evaluator
    from .initialization import EVALUATOR
    from tools.exp18.common import digest
    stages=[quota(t,'formal') for t in ARMS]
    remaining=check(stages,{})
    require(all(remaining[k]==0 for k in ('formal','formal_updates','formal_eval','formal_predictions',
            'formal_states')),'matrix')
    rejected(lambda: check(stages,dict(formal_updates=1)))
    rejected(lambda: check([],dict(conditional=1)))
    rejected(lambda: check([],dict(gpu_seconds=86401)))
    rejected(lambda: check([],dict(engineering_steps=-1)))
    rejected(lambda: gates('P01','pair'))
    rejected(lambda: gates('Q01','early'))
    rejected(lambda: quota('P01','l1'))
    x=resources(True)
    capacity(x,root=int(.8*GIB))
    rejected(lambda: capacity(dict(x,anon=27*GIB)))
    rejected(lambda: capacity(dict(x,gpu_free=1024),admit=True))
    rejected(lambda: capacity(dict(x,root=(8*GIB,200000)),root=1))
    for seed,t in BASELINES.items():
        for kind in ('COCO','DINO'):
            cfg=config(seed,kind)
            require((cfg['prefix'] is None)==(kind=='COCO'),'prefix')
        s=sealed(t,'START.json')
        val,identity=approved_val(cfg)
        require(frozen_evaluator(val)==identity and digest(identity)==EVALUATOR,'evaluator')
        require(dict(u32.OPTIONS,seed=seed)==s['u32']['options'],'settings')
    for u in range(1,4201):
        y=.000909*(.01+.99*(1-((u-1)//21)/200))*min(1,(u-1)/63)
        require(abs(u32.lr(u)-y)<=1e-12,'learning rate')
    require(not torch.cuda.is_initialized(),'CUDA')
    print(json.dumps(dict(status='PASS_HOST',gpu_calls=0,updates=0,eval=0,
          forecast_bytes=forecast('A01',41,40),remaining_gpu_seconds=remaining['gpu_seconds'])))


if __name__=='__main__':
    main()
