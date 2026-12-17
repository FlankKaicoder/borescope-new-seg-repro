"""Two matched seven-class initializations. No evaluation, updates or extra pretraining."""
from pathlib import Path
import json
import os

from tools.exp18.common import require, sha256, digest, write_json_exclusive

BASE=Path('/root/p8_20261218')
RELEASE=Path(__file__).resolve().parents[2]
PINS=json.loads((RELEASE/'configs/pcss_phase8/history.json').read_bytes())
BASELINES={42:'B02',142:'R01'}
EVALUATOR='7332fdfe473f44ba9cb51e9958fcf5995d613b4d816409d39286548664f8596c'


def old(task):
    require(task in PINS,'historical arm')
    return Path('/root/p7_20261215')/task/'formal'/('j1' if task in ('F02','F04') else 'j0')


def sealed(task,name):
    p=old(task)/name
    require(sha256(p)==PINS[task][name],'P7 identity '+task+' '+name)
    return json.loads(p.read_bytes())


def config(seed,kind):
    task=BASELINES[seed]
    p=sealed(task,'POLICY.json')
    s=sealed(task,'START.json')
    cfg=p['config']
    require(digest(cfg)==s['config_sha256'] and cfg['seed']==seed and cfg['recipe']=='A0'
            and s['evaluator_sha256']==EVALUATOR and s['prefix']['transferred_keys']==126
            and s['prefix']['transfer_sha256']==cfg['prefix']['sha256']==sha256(cfg['prefix']['path'])
            and s['coco_sha256']==cfg['coco_sha256']==sha256(cfg['coco_path'])
            and kind in ('COCO','DINO'),'prefix and model binding')
    if kind=='COCO':
        cfg['prefix']=None
    return cfg


def pair(seed,folder):
    import torch
    from scripts.pcss_phase7.baselines import u32
    from scripts.pcss_phase6b.b02.isolation import train_io
    from scripts.pcss_phase6b.engine.initialize import initialize
    from tools.exp18.checkpoint import _tree, state_hash, _rng_for_safe_pickle
    from tools.pcss_phase5.run import approved_val
    from tools.pcss_phase5.eval import frozen_evaluator
    require(os.environ['PYTHONHASHSEED']==str(seed),'hash seed')
    guard=train_io(folder)
    task=BASELINES[seed]
    s=sealed(task,'START.json')
    cfg=config(seed,'COCO')
    val,identity=approved_val(cfg)
    require(frozen_evaluator(val)==identity and digest(identity)==EVALUATOR,'evaluation definition')
    with guard.scope():
        require(dict(u32.OPTIONS,seed=seed)==s['u32']['options'],'U32 settings')
        states={}
        rng={}
        yaml={}
        for kind in ('COCO','DINO'):
            a,ident=initialize('j0',config(seed,kind))
            m=a.model
            native=_tree(m.state_dict(),native=True)
            require(len(m.names)==m.model[-1].nc==7 and not a.optimizer.state and a.ema.updates==0
                    and ident['post_native_cpu_rng_sha256']==s['post_native_cpu_rng_sha256']
                    and ident['initial_projection_sha256'] is None and ident['initial_decoder_sha256'] is None
                    and a.scaler.get_scale()==1 and all(k.startswith('model.') for k in native),'native identity')
            require(state_hash(native)==ident['initial_native_state_sha256']
                    ==state_hash(_tree(a.ema.ema.state_dict(),native=True)),'MASTER vs EMA')
            if kind=='DINO':
                require(ident['prefix']==s['prefix'] and ident['initial_native_state_sha256']
                        ==s['initial_native_state_sha256']==s['e0_checkpoint']['role_state_sha256']['MASTER'],
                        'DINO E000')
            states[kind]=native
            yaml[kind]=digest(m.yaml)
            rng[kind]=state_hash(_rng_for_safe_pickle(native=True))
            del m,a
        x,y=states.values()
        prefix={k for k in x if int(k.split('.')[1])<=6}
        require(len(prefix)==126 and x.keys()==y.keys() and rng['COCO']==rng['DINO']
                and yaml['COCO']==yaml['DINO'],'keys, YAML or RNG')
        different=[]
        for k in x:
            require(x[k].shape==y[k].shape and x[k].dtype==y[k].dtype
                    and torch.isfinite(x[k]).all() and torch.isfinite(y[k]).all(),'invalid tensor')
            if state_hash(x[k])!=state_hash(y[k]):
                different.append(k)
        require(different and set(different)<=prefix and not any(guard.train.events.values()),'non-prefix change')
        doc=dict(status='E000_PAIRED',seed=seed,states={k:state_hash(v) for k,v in states.items()},
                 allowed=len(prefix),changed=len(different),unchanged_outside=len(x)-len(prefix),
                 yaml=yaml['COCO'],rng=rng['COCO'],prefix=s['prefix'],historical_evaluator=EVALUATOR,
                 updates=0,inference=0)
        write_json_exclusive(folder/'PAIR.json',doc)
        return doc
