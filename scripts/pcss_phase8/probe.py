"""Strictly frozen TRAIN readouts. Reuse P7 ROI grid and PCA64 without generating DINO targets."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.exp18.common import require,sha256,write_json_exclusive
from .policy import SOURCE,ROOT,DATA,GIB,capacity,resources
from .initialization import old

LEGACY=Path('/root/p7_20261215/src_a01_03')
PROBE_PIN='933505f64438678a231efd60e8627f1ad2d761a074d5bdb8924fa88b273004d1'
STATES=json.loads((SOURCE/'configs/pcss_phase8/probe.json').read_bytes())
LAYERS=('L16','cv2')


def location(r):
    if r.get('temporary'):
        from .readout import STAGING
        return STAGING/(r['sha256']+'.pt')
    t=r['task']
    arm=old(t).name
    if r['staged']:
        folder=DATA/'p8_20261218/restore'/t
    elif t=='B02':
        folder=old(t)/'checkpoints'
    else:
        folder=DATA/f'p7_{t.lower()}_20261215'/'formal'/arm/'checkpoints'
    return folder/f"E{r['epoch']:03}.pt"


def inventory():
    require(sha256(LEGACY/'SOURCE.SHA256')==PROBE_PIN and len(STATES)==16,'historical source')
    subprocess.run(['sha256sum','--quiet','-c','SOURCE.SHA256'],cwd=LEGACY,check=True)
    require(len(set(r['master'] for r in STATES))==len(STATES),'duplicate model')
    for r in STATES:
        p=location(r)
        require(p.resolve(strict=True)==p and sha256(p)==r['sha256'],'state '+str(r['epoch'])+r['task'])
    return sha256(SOURCE/'configs/pcss_phase8/probe.json')


def implementation():
    # Import the missing A01-only modules after the verified common P7 modules.
    sys.path.append(str(LEGACY))
    from scripts.pcss_phase7.a01 import probe as ref
    require(Path(ref.__file__).resolve().is_relative_to(LEGACY)
            and Path(ref.ref.__file__).resolve().is_relative_to(LEGACY)
            and ref.BATCH==4 and ref.ref.GRID==16 and ref.ref.DIM==64,'historical readout')
    return ref


def prepare(out,p):
    import numpy as np
    import torch
    ref=p.ref
    rows=ref.train_only()
    records,xy,truth,valid,mapping=[],[],[],[],[]
    for item in rows:
        n=len(records)
        ref.geometry(item,records,xy,truth,valid)
        mapping.append(list(range(n,len(records))))
    held=ref.choose_split(records)
    split=[dict(group=s['group_id'],image=str(s['source_id']),
                side='holdout' if s['group_id'] in held else 'fit') for s in rows]
    ref.table(out/'split.csv',split)
    ref.table(out/'coverage.csv',records)
    require(sha256(out/'split.csv')==p.inputs.PROBE['split'] and
            sha256(out/'coverage.csv')==p.inputs.PROBE['coverage'] and len(held)==126 and
            len(set(a['group'] for a in split))==632 and len(records)==1266,'frozen TRAIN split')
    gt,allowed=[torch.from_numpy(np.stack(v)).reshape(1266,-1) for v in (truth,valid)]
    coord=torch.from_numpy(np.stack(xy))
    grids={k:p.grid(coord,*p.LAYERS[k][1:]) for k in LAYERS}
    images=torch.from_numpy(np.stack([ref.image(s) for s in rows]))
    require(p.kd.tree_hash(images)==p.TEACHER['images_sha256'],'TRAIN pixels')
    return dict(records=records,images=images,gt=gt,valid=allowed,grids=grids,mapping=mapping)


def collect(p,model,info):
    import torch
    from torch.nn import functional as F
    bank={k:torch.empty((1266,256,64),dtype=torch.float32) for k in LAYERS}
    before=p.frozen_hash(model)
    with torch.no_grad():
        for base in range(0,668,4):
            rgb=info['images'][base:base+4].to(p.kd.DEVICE).permute(0,3,1,2).float()/255
            maps=p.features(model,rgb)
            if base==0:
                p.confirm(model,rgb,maps)
            idx=range(base,base+4)
            objects=[j for i in idx for j in info['mapping'][i]]
            slots=[j for j,i in enumerate(idx) for _ in info['mapping'][i]]
            require(objects==list(range(objects[0],objects[-1]+1)),'order')
            region=slice(objects[0],objects[-1]+1)
            for k in LAYERS:
                v=F.grid_sample(maps[k][slots],info['grids'][k][region],align_corners=False,padding_mode='border')
                bank[k][region]=v.flatten(2).transpose(1,2).cpu()
    require(p.frozen_hash(model)==before and all(not m.training for m in model.modules()),'model changed')
    return bank


def measure(p,model,info,r,out):
    import torch
    import numpy as np
    from tools.exp18.checkpoint import state_hash
    path=location(r)
    require(sha256(path)==r['sha256'],'state identity')
    x=torch.load(path,map_location='cpu',weights_only=True)
    require(state_hash(x)==r['payload'] and x['bindings']['stage']=='formal' and x['epoch']==r['epoch']
            and x['bindings']['seed']==r['seed'] and x['class_names']==model.names and
            state_hash(x['state'])==r['master'],'original MASTER only')
    model.load_state_dict({k:v for k,v in x['state'].items() if k.startswith('model.')},strict=True)
    del x
    bank=collect(p,model,info)
    scores={}
    tag=f"{r['task']}_E{r['epoch']:03}"
    for k in LAYERS:
        data=bank.pop(k)
        require(torch.isfinite(data).all(),'finite P3 and cv2')
        result,fit=p.rank.analyze(data,info['records'],info['gt'],info['valid'],k,p.ref)
        require(len(result)==248 and fit['pca_sample']==16384,'holdout/PCA')
        p.ref.table(out/(tag+'_'+k+'.csv'),result)
        stats=dict(readout=fit['readout'],rank=fit['effective_rank'],groups=len(set(a['group'] for a in result)))
        if fit['readout']!=p.rank.MISSING:
            stats.update(p.ref.f1_score(result))
            for f in ('iou','dice','region_correct'):
                stats[f]=float(np.mean([v[f] for v in result]))
                stats['group_'+f]=float(np.mean([np.mean([v[f] for v in result if v['group']==g])
                                     for g in sorted(set(v['group'] for v in result))]))
        scores[k]=stats
    write_json_exclusive(out/(tag+'.json'),dict(model=r,scores=scores))
    return tag,scores


def main(out,records=STATES):
    import torch
    from scripts.pcss_phase6b.b02.isolation import train_io
    p=implementation()
    require(torch.__version__=='2.8.0+cu128' and os.environ['PYTHONHASHSEED']=='42','environment')
    p.kd.configure()
    guard=train_io(out)
    scores={}
    start=time.monotonic()
    with guard.scope():
        info=prepare(out,p)
        for k in LAYERS:
            info['grids'][k]=info['grids'][k].to(p.kd.DEVICE)
        path=p.nets.verified(p.ref.NANO_DIR,'nano')
        require(sha256(path)==p.inputs.PROBE['nano'],'model YAML source')
        src,_=p.load_checkpoint(str(path),device='cpu',fuse=False)
        model=p.SegmentationModel(deepcopy(src.yaml),ch=3,nc=7,verbose=False)
        p._validate_topology(model)
        model.names=dict(enumerate(p.CLASSES))
        model.eval().requires_grad_(False).to(p.kd.DEVICE)
        for r in records:
            capacity(resources(),root=int(.5*GIB),parallel=True)
            torch.cuda.reset_peak_memory_stats()
            write_json_exclusive(out/('ENTER_'+r['master']+'.json'),r)
            tag,v=measure(p,model,info,r,out)
            scores[tag]=v
            free=torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.max_memory_reserved()
            require(free>=GIB,'probe GPU headroom')
            print('STATE',tag,round(time.monotonic()-start,1),flush=True)
        require(not any(guard.train.events.values()) and len(scores)==len(records),'probe closure')
    return dict(updates=0,eval=0,states=len(scores),scores=scores)
