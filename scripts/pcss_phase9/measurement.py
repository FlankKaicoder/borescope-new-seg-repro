"""Eligibility and bounded gradient collection, detached from validation."""
import torch
from .methods import relation,exposure,forward
from .gradients import vjps,dot,ratios,reconstruct,parameters
from .policy import CAL,require,digest,sha256,read,seal,GIB
from .state import build,load,enter,group
from .calibration import select
import os


def eligibility(pkt):
    r=pkt['regions']
    s0,s1=[relation(r,m)[-1] for m in ('ordinary','custom')]
    p=exposure(pkt)
    bins=set()
    for cells,cls in zip(r.cells,r.classes,strict=True):
        if cells:
            bins.add(f'c{int(cls)}')
            bins.add('one' if cells==1 else 'few' if cells<=4 else 'many')
    for i,n in enumerate(p['by_class']):
        if n:
            bins.add(f'p{i}')
    return dict(u=pkt['identity']['step'],S0=s0['anchors'],S1=s1['anchors'],roi=p['roi'],valid=s1['valid'],
                relations=s1['relations'],slots=p['slots'],coverage=sorted(bins),spatial=p,
                counts={'S0':s0,'S1':s1},input=digest(pkt['identity']))


def choose(packets,e):
    cursor=packets.open(e)
    rows=[eligibility(cursor.take()) for _ in range(21)]
    decision=select(rows,e)
    # Reread these same verified CPU packets, with no second generation and no second gradient pass.
    return rows,decision


def prime(a,x):
    from tools.exp18.checkpoint import _restore_rng,restore_backend
    require(x['identity']['arm']=='J0' and x['identity']['seed']==a.identity['seed'],'J0 TRAIN reference')
    keys=a.model.load_state_dict(x['state'],strict=False)
    require(not keys.unexpected_keys and set(keys.missing_keys)=={k for k in a.model.state_dict() if group(k)!=2},
            'shared parameters')
    a.scaler.load_state_dict(x['scaler'])
    a.optimizer.zero_grad(set_to_none=True)
    restore_backend(x['backend'])
    _restore_rng(x['rng'])


def collect(a,x,packet,row,check_graph):
    from tools.pcss_phase2.dynamic import dynamic_vjp_context
    from tools.pcss_phase2.runtime import tracked_bn
    from tools.exp18.checkpoint import state_hash,_tree
    from tools.exp15.regions import supervised_contrast
    require(eligibility(packet)==row,'roster changed')
    prime(a,x)
    before=tracked_bn(a.model)
    with a.precision as precision,dynamic_vjp_context():
        precision.begin_step(row['u'])
        with torch.autocast('cuda',dtype=torch.float16):
            losses,flags,info=forward(a,packet,calibrate=True)
        require(flags==(True,True) and set(losses)=={'Y','S0','S1','A','AN'}
                and bool((tracked_bn(a.model)-before).eq(1).all()),'activity and BN')
        precision.forward_receipt(expect_normal=True)
        v=vjps(a,losses,precision)
        ratios_by_mode={}
        observations={}
        for mode in ('S0','S1','A','AN'):
            d=ratios(v['Y'],v[mode],CAL['domains']['S' if mode.startswith('S') else 'P'])
            ratios_by_mode[mode]=d['ratio']
            observations[mode]=d
        gram={}
        for mode,p in (('A0','A'),('SP','AN')):
            xy=dot(v['S1'],v[p])
            gram[mode]={}
            for k in CAL['domains']['joint']:
                y=observations[p]['y'][k]
                gram[mode][k]=[ratios_by_mode['S1'].get(k,0.)**2,ratios_by_mode[p][k]**2,xy.get(k,0.)/y**2]
        proof={}
        if check_graph:
            # Unit coefficient algebra witness only. No optimizer step and no weight decision.
            val=losses['Y']+losses['S1']+losses['AN']
            a.scaler.scale(val).backward()
            precision.backward_receipt(scale=x['scaler']['scale'])
            a.scaler.unscale_(a.optimizer)
            actual={k:p.grad.detach() for k,p in parameters(a.model).items() if p.grad is not None}
            proof=reconstruct(actual,v,dict(Y=1.,S1=1.,AN=1.))
            a.optimizer.zero_grad(set_to_none=True)
            # GradScaler carries per-optimizer state after unscale_. No live training object is touched.
            a.scaler=torch.amp.GradScaler('cuda',init_scale=1)
        payload={k:{n:z.cpu().contiguous().clone() for n,z in part.items()} for k,part in v.items()}
    size={k:sum(z.numel()*z.element_size() for z in d.values()) for k,d in payload.items()}
    require(sum(size.values())<64*1024**2 and all(z.dtype==torch.float32 for d in payload.values() for z in d.values()),
            'bounded FP32 component')
    stats=dict(seed=a.identity['seed'],epoch=x['epoch'],u=row['u'],ratio=ratios_by_mode,observations=observations,
               loss={k:float(z.detach()) for k,z in losses.items()},gram=gram,bytes=size,bind=digest(row),
               topology={k:digest([(n,list(z.shape)) for n,z in d.items()]) for k,d in payload.items()},
               reconstruction=proof)
    return stats,payload


def save_cache(path,blob):
    from tools.exp18.checkpoint import state_hash
    with path.open('xb') as f:
        torch.save(blob,f)
        f.flush()
        os.fsync(f.fileno())
    obj=dict(bytes=path.stat().st_size,sha=sha256(path),tensor=state_hash(blob))
    require(state_hash(torch.load(path,map_location='cpu',weights_only=True))==obj['tensor'],'cache roundtrip')
    seal(path.with_suffix('.json'),obj)
    return obj


def fetch_cache(path,expected):
    from tools.exp18.checkpoint import state_hash
    require(sha256(path)==expected['sha'] and path.stat().st_size==expected['bytes'],'cache integrity')
    obj=torch.load(path,map_location='cpu',weights_only=True)
    require(state_hash(obj)==expected['tensor'],'cache tensor integrity')
    return obj
