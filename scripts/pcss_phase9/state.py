"""Disjoint auxiliary clocks, immutable model state and deterministic restore."""
from types import SimpleNamespace
import copy
import os
import warnings
from pathlib import Path
from .policy import (PLAN,MATRIX,HEADS,PIN,SOURCE,ROOT,require,sha256,read,seal,digest,sync)

NATIVE={42:'c2fdc9b01866ad62a2492f57172113b20fa2702db53b85fe782ae42b4418870e',
        142:'f76bbd994086bfed4f8df7a73d1891a5b51776df3764a0c0a009fee0c4d9b0b6'}


def families(arm):
    return tuple(bool(x) for x in MATRIX['arms'][arm])


def group(name):
    for i,k in enumerate(HEADS):
        if name.startswith(k):
            return i
    require(name.startswith('model.'),'non-native name '+name)
    return 2


class DualEMA:
    """Keep the single native EMA decay. Copy back inactive head buffers exactly."""
    def __init__(self, ema):
        self.native=ema
        self.counts=[0,0]

    @property
    def updates(self):
        return self.native.updates

    @property
    def ema(self):
        return self.native.ema

    def update(self,model,active):
        require(len(active)==2 and all(type(a)==bool for a in active),'head flags')
        before=self.updates
        saved={k:v.detach().clone() for k,v in self.ema.state_dict().items()
               if group(k)!=2 and not active[group(k)]}
        self.native.update(model)
        require(self.updates==before+1,'native EMA clock')
        if saved:
            dst=self.ema.state_dict()
            for k,v in saved.items():
                dst[k].copy_(v)
        self.counts=[c+int(a) for c,a in zip(self.counts,active,strict=True)]

    def state_dict(self):
        return dict(updates=self.updates,projection_steps=self.counts[0],decoder_steps=self.counts[1],
                    state=self.ema.state_dict())

    def load_state_dict(self,x):
        self.native.updates=x['updates']
        self.counts=[x['projection_steps'],x['decoder_steps']]
        require(all(0<=n<=self.updates for n in self.counts),'EMA counters')
        self.ema.load_state_dict(x['state'],strict=True)


def check_grad(model,active):
    for k,p in model.named_parameters():
        expected=p.requires_grad and (*active,True)[group(k)]
        require((p.grad is not None)==expected,'gradient connectivity '+k)


def clocks(adapter,step):
    import torch
    from tools.pcss_phase2.runtime import finite_payload
    states={}
    for k,p in adapter.model.named_parameters():
        n=(*adapter.ema.counts,step)[group(k)] if p.requires_grad else 0
        slot=adapter.optimizer.state.get(p)
        if n:
            require(slot is not None and slot['exp_avg'].shape==slot['exp_avg_sq'].shape==p.shape,'slot '+k)
            states.setdefault(n,[]).append(slot['step'])
        else:
            require(slot is None,'spurious AdamW state '+k)
        require(p.grad is None,'uncleared gradient '+k)
    require(adapter.ema.updates==step and all(bool(torch.stack(v).eq(n).all()) for n,v in states.items()),'clock')
    finite_payload(torch,[x for s in adapter.optimizer.state.values() for x in s.values()])
    for role in (adapter.model,adapter.ema.ema):
        finite_payload(torch,[*role.parameters(),*role.buffers()])


def profile(seed):
    cfg=read(SOURCE/'configs/pcss_phase4/phase4_seed142.json')
    return dict(cfg,seed=seed,decoder_seed=seed,matching_seed=seed)


def check_optimizer(args,opt,legacy):
    # The upstream builder passes lr and betas on each group, not to the constructor.
    lr,betas,bias=(.01,(.937,.999),.1) if legacy else (PLAN['lr0'],tuple(PLAN['betas']),PLAN['warmup_bias_lr'])
    defaults=(.001,(.9,.999)) if legacy else (lr,betas)
    require((opt.defaults['lr'],tuple(opt.defaults['betas']))==defaults and
            opt.defaults['eps']==1e-8 and opt.defaults['weight_decay']==.01,'AdamW constructor defaults')
    require((args.lr0,args.momentum,args.warmup_bias_lr)==(lr,betas[0],bias),'model recipe')
    groups=opt.param_groups
    require([g['param_group'] for g in groups]==['weight','bn','bias'] and
            [g['weight_decay'] for g in groups]==[.0005,0.,0.] and
            all(g['lr']==lr and tuple(g['betas'])==betas and g['eps']==1e-8 for g in groups),
            'AdamW effective group recipe')


def build(arm,seed,*,legacy=False,device='cuda'):
    import torch
    from tools.exp18.checkpoint import optimizer_names, state_hash, _tree
    from tools.exp18.native_adapter import COCO_SHA256
    from tools.pcss_phase2.runtime import precision_wrapper
    from tools.pcss_phase3.native import NATIVE_ADAMW_SIGNATURE
    from tools.pcss_phase4.initialize import _environment,_build,CLASS_WEIGHTS_SHA
    from tools.pcss_v04.core import PCSSDecoder
    from tools.pcss_v04.integration_cuda import optimizer_for,optimizer_signature,weights_from_file
    from ultralytics.utils.torch_utils import ModelEMA

    require(not legacy or arm=='J0','legacy is restricted to J0')
    _environment(device)
    cfg=profile(seed)
    require(cfg['coco_sha256']==COCO_SHA256 and sha256(cfg['class_weights_path'])==CLASS_WEIGHTS_SHA,'input hashes')
    proj,dec=families(arm)
    model,rng=_build('c0' if proj else 'j0',cfg,seed,device)
    if dec:
        pre=torch.get_rng_state()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            decoder=PCSSDecoder()
        model.add_module('pcss_decoder',decoder.to(device).train(model.training))
        require(torch.equal(torch.get_rng_state(),pre),'decoder RNG')
    blocks=[{k:v for k,v in model.state_dict().items() if group(k)==i} for i in range(3)]
    hashes=[state_hash(_tree(b,native=True)) if b else None for b in blocks]
    require([len(x) for x in blocks]==[4*proj,4*dec,561] and hashes[2]==NATIVE[seed],'E000 identity')
    params=dict(model.named_parameters())
    require([k for k,p in params.items() if not p.requires_grad]==['model.23.dfl.conv.weight'],'frozen DFL')
    opt=optimizer_for(model)
    sig=optimizer_signature(model,opt)
    native=[dict(g,params=[k for k in g['params'] if group(k)==2]) for g in sig]
    require(digest(native)==NATIVE_ADAMW_SIGNATURE and [len(g['params']) for g in native]==[101,90,100],
            'native optimizer mapping')
    aux=2*(proj+dec)
    require([len(g['params']) for g in sig]==[101+aux,90,100+aux] and not opt.state,'auxiliary groups')
    if not legacy:
        model.args.lr0=PLAN['lr0']
        model.args.momentum=PLAN['betas'][0]
        model.args.warmup_bias_lr=0.
        for g in [opt.defaults,*opt.param_groups]:
            g.update(lr=PLAN['lr0'],betas=tuple(PLAN['betas']))
    check_optimizer(model.args,opt,legacy)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:(1-e/200.)*.99+.01)
    sched.last_epoch=-1
    require(sched.base_lrs==sched.get_last_lr()==[model.args.lr0]*3
            and all(g['initial_lr']==model.args.lr0 for g in opt.param_groups),'schedule start')
    names=optimizer_names(model,opt)
    ident=dict(seed=seed,arm=arm,legacy=legacy,protocol=PIN,rng=rng,hashes=hashes,
               optimizer=digest(optimizer_signature(model,opt)),
               structure=digest([[(k,list(params[k].shape),str(params[k].dtype),params[k].requires_grad)
                                   for k in ns] for ns in names]))
    a=SimpleNamespace(model=model,optimizer=opt,scheduler=sched,ema=DualEMA(ModelEMA(model)),
                      identity=ident,names=names,scaler=None,weights=None)
    if device=='cuda':
        a.scaler=torch.amp.GradScaler('cuda',init_scale=cfg['amp_initial_scale'])
        a.precision=precision_wrapper(model)
        if dec:
            a.weights=weights_from_file(Path(cfg['class_weights_path']))
    clocks(a,0)
    return a


def enter(a,epoch):
    a.model.train()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        a.scheduler.step()
    base=a.model.args.lr0*((1-(epoch-1)/200.)*.99+.01)
    require(a.scheduler.last_epoch==epoch-1 and a.scheduler.get_last_lr()==[base]*3,'epoch schedule')


def snapshot(a):
    from tools.exp18.checkpoint import _tree,_rng_for_safe_pickle,backend_state,optimizer_names
    require(a.names==optimizer_names(a.model,a.optimizer),'optimizer name drift')
    return _tree(dict(state=a.model.state_dict(),ema=a.ema.state_dict(),optimizer=a.optimizer.state_dict(),
                      scheduler=a.scheduler.state_dict(),scaler=a.scaler.state_dict(),
                      rng=_rng_for_safe_pickle(native=True),backend=backend_state()),native=True)


def numeric(x,*,old=False):
    from tools.exp18.checkpoint import state_hash
    keys=('state','ema','optimizer','scheduler','scaler','rng','backend')
    d={k:x[k] for k in keys}
    if old:
        d['ema']=dict(state=x['ema']['state'],updates=x['ema']['updates'])
    return {k:state_hash(v) for k,v in d.items()}


def save(a,out,epoch,binding):
    import torch
    x=snapshot(a)
    step=epoch*21
    require(step==a.ema.updates,'checkpoint step')
    x.update(schema='P9-1',step=step,epoch=epoch,bindings=binding,identity=a.identity,optimizer_names=a.names,
             model_config=a.model.yaml,class_names=dict(a.model.names))
    path=out/f'checkpoints/E{epoch:03}.pt'
    path.parent.mkdir(exist_ok=True)
    with path.open('xb') as f:
        torch.save(x,f)
        f.flush()
        os.fsync(f.fileno())
    sync(path.parent)
    sig=numeric(x)
    r=dict(step=step,epoch=epoch,sha=sha256(path),bytes=path.stat().st_size,numeric=sig,binding=digest(binding))
    y=load(path,r)
    require(y['bindings']==binding and y['identity']==a.identity and y['optimizer_names']==a.names,'roundtrip')
    seal(path.with_suffix('.json'),r)
    return r


def load(path,r=None):
    import torch
    if r is None:
        r=read(path.with_suffix('.json'))
    require(sha256(path)==r['sha'] and path.stat().st_size==r['bytes'],'damaged checkpoint')
    x=torch.load(path,map_location='cpu',weights_only=True)
    require(x['schema']=='P9-1' and x['step']==r['step']==x['epoch']*21 and
            r['binding']==digest(x['bindings']) and numeric(x)==r['numeric'],'state checksum')
    return x


def restore(a,x):
    from tools.exp18.checkpoint import _restore_rng,restore_backend
    require(x['identity']==a.identity and x['optimizer_names']==a.names and x['model_config']==a.model.yaml
            and x['class_names']==dict(a.model.names),'cold mapping')
    a.model.load_state_dict(x['state'],strict=True)
    a.ema.load_state_dict(x['ema'])
    a.optimizer.load_state_dict(copy.deepcopy(x['optimizer']))
    a.scheduler.load_state_dict(copy.deepcopy(x['scheduler']))
    a.scaler.load_state_dict(x['scaler'])
    restore_backend(x['backend'])
    _restore_rng(x['rng'])
    clocks(a,x['step'])
    require(numeric(snapshot(a))==numeric(x),'cold numeric equality')
