"""U32 F50. Preserve historical schedule operation order and absolute dual-head clock."""
import math
import warnings
from pathlib import Path
from tools.exp18.common import require,sha256,digest

SEEDS={}
UPDATES=1050
_ORIGINAL={}


def weights(epoch):
    return .1+(.8-.1)*max(1.-epoch/199,0.)


def moments(adapter, payload):
    """Remap AdamW slots by parameter name, never by changed group indices."""
    from tools.exp18.checkpoint import optimizer_names
    old = payload["optimizer"]
    current = adapter.optimizer.state_dict()
    names = optimizer_names(adapter.model, adapter.optimizer)
    require(not current["state"] and len(old["param_groups"]) == len(names) == 3, "AdamW structure")
    shaped = dict(adapter.model.named_parameters())
    restored = 0
    for group, source, current_names, saved_names in zip(current["param_groups"], old["param_groups"],
                                                        names, payload["optimizer_names"], strict=True):
        for field in ("param_group", "weight_decay", "betas", "eps", "amsgrad"):
            require(source[field] == group[field], f"AdamW {field}")
        slots = dict(zip(saved_names, source["params"], strict=True))
        require(len(slots) == len(saved_names) and set(slots) <= set(current_names), "Removed source tensor")
        for name, dest in zip(current_names, group["params"], strict=True):
            if name not in slots:
                require(name.startswith(("region_projection.", "pcss_decoder.")), "Missing native moments")
                continue
            value = old["state"][slots[name]]
            require(all(value[key].shape == shaped[name].shape for key in ("exp_avg", "exp_avg_sq"))
                    and int(value["step"]) == (payload["ema"]["head_active_updates"]
                    if name.startswith("pcss_decoder.") else payload["step"]), "AdamW source clocks")
            current["state"][dest] = value
            restored += 1
    require(restored == len(old["state"]), "Unexpected AdamW state")
    adapter.optimizer.load_state_dict(current)


def stage_lr(u):
    require(type(u) is int and 1 <= u <= UPDATES, "F50 update out of range")
    if u <= 42:
        return .0001 + .0004*((u-1)/41.)
    return .00005 + .000225*(1.+math.cos(math.pi*(u-42)/(UPDATES-42)))


def point(step, epochs=200):
    require(epochs == 200, "Factory H200 contract changed")
    lr = stage_lr(step)
    epoch, batch = divmod(step-1,21)
    return dict(step=step,epoch=epoch+1,batch_index=batch,images=28 if batch==20 else 32,
                lr=[lr]*3,betas=[.9,.999],weight_decay=[.0005,0.,0.],accumulate=1)


def clocks(seed, arm, step, value):
    require(seed in SEEDS and arm in ("j0","j1") and 0 <= step <= UPDATES
            and 0 < value <= 8, "F50 clock parameters")
    return dict(native=21*SEEDS[seed][1]+step, projection=step if arm=="j1" else None, ema=step,
                aux=value*min(1.,step/105) if arm=="j1" else 0.)


def criterion_state(model, closed_epochs):
    criterion = model.criterion
    require(type(closed_epochs) is int and 0 <= closed_epochs <= 50 and model.end2end
            and criterion.updates == closed_epochs
            and criterion.one2one.hyp.epochs == criterion.one2many.hyp.epochs == 200
            and (criterion.total,criterion.o2m_copy,criterion.final_o2m) == (1.,.8,.1)
            and (criterion.one2many.assigner.topk,criterion.one2many.assigner.topk2,
                 criterion.one2one.assigner.topk,criterion.one2one.assigner.topk2) == (10,10,7,1),
            "F50 E2E topology")
    expected = weights(model._p7_start+closed_epochs)
    require((criterion.o2m,criterion.o2o)==(expected,1.-expected), "F50 absolute E2E clock")
    return dict(updates=closed_epochs,o2m=expected,o2o=1.-expected,o2m_copy=.8,final_o2m=.1,total=1.)


def set_clock(model, closed_epochs):
    criterion = model.criterion
    criterion.updates = closed_epochs
    criterion.o2m = weights(model._p7_start+closed_epochs)
    criterion.o2o = 1.-criterion.o2m
    return criterion_state(model, closed_epochs)


def enter_epoch(adapter, epoch):
    require(type(epoch) is int and 1 <= epoch <= 50 and adapter.ema.updates == (epoch-1)*21
            and adapter.scheduler.last_epoch == epoch-2, "F50 epoch start")
    current = criterion_state(adapter.model, epoch-1)
    adapter.model.train()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        adapter.scheduler.step()
    rate = stage_lr((epoch-1)*21+1)
    require(adapter.scheduler.last_epoch == epoch-1
            and all(math.isclose(x,rate,abs_tol=1e-16) for x in adapter.scheduler.get_last_lr()),
            "F50 epoch scheduler")
    return current


def close_epoch(adapter, epoch):
    require(type(epoch) is int and 1 <= epoch <= 50 and adapter.ema.updates == epoch*21
            and adapter.scheduler.last_epoch == epoch-1, "F50 epoch close")
    criterion_state(adapter.model,epoch-1)
    return set_clock(adapter.model,epoch)


def assert_optimizer_clocks(torch, adapter, step, active_steps):
    from tools.pcss_phase2.runtime import finite_payload
    ctr = clocks(adapter._p7_seed,adapter.model._phase5_arm,step,adapter._p7_lambda)
    seen = {}
    for name,p in adapter.model.named_parameters():
        require(p.requires_grad and name.startswith(("model.","region_projection.")), "Unexpected F50 tensor")
        desired = ctr["projection"] if name.startswith("region_projection.") else ctr["native"]
        require(desired is not None, "Unexpected projection")
        state = adapter.optimizer.state.get(p)
        if not desired:
            require(state is None, "Projection inherited moments")
            continue
        require(state is not None, f"Missing F50 AdamW tensor {name}")
        seen.setdefault(desired,[]).append(state["step"])
    require(len(adapter.optimizer.state)==sum(map(len,seen.values()))
            and all(bool(torch.stack(items).eq(k).all()) for k,items in seen.items()),"F50 AdamW clock")
    finite_payload(torch,[x for s in adapter.optimizer.state.values() for x in s.values()])
    for role in (adapter.model,adapter.ema.ema):
        finite_payload(torch,[*role.parameters(),*role.buffers()])
    require(adapter.ema.updates==step and adapter.ema.head_active_updates==active_steps==0, "F50 EMA clock")


def update(adapter, packet, arm, config, step, selected, **kwargs):
    require(digest(config) == _ORIGINAL["cfg"] and not any(selected), "Unexpected F50 data/config")
    now = clocks(config["seed"],arm,step,adapter._p7_lambda)
    model = adapter.model
    constant = model._phase5_supcon
    require(constant == (adapter._p7_lambda if arm=="j1" else 0.), "F50 coefficient policy")
    model._phase5_supcon = now["aux"]
    try:
        row = _ORIGINAL["update"](adapter,packet,arm,dict(config,supcon=now["aux"]),step,selected,**kwargs)
        require(row["loss_weights"] == dict(yolo=1.,supcon=now["aux"],pcss=0.)
                and row["amp_skips"] == 0 and row["adamw_calls"] == 1, "Unexpected F50 update")
        row["stage_clocks"] = dict(**now,absolute_closed=model._p7_start+row["epoch"]-1)
        return row
    finally:
        model._phase5_supcon = constant


def restore(owned, adapter, bindings, saved):
    """Restore any bound F50 boundary, including inherited moments at E000."""
    import torch
    from tools.exp18.checkpoint import state_hash, _tree
    require(0 <= saved["epoch"] <= 50 and saved["step"] == saved["epoch"]*21
            and bindings["config_sha256"] == _ORIGINAL["cfg"]
            and adapter.scheduler.last_epoch == -1 and adapter.ema.updates == 0
            and state_hash(_tree(adapter.optimizer.state_dict(),native=True)) == adapter._p7_initial_optimizer,
            "F50 restore requires an intact fresh adapter and original bindings")
    assert_optimizer_clocks(torch,adapter,0,0)
    # Original restorer verifies the entire owned payload and takes only an empty optimizer.
    # This private adapter is discarded on any exception. No artifact is changed.
    adapter.optimizer.state.clear()
    result = _ORIGINAL["restore"](owned,adapter,bindings,saved)
    if saved["epoch"]==0:
        require(state_hash(_tree(adapter.optimizer.state_dict(),native=True)) == adapter._p7_initial_optimizer,
                "Initial inherited F50 optimizer differs")
    return result


def install(cfg,parent):
    from tools.pcss_phase5 import runtime as rt
    from . import stream
    require(not _ORIGINAL and cfg['clip_global_norm']==10 and cfg['recipe']=='A0'
            and cfg['seed']==cfg['decoder_seed']==parent['seed'] and cfg['seed'] in (42,142)
            and parent['epoch'] in range(5,201,5) and cfg['test_authorized'] is False,
            'F50 local clock context')
    stream.install()
    SEEDS[cfg['seed']]=(parent['task'],parent['epoch'])
    _ORIGINAL.update(cfg=digest(cfg),parent=parent,update=rt.update,restore=rt.restore)
    rt.assert_optimizer_clocks=assert_optimizer_clocks
    rt.point=point
    rt.criterion_state=criterion_state
    rt.enter_epoch=enter_epoch
    rt.close_epoch=close_epoch
    rt.update=update
    rt.restore=restore


def initialize(arm,cfg):
    """The parent is the exact MASTER joint Best. No scaler or EMA carry-over."""
    import torch
    from tools.exp18.checkpoint import _tree,state_hash
    from tools.exp18.native_adapter import _legacy_state_hash
    from tools.pcss_v04.integration_cuda import optimizer_signature
    from scripts.pcss_phase6b.engine.initialize import initialize as fresh
    from .policy import ROOT,DATA
    parent=_ORIGINAL['parent']
    require(arm=='j0' and _ORIGINAL['cfg']==digest(cfg),'native F50 only')
    path=Path(parent['path'])
    require(path.resolve(strict=True)==path and path.name==f"E{parent['epoch']:03}.pt"
            and any(path.is_relative_to(base) for base in (
                ROOT/'jobs',DATA/'p8_20261218/restore',Path('/root/p7_20261215/B02/formal/j0/checkpoints'),
                DATA/'p7_r01_20261215/formal/j0/checkpoints'))
            and sha256(path)==parent['sha256'],'parent receipt')
    a,ident=fresh('j0',cfg)
    for g in a.optimizer.param_groups:
        require(g['betas']==(.937,.999) and g['initial_lr']==g['lr']==.01,'factory groups')
        g['betas']=(.9,.999)
    sig=optimizer_signature(a.model,a.optimizer)
    src=torch.load(path,map_location='cpu',weights_only=True)
    e=parent['epoch']
    b=src['bindings']
    require(src['schema']=='PCSS_PHASE5_FULL_CHECKPOINT_V1' and src['epoch']==e==src['criterion']['updates']
            and src['step']==21*e==src['ema']['updates'] and b['arm_id']=='j0' and b['stage']=='formal'
            and b['execution_id']==parent['task'] and b['seed']==cfg['seed']
            and src['model_config']==a.model.yaml and src['class_names']==dict(a.model.names)
            and len(src['optimizer']['state'])==442 and abs(src['criterion']['o2m']-weights(e))<1e-12
            and state_hash(src['state'])==src['role_state_sha256']['MASTER']==parent['master'],'parent')
    a.model.load_state_dict(src['state'],strict=True)
    a.ema.ema.load_state_dict(src['state'],strict=True)
    moments(a,src)
    for k,v in src['criterion'].items():
        setattr(a.model.criterion,k,v)
    a.model._p7_start=e
    a.model._phase5_supcon=0.
    # Historical clocks() accepts a positive scalar for the inactive j1 branch.
    # Native j0 emits aux=0 and has no projection parameters.
    a._p7_seed,a._p7_lambda=cfg['seed'],1.
    set_clock(a.model,0)
    a.scheduler=torch.optim.lr_scheduler.LambdaLR(a.optimizer,lambda epoch:stage_lr(1+epoch*21)/.01)
    a.scheduler.last_epoch=-1
    require(a.scheduler.base_lrs==[.01]*3 and a.scaler.get_scale()==1 and a.ema.updates==0,'reset')
    assert_optimizer_clocks(torch,a,0,0)
    native=_tree(a.model.state_dict(),native=True)
    require(state_hash(native)==parent['master']==state_hash(_tree(a.ema.ema.state_dict(),native=True)),
            'fresh MASTER/EMA')
    a._p7_initial_optimizer=state_hash(_tree(a.optimizer.state_dict(),native=True))
    states={k:a.optimizer.state[p] for k,p in a.model.named_parameters()}
    ident.update(initial_native_sha256=_legacy_state_hash(native),initial_native_state_sha256=state_hash(native),
                 initial_model_state_sha256=state_hash(native),supcon_weight=0.,
                 native_adamw_signature_sha256=digest(sig),adamw_signature_sha256=digest(sig),
                 p8_stage_identity=dict(parent=parent['task'],epoch=e,sha256=parent['sha256'],horizon=50,
                   native_moments=state_hash(_tree(states,native=True)),optimizer=a._p7_initial_optimizer,
                   fresh_ema=True,initial_scale=a.scaler.get_scale()))
    return a,ident
