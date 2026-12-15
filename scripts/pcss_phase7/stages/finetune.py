"""S01-S04. Paired F50 continuation with inherited AdamW state and local EMA."""
import json
import math
import warnings

from tools.exp18.common import digest, require
from .inputs import CHECKPOINTS, PREFIX, SEEDS, key_for
from .reduce import verify_gate
from .state import check_path, transfer, weights

SLOTS = {"S01":(42,"j0"),"S02":(42,"j1"),"S03":(142,"j0"),"S04":(142,"j1")}
UPDATES = 50*21
_ORIGINAL = {}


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
                lr=[lr]*3,betas=[.937,.999],weight_decay=[.0005,0.,0.],accumulate=1)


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


def config_gate(cfg):
    seed, arm = SLOTS[cfg["p7_task"]]
    require(cfg["seed"] == cfg["decoder_seed"] == seed and cfg["recipe"] == "A0"
            and cfg["supcon"] == 8 and cfg["prefix"] == PREFIX and cfg["schedule_epochs"] == 200
            and cfg["test_authorized"] is False and cfg["clip_global_norm"] == 10
            and cfg["arms"][arm]["proto_weight"] == 0, "F50 factory constants")
    stage = cfg["p7_stage"]
    require(set(stage)=={"gate","sha256","checkpoint"}, "F50 stage keys")
    gate = json.loads(check_path(stage["gate"],stage["sha256"]).read_bytes())
    verify_gate(gate)
    check_path(stage["checkpoint"],CHECKPOINTS[key_for(seed)])
    return gate


def initialize(arm, cfg):
    import torch
    from tools.exp15.regions import P3_CHANNELS, TEMPERATURE
    from tools.exp18.checkpoint import _tree, state_hash
    from tools.exp18.native_adapter import _legacy_state_hash

    seed = cfg["seed"]
    require((seed,arm)==SLOTS[cfg["p7_task"]] and digest(cfg)==_ORIGINAL["cfg"]
            and (P3_CHANNELS,TEMPERATURE)==(64,.1), "Unexpected F50 arm")
    gate = config_gate(cfg)
    value = gate["lambda"]
    expected = gate["starts"][str(seed)]
    adapter, identity = _ORIGINAL["init"](arm,cfg)
    model = adapter.model
    source = transfer(adapter,cfg["p7_stage"]["checkpoint"],key_for(seed),inherit_scaler=False)
    require(all(v==expected["source"][k] for k,v in source.items() if k!="new_tensors")
            and (arm=="j0" or (identity["initial_projection_sha256"] == expected["projection"]
                               and source["new_tensors"] == expected["source"]["new_tensors"]
                               and tuple(model.region_projection[0].weight.shape)==(128,64)
                               and tuple(model.region_projection[2].weight.shape)==(128,128))),
            "Inconsistent S parent or fresh projection")
    model._p7_start = source["epoch"]
    model._phase5_supcon = value if arm=="j1" else 0.
    adapter._p7_seed, adapter._p7_lambda = seed, value
    set_clock(model,0)
    adapter.scheduler = torch.optim.lr_scheduler.LambdaLR(
        adapter.optimizer,lambda epoch:stage_lr(1+epoch*21)/.01)
    adapter.scheduler.last_epoch = -1
    require(adapter.scheduler.base_lrs == [.01]*3 and adapter.scaler.get_scale() == 1., "F50 schedule/scaler")
    assert_optimizer_clocks(torch,adapter,0,0)
    state = _tree(model.state_dict(),native=True)
    native = {k:v for k,v in state.items() if k.startswith("model.")}
    require(state_hash(native) == source["source_master"]
            and state_hash(state) == state_hash(_tree(adapter.ema.ema.state_dict(),native=True)),
            "F50 MASTER/EMA identity")
    opt = _tree(adapter.optimizer.state_dict(),native=True)
    adapter._p7_initial_optimizer = state_hash(opt)
    moments = {name:adapter.optimizer.state[p] for name,p in model.named_parameters() if name.startswith("model.")}
    identity.update(initial_native_sha256=_legacy_state_hash(native),initial_native_state_sha256=state_hash(native),
                    initial_model_state_sha256=state_hash(state),supcon_weight=model._phase5_supcon,
                    p7_stage_identity=dict(task=cfg["p7_task"],start=source,gate=cfg["p7_stage"]["sha256"],horizon=50,
                               native_moments=state_hash(_tree(moments,native=True)),optimizer=adapter._p7_initial_optimizer,
                               fresh_ema=True,initial_scale=adapter.scaler.get_scale(),calibration=value))
    return adapter,identity


def install(cfg):
    """One S task per worker. Install before importing P6 worker.initialize."""
    from scripts.pcss_phase6b.engine import initialize as ctor
    from tools.pcss_phase5 import runtime as rt
    config_gate(cfg)
    if _ORIGINAL:
        require(_ORIGINAL["cfg"]==digest(cfg) and ctor.initialize is initialize and rt.update is update, "F50 reuse")
        return
    _ORIGINAL.update(cfg=digest(cfg),init=ctor.initialize,update=rt.update,restore=rt.restore)
    ctor.initialize = initialize
    rt.assert_optimizer_clocks = assert_optimizer_clocks
    rt.point = point
    rt.criterion_state = criterion_state
    rt.enter_epoch = enter_epoch
    rt.close_epoch = close_epoch
    rt.update = update
    rt.restore = restore
