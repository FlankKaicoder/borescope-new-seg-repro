"""R02 only. Reuse T02 A0, J0 and the entire P5 update with B02's observed AdamW schedule.

The CLI reads receipts only. install() is called by the metered P7 worker before building an adapter.
"""
import argparse
import json
import math
import os
from pathlib import Path
import warnings

from tools.exp18.common import digest, require
from tools.exp18.schedule import point as t02_point
from scripts.pcss_phase7.stages.inputs import REPLAY

TASK = "R02"
EPOCHS, STEPS, WARMUP = 200, 21, 63
LR0, LR_END = .000909, .01
BETAS = (.9, .999)
DECAY = (.0005, 0., 0.)
GROUPS = ("weight", "bn", "bias")
T02_DONE = "70aa8e42b0f7061213eab98e308ab9eaa9e8b1bdbd65071bd12f8363e80b1bb5"
B02_DONE = "d220669608b6af6d8961f7ff1cc8b6d82b0f5126c291f79e112b7514714507df"
T02_START = "2e972d1055f7ab703d9cd428e2c25faf81f98f04be1023bed7723e000777d71f"
T02_CONFIG = "5494a92e05da321d094892767844760d9e77eda908165f45bbe1237fab7cbdb6"
T02_ADAMW = "478d52008c205bc369ea9a2bf40ad8102b150bcdcf9b8ebb3745956d53476236"
B02_ADAMW = "acd5b5487401c62d3a299376c69afbc9a7d9b370b54c1295b74b3887dd5166f8"
T02_RECIPE = "1768867b16396f36229b60a2b0648c903d9968238a587cc38858f8d9b24c07d2"
T02_U1 = "8a77206501fbb88514ef1336d109bcb32f6eb057107d764c8e59cc10208a756e"
EVALUATOR = "7332fdfe473f44ba9cb51e9958fcf5995d613b4d816409d39286548664f8596c"
A0 = {
    1: "e57e3583d842da026c7741b64603a3caa308f725911fe545950ce01ce6cd2356",
    105: "3b8f2cf97b648f693784c51a18e045a0f3bae002abdfd38266723069fd210c49",
    4200: "2475663720738ad9d499a3a4564f2be7be4aaf0a5f1777a93a76a47610f07b1b",
}
U32 = {
    1: "e8d6ec9eb1dd885adab11b870e7eea4e509f5ed6a31011fe8f5f35c88a58b89b",
    105: "2c5e7de42b5d3361f0414edc4560cfe251c3ca3bb94e7d350c5040599709e3e5",
    4200: "568e8d1f9e3a8eed2595ce32d638173f5ce0f6c86243db54fc6a0c7cb49b94dc",
}
FIELDS = ("step", "lr", "betas", "weight_decay", "accumulate")
_INSTALLED = {}


def specification():
    return dict(schema="P7_R02_BRIDGE_V1", task=TASK, seed=42, arm="j0", recipe="A0",
                optimizer="AdamW", lr0=LR0, lrf=LR_END, cos_lr=False, warmup_steps=WARMUP,
                warmup_bias_lr=0., betas=list(BETAS), weight_decay=list(DECAY), eps=1e-8,
                groups=list(GROUPS), accumulate=1, updates=4200, native=A0[4200],
                schedule=U32[4200], t02=T02_DONE, b02=B02_DONE, signature=B02_ADAMW)


def _base(epoch0):
    return LR0 * (max(1 - epoch0/EPOCHS, 0) * (1. - LR_END) + LR_END)


def point(step, epochs=EPOCHS):
    require(epochs == EPOCHS, "R02 requires the H200 clock")
    tick = t02_point(step, epochs)
    rate = _base(tick["epoch"]-1)
    if step <= WARMUP:
        # Ultralytics uses ni = step - 1. Do not reorder the floating point operations.
        import numpy as np
        rate = float(np.interp(step-1, [0, WARMUP], [0., rate]))
    return dict(tick, lr=[rate]*3, betas=list(BETAS))


def _optimizer_signature(rows):
    return digest([[r[k] for k in FIELDS] for r in rows])


def _stream(rows):
    return digest([(r["native_batch_sha256"], r["trace_sha256"]) for r in rows])


def _base_config(cfg):
    return {k: v for k,v in cfg.items() if not k.startswith("p7_")}


def _configure(cfg):
    # L1 reads the old matrix profile directly. Its unused PCSS budget must be zero for J0.
    require(cfg.get("p7_task") == TASK and "p7_stage" not in cfg and "p7_transfer" not in cfg,
            "Expected the R02 J0 assignment")
    if "frozen_normal_slots" not in cfg:
        cfg.update(frozen_class_exposures=[0]*6, frozen_active_aux_steps=0, frozen_normal_slots=0)
    require(digest(_base_config(cfg)) == T02_CONFIG, "R02 must preserve the T02 base configuration")
    require(cfg.setdefault("p7_bridge", specification()) == specification(), "Inconsistent R02 recipe")


def _criterion(closed):
    many = .1 + (.8-.1)*max(1.-closed/199, 0.)
    return dict(updates=closed, o2m=many, o2o=1.-many, o2m_copy=.8, final_o2m=.1, total=1.)


def _row(r, u):
    scheduled = point(u)
    require(all(r[k] == v for k,v in scheduled.items()) and r["criterion"] == _criterion((u-1)//STEPS)
            and r["adamw_calls"] == 1 and r["ema_updates"] == u and r["amp_scale"] == 2**((u-1)//2000)
            and r["amp_skips"] == r["decoder_updates"] == r["normal_images"] == r["active_rois"] == 0
            and r["selected_rois"] == 0 and r["selected_class_exposures"] == r["eligible_class_exposures"]
            == r["class_exposures"] == [0]*6 and r["loss_weights"] == dict(yolo=1., supcon=0., pcss=0.) and "local" not in r
            and all(r[k] is None for k in ("matching_sha256", "n_replay_sha256", "roi_target_sha256",
                                           "pcss_loss", "supcon_loss"))
            and math.isfinite(r["loss"]) and r["loss"] == r["yolo_loss"]
            and 0 < r["postclip"]["joint"] <= 10.001, f"R02 journal drift at U{u}")
    if u == 1:
        require(_stream([r]) == A0[1] and digest(r["native_loss_parts"]) == T02_U1
                and r["yolo_loss"] == 773.5218505859375, "T02 first native forward changed")


def verify_steps(rows):
    n = len(rows)
    require(n in A0 and _stream(rows) == A0[n] and _optimizer_signature(rows) == U32[n],
            "R02 input or optimizer sequence does not match its historical source")
    for u,r in enumerate(rows, 1):
        _row(r, u)
    return dict(task=TASK, updates=n, images=sum(r["images"] for r in rows), native=A0[n],
                schedule=U32[n], positive_lr_steps=sum(r["lr"][0] > 0 for r in rows),
                first_lr=rows[0]["lr"], last_lr=rows[-1]["lr"], recipe=digest(specification()))


def _groups(adapter):
    groups = adapter.optimizer.param_groups
    require([g["param_group"] for g in groups] == list(GROUPS)
            and [g["weight_decay"] for g in groups] == list(DECAY)
            and all(g["betas"] == BETAS and g["eps"] == 1e-8 and g["initial_lr"] == LR0
                    and not g["amsgrad"] for g in groups)
            and adapter.scheduler.optimizer is adapter.optimizer and adapter.scheduler.base_lrs == [LR0]*3,
            "R02 optimizer group or scheduler drift")
    return groups


def _retune(adapter):
    # BaseTrainer creates both AdamW optimizers with the same groups and parameter order.
    # Keep the optimizer object and its pristine empty state. The linear epoch factor is identical.
    scheduler = adapter.scheduler
    require(not adapter.optimizer.state and scheduler.last_epoch == -1
            and scheduler.base_lrs == [.01]*3 and scheduler.get_last_lr() == [.01]*3
            and all(g["betas"] == (.937, .999) and g["initial_lr"] == g["lr"] == .01
                    for g in adapter.optimizer.param_groups), "Expected T02 before optimizer retuning")
    for g in adapter.optimizer.param_groups:
        g.update(lr=LR0, initial_lr=LR0, betas=BETAS)
    scheduler.load_state_dict(dict(scheduler.state_dict(), base_lrs=[LR0]*3, _last_lr=[LR0]*3))
    _groups(adapter)
    require(scheduler.last_epoch == -1 and scheduler.get_last_lr() == [LR0]*3, "R02 E000 scheduler state")


def enter_epoch(adapter, epoch):
    from tools.pcss_phase5 import runtime as rt
    require(type(epoch) is int and 1 <= epoch <= EPOCHS and adapter.ema.updates == (epoch-1)*STEPS
            and adapter.scheduler.last_epoch == epoch-2, "R02 epoch entry")
    expected = rt.criterion_state(adapter.model, epoch-1)
    adapter.model.train()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        adapter.scheduler.step()
    groups = _groups(adapter)
    base = [_base(epoch-1)]*3
    require(adapter.scheduler.last_epoch == epoch-1 and adapter.scheduler.get_last_lr() == base
            and [g["lr"] for g in groups] == base, "R02 linear scheduler clock")
    return expected


def install(cfg):
    """Install once, before worker.binding(), in the authorized R02 worker or disposable probe."""
    from scripts.pcss_phase6b.engine import initialize, worker
    from tools.pcss_phase5 import runtime as rt

    _configure(cfg)
    pin = digest(cfg)
    if _INSTALLED:
        require(_INSTALLED["config"] == pin and initialize.initialize is _INSTALLED["create"]
                and rt.update is _INSTALLED["update"] and rt.point is point, "R02 adapter reuse")
        return cfg["p7_bridge"]
    require(rt.point is t02_point and rt.update.__module__ == "tools.pcss_phase5.runtime"
            and initialize.initialize.__module__ == "scripts.pcss_phase6b.engine.initialize",
            "One unmodified H200 worker required")
    factory, update_base, close_base = initialize.initialize, rt.update, worker.validate_journals

    def create(arm, config):
        require(arm == "j0" and digest(config) == pin, "R02 factory mismatch")
        adapter, identity = factory(arm, config)
        import torch
        from tools.pcss_v04.integration_cuda import optimizer_signature
        require(type(adapter.optimizer) is torch.optim.AdamW and adapter.ema.updates == 0
                and adapter.scaler.get_scale() == 1 and identity["initial_native_state_sha256"] ==
                identity["initial_model_state_sha256"] == T02_START
                and identity["native_adamw_signature_sha256"] == identity["adamw_signature_sha256"] == T02_ADAMW
                and identity["initial_projection_sha256"] is identity["initial_decoder_sha256"] is None,
                "T02 initialization changed")
        _retune(adapter)
        signature = digest(optimizer_signature(adapter.model, adapter.optimizer))
        require(signature == B02_ADAMW, "R02 group names or AdamW settings differ from B02")
        identity.update(adamw_signature_sha256=signature, native_adamw_signature_sha256=signature,
                        p7_bridge=specification())
        return adapter, identity

    def update(adapter, packet, arm, config, step, selected, **kwargs):
        require(arm == "j0" and digest(config) == pin and not any(selected), "R02 update identity")
        groups = _groups(adapter)
        row = update_base(adapter, packet, arm, config, step, selected, **kwargs)
        require([g["lr"] for g in groups] == row["lr"], "Applied learning rate differs")
        row.update(betas=list(groups[0]["betas"]), weight_decay=[g["weight_decay"] for g in groups], accumulate=1)
        _row(row, step)
        return row

    def closure(owned, policy, horizon, adapter_steps):
        require(policy["task"] == TASK and policy["arm"] == "j0" and digest(policy["config"]) == pin
                and policy["native_sha256"] == A0[4200] and policy["manifest"] == REPLAY[42][0]
                and policy["recipe_sha256"] == T02_RECIPE and policy["plan_sha"] is None
                and horizon in (5,200) and not adapter_steps, "R02 policy or replay mismatch")
        stats = close_base(owned, policy, horizon, adapter_steps)
        stats["bridge"] = verify_steps(worker.lines(owned/"steps.jsonl"))
        return stats

    _INSTALLED.update(config=pin, create=create, update=update)
    initialize.initialize = create
    rt.point, rt.enter_epoch, rt.update = point, enter_epoch, update
    worker.validate_journals = closure
    return cfg["p7_bridge"]


def _receipt(directory, pin=None):
    p = Path(directory).absolute()
    require(not {"test", "testing", "val"}.intersection(s.casefold() for s in p.parts)
            and p.resolve(strict=True) == p and p.name in ("input01", "j0"), "Unexpected receipt directory")
    def raw(name):
        f = p/name
        require(f.resolve(strict=True) == f and f.is_file(), "Noncanonical receipt")
        return f.read_bytes()
    from hashlib import sha256 as hash_bytes
    data = raw("DONE.json")
    done = json.loads(data)
    stamp = hash_bytes(data).hexdigest()
    require((pin is None or stamp == pin) and done["status"] == "TRAIN_COMPLETE"
            and done["seed"] == 42 and done["arm"] == "j0"
            and done["TEST"] == done["amp_skips"] == done["normal_slots"] == done["active"] == 0,
            "Unsealed or different J0 arm")
    policy = json.loads(raw("POLICY.json"))
    start, steps, epochs = [raw(n) for n in ("START.json", "steps.jsonl", "epochs.jsonl")]
    require(hash_bytes(start).hexdigest() == done["start_sha256"] and steps.endswith(b"\n")
            and hash_bytes(steps).hexdigest() == done["steps_sha256"] and epochs.endswith(b"\n")
            and hash_bytes(epochs).hexdigest() == done["epochs_sha256"]
            and digest(policy) == done["policy_sha256"], "Receipt hash mismatch")
    s = json.loads(start)
    cfg = policy["config"]
    require(s["evaluator_sha256"] == EVALUATOR and s["initial_native_state_sha256"] == T02_START
            and s["e0_checkpoint"]["role_state_sha256"] == dict(MASTER=T02_START, EMA=T02_START)
            and s["bindings"]["approval_sha256"] == done["policy_sha256"]
            and s["bindings"]["execution_id"] == policy["task"]
            and s["bindings"]["seed"] == cfg["seed"] == 42
            and s["bindings"]["arm_id"] == s["arm"] == policy["arm"] == "j0"
            and s["bindings"]["stage"] == s["stage"] == done["stage"]
            and s["bindings"]["plan_sha256"] is policy["plan"] is None
            and s["bindings"]["prediction_view"] == "one_to_many"
            and s["bindings"]["replay_summary_sha256"] == REPLAY[42][0]
            and s["adamw_group_parameter_tensors"] == dict(weight=154, bn=134, bias=154)
            and s["config_sha256"] == s["bindings"]["config_sha256"] == digest(cfg)
            and digest(_base_config(cfg)) == T02_CONFIG
            and policy["manifest"] == REPLAY[42][0] and policy["plan_sha"] is None
            and policy["recipe_sha256"] == T02_RECIPE and policy["native_sha256"] == A0[4200],
            "Initialization, T02 replay binding or evaluator changed")
    rows = [json.loads(line) for line in steps.splitlines()]
    period = [json.loads(line) for line in epochs.splitlines()]
    require(len(rows) == done["effective_updates"] == STEPS*len(period)
            and len(period) == {"smoke": 5, "formal": EPOCHS}[done["stage"]]
            and done["val_passes"] == 4*len(period)//5 and period[-1]["checkpoint"] == done["endpoint"]["checkpoint"],
            "Incomplete H200 or Smoke receipts")
    for e,r in enumerate(period, 1):
        require(r["epoch"] == e and r["step"] == e*STEPS and (e % 5 or
                (len(r["val"]) == 4 and r["checkpoint"]["criterion_state_sha256"] == digest(_criterion(e)))),
                "Unexpected evaluation or criterion clock")
    return stamp, done, s, policy, rows


def audit(path, done_sha=None):
    """Read only the five R02 receipt files, optionally binding DONE to the independent archive pin."""
    stamp, done, start, policy, rows = _receipt(path, done_sha)
    require(policy["task"] == policy["config"]["p7_task"] == TASK and start["recipe"] == "A0"
            and start["native_adamw_signature_sha256"] == start["adamw_signature_sha256"] == B02_ADAMW
            and start["p7_bridge"] == policy["config"]["p7_bridge"] == specification()
            and not start["supcon_weight"] and not start["pcss_weight"], "R02 receipt identity")
    report = verify_steps(rows)
    require(report == done["bridge"], "R02 worker and independent audit differ")
    return dict(status="PASS_R02_RECEIPTS", stage=done["stage"], done=stamp,
                independent_done_pin=bool(done_sha), **report)


def history(private):
    """Cross-check the two immutable historical arms without weights, images or predictions."""
    private = Path(private).absolute()
    require(private.parts[-2:] == ("exp18","pcss-phase7-20261215"), "Expected the private Phase 7 archive")
    t = _receipt(private.parent/"pcss-phase6-final-20261214/c02/input01", T02_DONE)
    b = _receipt(private/"B02/input01", B02_DONE)
    _, td, ts, tp, native = t
    _, bd, bs, bp, official = b
    actual = bs["u32"]
    require(tp["task"] == "T02" and bp["task"] == "B02" and len(native) == len(official) == 4200
            and td["stage"] == bd["stage"] == "formal" and ts["native_adamw_signature_sha256"] == T02_ADAMW
            and bs["native_adamw_signature_sha256"] == B02_ADAMW and actual["runtime"] == "8.4.117"
            and actual["effective_lr0"] == LR0 and actual["betas"] == list(BETAS)
            and actual["accumulate"] == 1 and actual["warmup_steps"] == WARMUP and actual["warmup_bias_lr"] == 0
            and actual["options"]["lrf"] == LR_END and actual["options"]["cos_lr"] is False
            and _stream(official) == bd["observed_native_sha256"] != A0[4200], "Historical recipe mismatch")
    for n in A0:
        require(_stream(native[:n]) == A0[n] and _optimizer_signature(official[:n]) == U32[n],
                "Historical source digest changed")
    for u,(r,q) in enumerate(zip(native, official, strict=True), 1):
        require(r["lr"] == t02_point(u)["lr"] and all(q[k] == v for k,v in point(u).items())
                and r["criterion"] == q["criterion"] == _criterion((u-1)//STEPS)
                and r["adamw_calls"] == q["adamw_calls"] == 1
                and r["ema_updates"] == q["ema_updates"] == u, "Historical clock mismatch")
    require(digest(native[0]["native_loss_parts"]) == T02_U1, "T02 first forward")
    return dict(status="PASS_R02_HISTORICAL_INPUTS", t02_native=A0[4200], u32_schedule=U32[4200],
                matched_lr_groups=3*len(official), matched_clocks=len(official), new_updates=0)


def self_check():
    ticks = [point(u) for u in range(1, 4201)]
    require(all(_optimizer_signature(ticks[:n]) == pin for n,pin in U32.items())
            and all(all(t[k] == t02_point(t["step"])[k] for k in ("images", "weight_decay", "accumulate"))
                    for t in ticks)
            and ticks[0]["lr"] == [0.]*3 and all(t["lr"][0] > 0 for t in ticks[1:])
            and sum(t["images"] for t in ticks) == 133600, "R02 schedule boundary")
    for bad in (0, 4201, True):
        try:
            point(bad)
        except ValueError:
            continue
        raise AssertionError("Accepted an invalid R02 clock")
    return dict(status="PASS_R02_SCHEDULE", ticks=len(ticks), schedule=U32[4200], new_updates=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--history", action="store_true")
    mode.add_argument("--input", type=Path)
    parser.add_argument("--done-sha")
    args = parser.parse_args()
    require(not args.done_sha or args.input, "A DONE pin requires a receipt directory")
    if args.history:
        report = history(os.environ.get("P7_ARCH", "E:/autodlwenjian/exp18/pcss-phase7-20261215"))
    elif args.input:
        report = audit(args.input, args.done_sha)
    else:
        report = self_check()
    print(json.dumps(report, sort_keys=True, allow_nan=False))
