"""Two matched F50 pairs from U32 MASTER. Separate process, original S calibration, no new fit."""
from pathlib import Path
from copy import deepcopy

from tools.exp18.common import digest, require, sha256
from ..stages import finetune as ft, checks, state
from ..stages.inputs import BASE
from .slots import EVIDENCE, SLOTS

NAMES = ("F01","F02","F03","F04")
CAL = 1.1145641293988857
PARENTS = {42: ("B02",170),142: ("R01",175)}
DATA = Path("/root/autodl-tmp/p7_r01_20261215")
GATE = "496d535d941524d667afada41103366c0ed91310ac106211b463cc270e1b820c"
ORIGINAL_GATE = ft.config_gate
ORIGINAL_PATH = state.check_path
ORIGINAL_POINT = ft.point


def key(seed):
    task, epoch = PARENTS[seed]
    return f"{task}/E{epoch:03d}.pt"


def location(seed):
    parent = BASE/"B02" if seed == 42 else DATA
    return parent/"formal/j0/checkpoints"/key(seed).split("/")[1]


def path_check(path, pin):
    p = Path(path)
    if p == location(142):
        require(pin == state.CHECKPOINTS[key(142)] and p.resolve(strict=True) == p
                and p.is_file() and sha256(p) == pin, "R01 external volume input changed")
        return p
    require(p in (BASE/"S_GATE.json",location(42)), "Unexpected F50 input")
    return ORIGINAL_PATH(p,pin)


def clock_context():
    """Called only inside a new F worker or F receipt verifier, never the original S evaluator."""
    arms = {t:(SLOTS[t]["seed"],SLOTS[t]["arm"]) for t in NAMES}
    ft.SEEDS = checks.SEEDS = PARENTS
    ft.SLOTS = checks.SLOTS = arms
    ft.key_for = key
    state.ARMS = {task:"j0" for task,epoch in PARENTS.values()}
    starts = EVIDENCE["F01"]["starts"]
    ft.CHECKPOINTS = state.CHECKPOINTS = {key(seed):starts[str(seed)]["sha256"] for seed in PARENTS}
    ft.check_path = state.check_path = path_check
    ft.point = checks.point = point


def point(step, epochs=200):
    return dict(ORIGINAL_POINT(step,epochs), betas=[.9,.999])


def gate(cfg):
    seed = cfg["seed"]
    stage = cfg["p7_stage"]
    require(stage["sha256"] == GATE and Path(stage["checkpoint"]) == location(seed)
            and Path(stage["gate"]) == BASE/"S_GATE.json", "Wrong parent checkpoint or calibration")
    # Verify the original A02 record in its own T02/T06 domain. Only reuse the scalar
    # and the seed-specific, untouched projection initialization. Never edit the record.
    original = ORIGINAL_GATE(cfg)
    require(original["lambda"] == CAL, "Original calibration changed")
    decision = deepcopy(original)
    source = EVIDENCE[cfg["p7_task"]]["starts"][str(seed)]
    require(source["parent"] == key(seed) and source["step"] == PARENTS[seed][1]*21, "Parent identity")
    entry = decision["starts"][str(seed)]
    entry["source"] = dict(source,new_tensors=entry["source"]["new_tensors"])
    return decision


def install(cfg):
    from scripts.pcss_phase6b.engine import initialize as ctor
    from tools.pcss_v04.integration_cuda import optimizer_signature
    require(cfg["p7_task"] in NAMES and not ft._ORIGINAL, "One F arm per worker")
    clock_context()
    ft.config_gate = gate
    original = ctor.initialize

    def build(arm, config):
        adapter, ident = original(arm,config)
        for group in adapter.optimizer.param_groups:
            require(group["betas"] == (.937,.999) and group["initial_lr"] == group["lr"] == .01,
                    "Unexpected native factory")
            group["betas"] = (.9,.999)
        signature = optimizer_signature(adapter.model,adapter.optimizer)
        native = [dict(g,params=[k for k in g["params"] if k.startswith("model.")]) for g in signature]
        ident.update(native_adamw_signature_sha256=digest(native),adamw_signature_sha256=digest(signature))
        return adapter,ident

    ctor.initialize = build
    ft.install(cfg)


def selfcheck():
    clock_context()
    for task in NAMES:
        seed,arm = ft.SLOTS[task]
        for u in range(1,1051):
            tick = ft.clocks(seed,arm,u,CAL)
            require(tick["native"] == PARENTS[seed][1]*21+u and tick["ema"] == u
                    and tick["aux"] == (CAL*min(1.,u/105) if arm=="j1" else 0.)
                    and point(u)["betas"] == [.9,.999] and checks.rate_matches(point(u)["lr"],u),
                    "F clock drift")
        require(checks.gains(seed,0)["o2m"] > .1 and checks.gains(seed,50)["o2m"] == .1,"E2E gains")
    print("PASS_F50_CLOCKS",4*1050)


if __name__ == "__main__":
    selfcheck()
