"""Compose a Phase 7 initialization with the pinned Phase 6 A0 supply and Phase 5 model factory."""
import os
from pathlib import Path
import json

from tools.exp18.common import require,sha256
from scripts.pcss_phase6b.engine import initialize as init6
from scripts.pcss_phase7.stages import stream
from .supervise import BASE,PIN,PLAN


def check_lease():
    lease=Path(os.environ["P7_LEASE"])
    require(lease.parent==BASE and lease.resolve(strict=True)==lease and not (lease/"END.json").exists() and
            sha256(lease/"BEGIN.json")==os.environ["P7_TOKEN"] and sha256(PLAN)==PIN,"Missing active GPU lease")


def configure(task,cfg):
    from scripts.pcss_phase7.stages.inputs import key_for
    from scripts.pcss_phase7.replication.slots import X,SLOTS
    spec=(X|SLOTS)[task]
    seed=spec["seed"]
    cfg.update(seed=seed,decoder_seed=seed,p7_task=task)
    if task.startswith("F"):
        from scripts.pcss_phase7.replication.new_stage import location
        gate=BASE/"S_GATE.json"
        cfg["p7_stage"]=dict(gate=str(gate),sha256=sha256(gate),checkpoint=str(location(seed)))
    if task.startswith("S"):
        gate=BASE/"S_GATE.json"
        cfg["p7_stage"]=dict(gate=str(gate),sha256=sha256(gate),checkpoint=str(BASE/"a02_states"/key_for(seed)))
    if task in ("D01","D03"):
        gate=BASE/("D01_REVIEW.json" if task=="D01" else "D03_GATE.json")
        stage=dict(gate=str(gate),sha256=sha256(gate),qual=str(BASE/"a03_input"/"QUALIFICATION.json"))
        if task=="D03":
            support=BASE/"a03_q2_01"/"SUPPORT.json"
            stage.update(support=str(support),support_sha=sha256(support))
        cfg["p7_stage"]=stage
    if task in ("B03","B04"):
        cfg["prefix"]=None
    return cfg


def install(cfg):
    check_lease()
    stream.install()
    if cfg["p7_task"]=="R01":
        from scripts.pcss_phase7.replication import official
        official.install(cfg)
    elif cfg["p7_task"]=="R02":
        from scripts.pcss_phase7.replication import bridge
        bridge.install(cfg)
    elif cfg["p7_task"]=="B01":
        from scripts.pcss_phase7.baselines.hp80 import apply
        original=init6._build

        def build(arm,config,transfer):
            model,rng=original(arm,config,transfer)
            require(arm=="j0" and config["recipe"]=="A0" and transfer,"HP80 requires B05/A0 J0")
            transfer["hp80"]=apply(model,config["coco_path"],seed=config["seed"])
            return model,rng

        init6._build=build
    elif cfg["p7_task"] in ("D01","D03"):
        from scripts.pcss_phase7.paired.install import install as paired_install
        paired_install(cfg)
    elif cfg["p7_task"]=="B03":
        from scripts.pcss_phase7.kd import prefix
        prefix.install(cfg)
    elif cfg["p7_task"] in ("D02A","D02N","R03","R04"):
        from tools.exp18.common import digest
        from scripts.pcss_phase7.d02.transfer import install as transplant
        upstream={"R03":"D02AP","R04":"D02NP"}.get(cfg["p7_task"],cfg["p7_task"]+"P")
        folder=BASE/upstream
        export=folder/"formal"/"prefix_final.pt"
        done=json.loads((export.parent/"DONE.json").read_bytes())
        claim=json.loads((folder/"CLAIM.json").read_bytes())
        require(claim["task"]==upstream and claim["policy_sha256"]==done["policy"] and claim["budget"]==PIN
                and sha256(export)==done["prefix"] and done["formal_updates"]==2000,"Unbound upstream")
        cfg["p7_transfer"]=dict(source=upstream,sha256=done["prefix"],done=sha256(export.parent/"DONE.json"))
        identity=digest(cfg)
        original=init6._build

        def build(arm,config,transfer):
            require(arm=="j0" and identity==digest(config),"Prefix policy changed")
            model,rng=original(arm,config,transfer)
            transfer["d02"]=transplant(model,export,done["prefix"],upstream)
            return model,rng

        init6._build=build
    elif cfg["p7_task"].startswith("F"):
        from scripts.pcss_phase7.replication import new_stage
        new_stage.install(cfg)
    elif cfg["p7_task"].startswith("S"):
        from scripts.pcss_phase7.stages import finetune
        finetune.install(cfg)
    elif cfg["p7_task"] in ("B04","B05"):
        from scripts.pcss_phase7 import architectures
        architectures.install(cfg)
    else:
        require(cfg["p7_task"]=="B02","Unimplemented model")
