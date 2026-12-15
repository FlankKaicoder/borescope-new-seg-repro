"""Compose a Phase 7 initialization with the pinned Phase 6 A0 supply and Phase 5 model factory."""
import os
from pathlib import Path
from unittest.mock import patch

from tools.exp18.common import require,sha256
from scripts.pcss_phase6b.engine import initialize as init6
from scripts.pcss_phase7.stages import stream
from .supervise import BASE,PIN,PLAN


def check_lease():
    lease=Path(os.environ["P7_LEASE"])
    require(lease.parent==BASE and lease.resolve(strict=True)==lease and not (lease/"END.json").exists() and
            sha256(lease/"BEGIN.json")==os.environ["P7_TOKEN"] and sha256(PLAN)==PIN,"Missing active GPU lease")


def install(cfg):
    check_lease()
    stream.install()
    if cfg["p7_task"]=="B01":
        from scripts.pcss_phase7.baselines.hp80 import apply
        original=init6._build

        def build(arm,config,transfer):
            model,rng=original(arm,config,transfer)
            require(arm=="j0" and config["recipe"]=="A0" and transfer,"HP80 requires B05/A0 J0")
            transfer["hp80"]=apply(model,config["coco_path"],seed=config["seed"])
            return model,rng

        init6._build=build
    elif cfg["p7_task"].startswith("S"):
        from scripts.pcss_phase7.stages import finetune
        finetune.install(cfg)
    else:
        require(cfg["p7_task"]=="B02","Unimplemented model")
