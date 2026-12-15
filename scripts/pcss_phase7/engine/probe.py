"""One disposable full TRAIN update, no VAL, no saved weights, no formal slot."""
import argparse
import os
from pathlib import Path

from scripts.pcss_phase6b.b02.isolation import train_io
from scripts.pcss_phase6b.engine import initialize
from scripts.pcss_phase6b.engine.prefetch import ReplayPool
from scripts.pcss_phase6b.engine.worker import snapshot, row_identity
from scripts.pcss_phase7.stages.inputs import REPLAY,PREFIX,P6
from tools.exp18.common import require,write_json_exclusive
from tools.pcss_phase5 import runtime as rt
from tools.pcss_phase5.run import profile
from tools.pcss_v04 import pilot_run as io
from .native import install,BASE


def main():
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["B01"])
    p.add_argument("version",type=int,choices=range(1,100))
    args=p.parse_args()
    cfg=dict(profile(),recipe="A0",prefix=PREFIX,p7_task=args.task)
    install(cfg)
    root=BASE/args.task/f"l1_{args.version:02d}"
    require(root.resolve()==root,"P7 only")
    root.mkdir(parents=True)
    os.chdir(io.set_scratch(root)/"tmp")
    import torch
    import torchvision
    guard=train_io(root)
    arm="j0"
    with guard.scope():
        adapter,ident=initialize.initialize(arm,cfg)
        with ReplayPool(P6/"rs_a0_42_merged01",REPLAY[42][0],root/"in",arm,probe=False,workers=1) as replay:
            check=snapshot(adapter,0)
            packet,selected=replay.first_batch(0)
            require(snapshot(adapter,0)==check,"Supply side effects")
            rt.enter_epoch(adapter,1)
            row=rt.update(adapter,packet,arm,cfg,1,selected,progress={},smoke=True)
            require(row["step"]==row["adamw_calls"]==row["ema_updates"]==1 and row["amp_skips"]==0,"Step")
            del packet
        require(not any(guard.train.events.values()),"Guard events")
        doc=dict(status="PASS_L1",task=args.task,update=row_identity(row),identity=ident,TEST=0,VAL=0,
                 peak=row["peak_allocated_bytes"],reserved=row["peak_reserved_bytes"],post=snapshot(adapter,0))
        print("PASS",write_json_exclusive(root/"L1.json",doc)["sha256"],doc["peak"],flush=True)


if __name__=="__main__":
    main()
