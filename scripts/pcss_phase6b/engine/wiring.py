"""E1/U1 isolated L1 integration only. No checkpoint promotion, validation, or candidate selection."""
import argparse
import os
from pathlib import Path
from tools.exp18.common import require, write_json_exclusive
from tools.pcss_v04 import pilot_run as io
from tools.pcss_phase5.run import profile
from tools.pcss_phase5 import runtime
from .worker import snapshot, row_identity
from .prefetch import ReplayPool


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",required=True)
    p.add_argument("--arm",choices=("j0","j1","pcss"),required=True)
    args=p.parse_args()
    from scripts.pcss_phase6b.replay_s.produce import BASE
    require(args.out.parent==BASE and args.out.resolve()==args.out and args.out.name.startswith("b06_u1")
            and args.root==BASE/"rs_s_42_01", "Scope")
    root=args.out/args.arm
    root.mkdir(parents=True)
    owner=root/"run/s01"
    owner.mkdir(parents=True)
    os.chdir(io.set_scratch(owner)/"tmp")
    import torch
    import torchvision
    from scripts.pcss_phase6b.b02.isolation import train_io
    from .initialize import initialize
    guard=train_io(root)
    with guard.scope():
        cfg=dict(profile(),recipe="S",prefix=None)
        adapter,info=initialize(args.arm,cfg)
        with ReplayPool(args.root,args.manifest,owner/"in",args.arm,probe=True,workers=1) as replay:
            check=snapshot(adapter,0)
            packet,selected=replay.first_batch(0)
            require(snapshot(adapter,0)==check,"Supply changed model, clocks or RNG")
            runtime.enter_epoch(adapter,1)
            row=runtime.update(adapter,packet,args.arm,cfg,1,selected,progress={},smoke=True)
            require(row["step"]==row["ema_updates"]==1 and not row["amp_skips"],"Clock")
            print("step",row["step"],row["peak_allocated_bytes"])
            del packet
        require(not any(guard.train.events.values()),"Scope events")
        write_json_exclusive(root/"WIRING.json",dict(status="PASS",arm=args.arm,update=row_identity(row),
                             identity=info,post=snapshot(adapter,0),VAL=0,TEST=0))
        print("PASS",args.arm)


if __name__=="__main__":
    main()
