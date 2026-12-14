"""Measure serialization with full-shaped synthetic AdamW moments, no updates or disk checkpoints."""
import argparse
from copy import deepcopy
import gc
import io
import os
from pathlib import Path
from tools.exp18.common import require, write_json_exclusive


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    require(out.parent.name=="p6final_20261214" and out.name.startswith("b06_size")
            and out.resolve()==out and os.environ["CUDA_VISIBLE_DEVICES"]=="","Scope")
    out.mkdir()
    from tools.pcss_v04.pilot_run import set_scratch
    os.chdir(set_scratch(out)/"tmp")
    import torch
    from torch import nn
    from tools.pcss_phase5.run import profile
    from tools.pcss_v04.integration_cuda import optimizer_for
    from tools.exp18.checkpoint import _rng_for_safe_pickle, optimizer_names, backend_state
    from .variants import build
    torch.set_num_threads(1)
    cfg = profile()
    rows = []
    for name in ("native","dense","small","p2"):
        graph, _ = build(name,cfg,out.parent/"model_inputs01/yolo26s-seg.pt")
        c = 128 if name=="small" else 64
        for arm in ("j0","j1","pcss"):
            if arm=="j1":
                graph.region_projection = nn.Sequential(nn.Linear(c,128),nn.ReLU(),nn.Linear(128,128))
            if arm=="pcss":
                graph.pcss_decoder = nn.Sequential(nn.Conv2d(c,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,7,1))
            opt = optimizer_for(graph)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (1-e/200)*.99+.01)
            for g in opt.param_groups:
                for v in g["params"]:
                    if v.requires_grad:
                        opt.state[v] = dict(step=torch.tensor(0.),exp_avg=torch.zeros_like(v), exp_avg_sq=torch.zeros_like(v))
            master = graph.state_dict()
            case = dict(schema="SIZING_ONLY_NOT_RESUMABLE",state=master,ema=dict(state=deepcopy(master),updates=0,
                        head_active_updates=0),optimizer=opt.state_dict(),optimizer_names=optimizer_names(graph,opt),
                        scheduler=sched.state_dict(),model_config=graph.yaml,class_names=graph.names,
                        training_modes={k:m.training for k,m in graph.named_modules()},
                        ema_modes={k:False for k,m in graph.named_modules()},rng=_rng_for_safe_pickle(native=True),
                        backend=backend_state(),scaler=dict(scale=1.,growth_factor=2.,backoff_factor=.5,
                        growth_interval=2000,_growth_tracker=0))
            with io.BytesIO() as f:
                torch.save(case,f)
                size = f.tell()
                f.seek(0)
                recovered = torch.load(f, weights_only=True,map_location="cpu")
                require(len(recovered["optimizer"]["state"])==len(opt.state)>0,"Moment readback")
                del recovered
            rows.append(dict(name=name,arm=arm,bytes=size,moments=len(opt.state)))
            print(rows[-1],flush=True)
            del case,opt,sched
            gc.collect()
    write_json_exclusive(out/"SIZES.json",dict(rows=rows,optimizer_steps=0,synthetic_moments=True,
                         excludes="owner, receipts, bindings and criterion metadata",checkpoint_written=False))


if __name__=="__main__":
    main()
