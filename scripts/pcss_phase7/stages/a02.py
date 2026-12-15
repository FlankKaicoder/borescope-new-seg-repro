"""P7 A02. TRAIN-only frozen checkpoint gradients. No VAL or live training updates."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import time

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .inputs import ARMS, BASE, CHECKPOINTS, PACKETS, P6, PREFIX, REPLAY, key_for, state_keys
from .state import check_path, transfer

COMMON = (378, 932, 2060)
STRESS = (21, 355, 2129)
SEED142 = (26, 67, 901, 1157)
EARLY = (5, 50)
LATE = (100, 175)


def program(seed, mode):
    """Predeclared order of physical states, local clock experiments and replay IDs."""
    rows = []
    for key in state_keys(mode, seed):
        task, name = key.split("/")
        epoch = int(name[1:4])
        if key == key_for(seed):
            for phase in ("scale_start", "scale_end"):
                rows.append((key, "j1", phase, COMMON+STRESS if seed == 42 else SEED142))
            continue
        if task=="T04" and epoch==40:
            rows.append((key,"pcss","mid_fresh",COMMON))
            continue
        ids = SEED142 if seed==142 else COMMON
        if seed==42 and task in ("H2","T05") and epoch in (5,175):
            ids += STRESS
        rows.append((key, ARMS[task], "history", ids))
        if task=="T04" and epoch==5:
            rows.append((key,"pcss","early_fresh",COMMON))
    return rows


def read_packets(seed, steps, output):
    from . import stream
    from scripts.pcss_phase6b.replay_s.stream import ReplayStream
    stream.install()
    manifest, plan_sha = REPLAY[seed]
    feed = ReplayStream(P6/f"rs_a0_{seed}_merged01",manifest,output,"pcss",
                        plan=P6/f"rs_plan_a0_{seed}_01",plan_sha=plan_sha)
    retained = {}
    with feed:
        for e in sorted({(s-1)//21 for s in steps}):
            last = max(s for s in steps if (s-1)//21 == e)
            iterator = feed.epoch(e)
            try:
                for packet, _ in iterator:
                    step = packet["source_step"]
                    if step in steps:
                        source = packet["evidence"]
                        pin = digest([source[k] for k in ("native_batch_sha256","replay_trace_sha256",
                                                          "normal_replay_sha256","target_bytes_sha256")])
                        require(pin == PACKETS[step] and step not in retained, "P6 real TRAIN packet mismatch")
                        retained[step] = packet
                    if step == last:
                        break
            finally:
                iterator.close()
    require(set(retained) == set(steps), "Incomplete A02 TRAIN packet set")
    return retained


def execute(args, scope):
    from tools.pcss_v04.pilot_run import set_scratch
    out = args.out
    out.mkdir(exist_ok=False)
    os.chdir(set_scratch(out)/"tmp")
    from tools.pcss_phase5.run import profile, source_sha256
    from scripts.pcss_phase6b.b02.isolation import train_io
    from scripts.pcss_phase6b.engine.initialize import initialize
    from .gradients import measure
    import torch
    import torchvision
    from ultralytics.utils.tal import TaskAlignedAssigner
    from unittest.mock import patch

    start = time.monotonic()
    seed = args.seed
    jobs = program(seed,args.mode)
    packets = sorted({u for _,_,_,ids in jobs for u in ids})
    base = profile()
    require(not base["test_authorized"] and base["supcon"] == 8, "Unexpected source profile")
    code = {k:sha256(Path(__file__).with_name(k+".py")) for k in ("a02","gradients","state","inputs","stream")}
    record = dict(schema="P7_A02_V1", seed=seed, mode=args.mode, spec=args.sha, program=digest(jobs),
                  code=code,p5=source_sha256(),packets={str(u):PACKETS[u] for u in packets},scope=scope)
    write_json_exclusive(out/"START.json",record)
    guard = train_io(out)
    tal = TaskAlignedAssigner._forward

    def gpu_only(this, scores, *rest):
        require(scores.is_cuda,"TAL CPU fallback")
        return tal(this, scores, *rest)

    count = 0
    with guard.scope(), patch.object(TaskAlignedAssigner,"_forward",gpu_only), (out/"probes.jsonl").open("xb") as journal:
        saved = read_packets(seed,packets,out/"in")
        print("TRAIN_PACKETS",seed,packets,flush=True)
        for key,arm,phase,ids in jobs:
            cfg = dict(base,seed=seed,decoder_seed=seed,recipe="A0",prefix=None if key.startswith("H") else PREFIX)
            adapter,init = initialize(arm,cfg)
            source = transfer(adapter,args.spec.parent/key,key,inherit_scaler=True)
            if phase=="scale_end":
                clock = adapter.model.criterion
                clock.updates = 199
                clock.o2m,clock.o2o = .1,.9
            rate = {"scale_start":1e-4, "scale_end":5e-5}.get(phase,source["prior_lr"][0])
            for u in ids:
                result = measure(adapter,cfg,saved[u],arm,rate=rate,phase=phase,
                                 use_classes=(u==2060 and phase=="history" and arm=="pcss"))
                row = dict(**result,seed=seed,source=source,arm=arm,projection=init["initial_projection_sha256"],
                           decoder=init["initial_decoder_sha256"],packet=PACKETS[u])
                journal.write(json.dumps(row,sort_keys=True,allow_nan=False,separators=(",",":")).encode()+b"\n")
                journal.flush()
                os.fsync(journal.fileno())
                count += 1
                print("PROBE",count,seed,key,phase,u,result["peak_allocated"],flush=True)
            del adapter
            gc.collect()
            torch.cuda.empty_cache()
    require(not any(guard.train.events.values()) and count == sum(len(ids) for *_,ids in jobs), "A02 scope")
    record.update(status="PASS_A02_PROBES",runs=count,formal_updates=0,VAL=0,TEST=0,
                  start_sha256=sha256(out/"START.json"),probes=sha256(out/"probes.jsonl"),
                  guard=guard.train.events,seconds=time.monotonic()-start)
    receipt = write_json_exclusive(out/"A02.json",record)
    print("PASS_A02_PROBES",receipt["sha256"],flush=True)


def main():
    import fcntl
    from scripts.pcss_phase7.engine.native import check_lease
    check_lease()
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec",required=True,type=Path)
    parser.add_argument("--sha",required=True)
    parser.add_argument("--seed",required=True,type=int,choices=(42,142))
    parser.add_argument("--mode",choices=("history","calibration","full"),default="full")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads(check_path(args.spec,args.sha).read_bytes())
    require(spec["scope"] in ("full",args.mode) and spec["states"] == {k:CHECKPOINTS[k] for k in state_keys(spec["scope"])},
            "Unverified A02 state roster")
    require(os.environ.get("PYTHONHASHSEED")==str(args.seed) and args.out.parent == BASE
            and args.out.resolve()==args.out and re.fullmatch("a02_[a-z0-9_]{1,28}",args.out.name)
            and not args.out.exists(), "Use a new private A02 directory and matching seed")
    with (BASE/"engine.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args,spec["scope"])


if __name__ == "__main__":
    main()
