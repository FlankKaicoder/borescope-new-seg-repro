"""Optional E000-only TRAIN wiring check. No optimizer updates, VAL, ONNX or formal admission."""
import argparse
from copy import deepcopy
import gc
import os
from pathlib import Path
import re
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.pcss_phase5 import runtime as rt
from .adapter import (ARCH, NATIVE_INIT, OBJECTIVE, ONE, dense_state, initialize, installed, select)


def compare(baseline, dense, a, b):
    import torch
    from tools.exp18.checkpoint import optimizer_names
    require(a["initial_model_state_sha256"] == b["reference_e0_sha256"]
            and all(a[key] == b[key] for key in ("seed", "recipe", "decoder_seed", "prefix", "coco_sha256",
                "post_native_cpu_rng_sha256", "initial_projection_sha256", "initial_decoder_sha256",
                "supcon_weight", "pcss_weight", "proto_fp32", "semantic_precision")), "Native E000 mismatch")
    names = optimizer_names(baseline.model,baseline.optimizer)
    active = optimizer_names(dense.model,dense.optimizer)
    require([[key for key in group if not key.startswith(ONE)] for group in names] == active,
            "Shared AdamW parameter ordering differs")
    sample = torch.linspace(0,1,3*640*640,device="cuda").view(1,3,640,640)
    results = {}
    with torch.no_grad():
        for role, native, reduced in (("MASTER",baseline.model,dense.model),
                                      ("EMA",baseline.ema.ema,dense.ema.ema)):
            shared, removed = dense_state(native.state_dict(),reduced.state_dict())
            require(all(torch.equal(shared[k],v) for k,v in reduced.state_dict().items()), "Role weights differ")
            reference = deepcopy(native).eval()
            reference.end2end = False
            reference.set_head_attr(max_det=300, agnostic_nms=False)
            single = select(deepcopy(reduced).eval(),"one_to_many")
            (detections, proto), _ = reference(sample)
            (head, basis), _ = single(sample)
            require(head.shape == (1,43,8400) and basis.shape == (1,32,160,160)
                    and torch.equal(head,detections) and torch.equal(basis,proto), "Dense E000 outputs differ")
            results[role] = dict(shared=len(shared), removed=len(removed), output_equal=True)
    return results, dict(reference_order=digest(names),retained_order=digest(active),
                         removed_parameters=sum(map(len,names))-sum(map(len,active)),
                         removed_keys=removed)


def parse():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--manifest", required=True)
    cli.add_argument("--arm", required=True, choices=("j0","j1","pcss"))
    cli.add_argument("--plan", type=Path)
    cli.add_argument("--plan-sha")
    cli.add_argument("--prefix", type=Path)
    cli.add_argument("--prefix-sha")
    return cli.parse_args()


def main():
    args = parse()
    import fcntl
    from scripts.pcss_phase6b.engine.admission import BASE, safe_root
    from scripts.pcss_phase6b.replay_s.ledger import read_manifest
    require(args.out.parent == BASE and re.fullmatch("dense_l1_[a-z0-9_]{1,16}",args.out.name)
            and args.out.resolve() == args.out and not args.out.exists() and "test" not in args.out.name,
            "Use a fresh isolated L1 destination")
    for path in (args.root, args.prefix, args.plan):
        require(not path or "test" not in str(path).lower(), "Protected input")
    safe_root(args.root,args.manifest)
    header = read_manifest(args.root,args.manifest,full=False)
    seed, arm = header["seed"], args.arm
    require(os.environ["PYTHONHASHSEED"] == str(seed) and header["epochs"][0]["epoch"] == 1
            and bool(args.plan) == bool(args.plan_sha) == (arm=="pcss"), "Replay identity or incomplete plan")
    if args.plan:
        safe_root(args.plan,args.plan_sha)
    prefix = None
    require(bool(args.prefix) == bool(args.prefix_sha), "Unpinned prefix")
    if args.prefix:
        require(args.prefix.parent == BASE/"b05_distill_formal_01" and args.prefix.resolve(strict=True)==args.prefix
                and sha256(args.prefix)==args.prefix_sha, "Unknown prefix")
        prefix = dict(path=str(args.prefix),sha256=args.prefix_sha)
    with (BASE/"engine.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args,arm,seed,header,prefix)


def run(args,arm,seed,header,prefix):
    from tools.pcss_v04.pilot_run import set_scratch
    root = args.out/arm
    root.mkdir(parents=True)
    os.chdir(set_scratch(root)/"tmp")
    import torch
    from ultralytics.utils.tal import TaskAlignedAssigner
    from scripts.pcss_phase6b.b02.isolation import train_io
    from scripts.pcss_phase6b.engine.worker import snapshot
    from scripts.pcss_phase6b.engine.prefetch import ReplayPool
    from tools.pcss_phase5.run import profile
    guard = train_io(root)
    tal = TaskAlignedAssigner._forward
    counts = []
    def gpu_only(self, scores, *values):
        require(scores.is_cuda and (self.topk,self.topk2) == (10,10), "Unexpected TAL execution")
        counts.append(int(scores.shape[1]))
        return tal(self,scores,*values)
    with guard.scope(), patch.object(TaskAlignedAssigner,"_forward",gpu_only):
        config = dict(profile(),seed=seed,decoder_seed=seed,recipe=header["recipe"],prefix=prefix)
        baseline, a = NATIVE_INIT(arm,config)
        cfg = dict(config, objective=OBJECTIVE)
        with installed():
            candidate, ident = initialize(arm,cfg)
            comparisons, mapping = compare(baseline,candidate,a,ident)
            del baseline
            gc.collect()
            torch.cuda.empty_cache()
            initial = snapshot(candidate,0)
            binding = dict(arm_id=arm,stage="L1_ONLY",seed=seed,architecture=ARCH,objective=OBJECTIVE,
                           config_sha256=digest(cfg),replay_summary_sha256=args.manifest,
                           plan_sha256=args.plan_sha,prediction_view="one_to_many")
            (root/"checkpoints").mkdir()
            saved = rt.checkpoint(root,candidate,binding,0,0)
            with ReplayPool(args.root,args.manifest,root/"in",arm,plan=args.plan,plan_sha=args.plan_sha,
                            workers=1,probe=True) as feed:
                # First, U13, final and (if applicable) first active batch. No batch is ranked.
                observations = []
                active = False
                require(snapshot(candidate,0) == initial, "Prefetch changed state")
                for step,(packet,selected) in enumerate(feed.epoch(0),1):
                    if step in (1,13,21) or (not active and any(selected)):
                        observations.append(rt.diagnose(candidate,packet,arm,cfg))
                        active = active or any(selected)
                        require(snapshot(candidate,0) == initial, "Diagnostic changed training state")
                    del packet
                require(step==21 and active==(arm=="pcss") and counts == [8400]*len(observations), "TAL population")
            del candidate
            gc.collect()
            torch.cuda.empty_cache()
            fresh, info = initialize(arm,cfg)
            require(info==ident, "Repeated dense construction differs")
            restored = rt.restore(root,fresh,binding,saved)
            require(restored["step"] == restored["epoch"] == 0 and snapshot(fresh,0) == initial,
                    "E000 restore changed optimizer, precision, RNG or role states")
            require(not any(guard.train.events.values()), "TRAIN scope violated")
            result = dict(status="PASS_L1_ZERO_UPDATE",seed=seed,recipe=header["recipe"],arm=arm,
                          objective=OBJECTIVE,initial=ident,dense_parity=comparisons,
                          native_manifest=args.manifest,plan_sha=args.plan_sha,optimizer_mapping=mapping,
                          native_adamw=a["native_adamw_signature_sha256"],dense_adamw=ident["native_adamw_signature_sha256"],
                          source_bundle=sha256(Path(__file__).resolve().parents[3]/"source.tgz"),
                          actual_TAL_anchors=counts,train_probes=observations,formal_training_approved=False,
                          E000=saved["sha256"],restored=True,optimizer_steps=0,VAL=0,TEST=0)
            pin=write_json_exclusive(root/"L1.json",result)["sha256"]
            print(result["status"],arm,seed,pin)


if __name__ == "__main__":
    main()
