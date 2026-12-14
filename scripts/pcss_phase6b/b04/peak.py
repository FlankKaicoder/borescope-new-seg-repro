"""One isolated E000 TRAIN stress probe on a real strict H200 packet. No parameter update."""
import argparse
import gc
import os
from pathlib import Path
import re
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .adapter import read_plan_epoch
from scripts.pcss_phase6b.replay_s.ledger import read_epoch, read_manifest


def boundary(root, source_pin, plan, plan_pin, step, expect_rois, expect_slots):
    require(type(step) is int and 1 <= step <= 4200 and (expect_rois is not None or expect_slots is not None),
            "Specify one observed full-run peak and its step")
    e, i = divmod(step-1,21)
    header = read_manifest(root,source_pin)
    row = read_epoch(root,source_pin,e)[i]
    rule = read_plan_epoch(plan,plan_pin,e)[i]
    k, n = len(rule["selected"]), row["b04"]["slots"]
    maxima = {field:max(epoch[field] for epoch in header["epochs"]) for field in ("peak_roi","peak_n")}
    require(rule["source_manifest_sha256"] == source_pin and rule["step"] == row["native"]["step"] == step
            and rule["b04_sha256"] == row["b04_sha256"] and k == len(row["b04"]["historical"])
            and k == sum(rule["classes"]) and 0 < n <= k
            and len({r[1] for r in row["b04"]["candidates"] if r[0] in rule["selected"]}) == n
            and all(header[key] == rule[key] for key in ("recipe","recipe_sha256","seed"))
            and (expect_rois is None or expect_rois == k == maxima["peak_roi"])
            and (expect_slots is None or expect_slots == n == maxima["peak_n"]),
            "Unbound plan, empty exposure or wrong peak")
    return dict(seed=header["seed"],recipe=header["recipe"],recipe_sha256=header["recipe_sha256"],
                epoch=e+1,step=step,rois=k,slots=n,classes=rule["classes"],images=row["native"]["images"],
                native_batch_sha256=row["native"]["augmented_tensors_sha256"],trace_sha256=row["trace_sha256"],
                selected_sha256=digest(rule["selected"]),review_sha256=rule["review_sha256"],
                plan_sha256=plan_pin,source_manifest_sha256=source_pin,**maxima)


def packet_at(feed, step):
    epoch = (step-1)//21
    chosen = None
    for j,(packet,selected) in enumerate(feed.epoch(epoch),1):
        require(packet["source_step"] == epoch*21+j, "Unordered strict supply")
        if packet["source_step"] == step:
            chosen = packet,selected
        del packet
    feed.assert_idle()
    require(j==21 and chosen is not None, "Incomplete target epoch")
    return chosen


def measure(adapter, cfg, pair, request):
    import torch
    from ultralytics.utils.tal import TaskAlignedAssigner
    from tools.exp18.checkpoint import _rng_for_safe_pickle, _restore_rng
    from tools.pcss_v04.train_model import require_decoder_grad_state
    from tools.pcss_phase5 import runtime as rt
    from scripts.pcss_phase6b.engine.worker import snapshot

    model = adapter.model
    packet, selected = pair
    step = request["step"]
    baseline = snapshot(adapter,0)
    require(not adapter.optimizer.state and not adapter.ema.updates and model.training
            and all(p.grad is None for p in model.parameters()), "Only a fresh E000 adapter")
    rng = _rng_for_safe_pickle(native=True)
    original = [(b,b.detach().cpu().clone()) for b in model.buffers()]
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg["amp_initial_scale"])
    previous = adapter.precision.evidence
    tal, calls = TaskAlignedAssigner._forward, []
    def gpu_only(self, scores, *args):
        require(scores.is_cuda and scores.shape[1]==8400, "TAL fallback or pyramid drift")
        calls.append([self.topk,self.topk2])
        return tal(self,scores,*args)
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        # Allocate stand-ins for exp_avg and exp_avg_sq without constructing or updating optimizer state.
        reserve = [torch.empty_like(p) for p in model.parameters() if p.requires_grad for _ in range(2)]
        reserve_bytes = sum(t.numel()*t.element_size() for t in reserve)
        torch.cuda.reset_peak_memory_stats()
        before_bn = rt.tracked_bn(model)
        batch,reg,aux,ids,classes,active,n = rt._batch(torch,packet,"pcss",selected,request["images"])
        require(active and request["rois"] == sum(classes) == sum(selected) and request["slots"] == n
                and request["classes"] == list(classes[:5])+[0]+list(classes[5:])
                and all(ids[key] == request[key] for key in ("native_batch_sha256","trace_sha256")),
                "Packet does not have the declared active same-source budget")
        with patch.object(TaskAlignedAssigner,"_forward",gpu_only), adapter.precision as precision:
            precision.begin_step(step)
            result,pcss,total,weights = rt._forward(torch,adapter,batch,reg,aux,"pcss",cfg,active,classes)
            precision.forward_receipt(expect_normal=True)
            scaler.scale(total).backward()
            precision.backward_receipt(scale=scaler.get_scale())
            scaler.unscale_(adapter.optimizer)
            require_decoder_grad_state(model,active=True)
            pre = rt._training_norms(torch,model)
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["clip_global_norm"],error_if_nonfinite=True)
            post = rt._training_norms(torch,model)
        require(sorted(calls) == [[7,1],[10,10]] and bool((rt.tracked_bn(model)-before_bn).eq(1).all())
                and result["n_bn_unchanged"] is True and not result["feature_n"].requires_grad
                and int(pcss["valid_instances"]) == request["rois"]
                and 0 < post["joint"] <= cfg["clip_global_norm"]+.001 and post["decoder"]>0,
                "BN, N graph, TAL, clipping or decoder contract")
        torch.cuda.synchronize()
        free,total_memory = torch.cuda.mem_get_info()
        return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),device_bytes=total_memory,
                    initial_allocated_bytes=start,final_free_bytes=free,moment_reserve_bytes=reserve_bytes,
                    actual_slots=n,actual_rois=int(pcss["valid_instances"]),tal=calls,
                    n_bn_unchanged=True,n_has_grad=False,preclip=pre,postclip=post,weights=weights,
                    criterion=rt.criterion_state(model,0),packet=ids,precision=precision.evidence)
    finally:
        adapter.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for b, saved in original:
                b.copy_(saved)
        adapter.precision.evidence = previous
        _restore_rng(rng)
        require(not adapter.optimizer.state and snapshot(adapter,0) == baseline
                and all(p.grad is None for p in model.parameters()), "Isolated state not restored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","plan","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--plan-sha", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--expect-rois", type=int)
    parser.add_argument("--expect-slots", type=int)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--prefix-sha")
    args = parser.parse_args()
    import fcntl
    from scripts.pcss_phase6b.engine.admission import BASE, safe_root
    from tools.pcss_v04.pilot_run import set_scratch
    for path in (args.root,args.plan,args.out,args.prefix):
        require(path is None or "test" not in str(path).lower(), "Protected path")
    require(args.out.parent==BASE and re.fullmatch("pcss_peak_[a-z0-9_]{1,23}",args.out.name)
            and args.out.resolve()==args.out and not args.out.exists(), "Fresh private probe directory")
    safe_root(args.root,args.manifest)
    safe_root(args.plan,args.plan_sha)
    request = boundary(args.root,args.manifest,args.plan,args.plan_sha,args.step,args.expect_rois,args.expect_slots)
    seed = request["seed"]
    require(os.environ["PYTHONHASHSEED"] == str(seed), "Seed mismatch")
    prefix = None
    require(bool(args.prefix)==bool(args.prefix_sha), "Unpinned prefix")
    if args.prefix:
        require(args.prefix.parent==BASE/"b05_distill_formal_01" and args.prefix.resolve(strict=True)==args.prefix
                and sha256(args.prefix)==args.prefix_sha, "Unknown prefix")
        prefix = dict(path=str(args.prefix),sha256=args.prefix_sha)
    with (BASE/"engine.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out = args.out
        out.mkdir()
        os.chdir(set_scratch(out)/"tmp")
        from tools.pcss_phase5.run import profile
        from scripts.pcss_phase6b.b02.isolation import train_io
        from scripts.pcss_phase6b.engine.initialize import initialize
        from scripts.pcss_phase6b.engine.prefetch import ReplayPool
        from scripts.pcss_phase6b.engine.worker import snapshot
        import torch
        import torchvision
        guard = train_io(out)
        with guard.scope():
            cfg = dict(profile(),seed=seed,decoder_seed=seed,recipe=request["recipe"],prefix=prefix)
            adapter, ident = initialize("pcss",cfg)
            baseline = snapshot(adapter,0)
            with ReplayPool(args.root,args.manifest,out/"in","pcss",plan=args.plan,plan_sha=args.plan_sha,
                            workers=1,last_epoch=request["epoch"],ram_mib=2048,timeout=420) as feed:
                pair = packet_at(feed,args.step)
            require(snapshot(adapter,0) == baseline, "Packet supply changed training state")
            details = measure(adapter,cfg,pair,request)
            require(not any(guard.train.events.values()) and snapshot(adapter,0) == baseline, "Probe scope")
            record = dict(status="PASS_L1_PEAK_ONLY",input=request,measurement=details,identity=ident,
                          probe_code_sha256=sha256(__file__),model_epoch=0,model_updates=0,optimizer_steps=0,
                          VAL=0,TEST=0,guard=guard.train.events,restored=True,formal_training_approved=False)
            write_json_exclusive(out/"PEAK.json",record)
            print(record["status"],args.step,details["peak_allocated_bytes"],details["peak_reserved_bytes"])


if __name__ == "__main__":
    main()
