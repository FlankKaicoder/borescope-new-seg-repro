"""Separate process per candidate. No optimizer steps, no validation, only pinned TRAIN fixtures."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import gc
import hashlib
import resource
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

from tools.exp18.common import require, sha256, write_json_exclusive
from scripts.pcss_phase6b.b02.isolation import train_io, load

EXTRA = "cedea0bb8d41e3f09bf0cc9a4e63536d0fe90b88148bdaef44bfe510d6184ec4"


def benchmark(model, reference):
    import torch
    from ultralytics.utils.torch_utils import get_flops
    graph = deepcopy(model).eval()
    graph.end2end = False
    graph.set_head_attr(max_det=300, agnostic_nms=False)
    with torch.no_grad():
        graph = graph.cuda()
        im = torch.linspace(0,1,3*640*640,device="cuda").view(1,3,640,640)
        (a,p),_ = graph(im)
        require(a.shape[1]==43 and p.shape==(1,32,160,160),"Prototype alignment")
        if reference is not None:
            reference.end2end = False
            (b,q),_ = reference.cuda().eval()(im)
            require(torch.equal(a,b) and torch.equal(p,q), "Initial dense equivalence")
        graph.fuse(verbose=False)
        fused = graph(im)[0]
        times = []
        for j in range(14):
            t = time.monotonic()
            graph(im)
            torch.cuda.synchronize()
            if j >= 4:
                times.append((time.monotonic()-t)*1000)
        params = sum(t.numel() for t in graph.parameters())
        flops = get_flops(graph,640)
        return dict(train_native_params=sum(t.numel() for t in model.parameters()), fused_params=params,
                    fused_gflops=flops, output_shape=list(a.shape), proto_shape=list(p.shape),
                    output_fp32_bytes=(a.numel()+p.numel())*4, stride=model.stride.tolist(),
                    network_only_ms=statistics.median(times), initial_dense_parity=reference is not None,
                    fused_abs_max=float((a-fused[0]).abs().max()))


def run_step(model, arm, packet, channels, weights, step, offload):
    import torch
    from ultralytics.utils.tal import TaskAlignedAssigner
    from tools.exp15 import regions
    from tools.pcss_phase5 import model as old, runtime

    batch, reg, aux, identity, classes, active, n = runtime._batch(
        torch, packet, arm, packet["selected_class_exposures"], packet["replay_evidence"]["native"]["images"])
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tal = []
    original = TaskAlignedAssigner._forward
    branch = {}

    def observe(self, scores, boxes, points, labels, gt, mask):
        require(scores.is_cuda, "TAL fell back to CPU")
        result = original(self,scores,boxes,points,labels,gt,mask)
        fg, indices = result[3:]
        widths = gt[...,2:]-gt[...,:2]
        small = (widths < 8).any(-1) & mask.squeeze(-1).bool()
        counts = torch.zeros_like(mask.squeeze(-1)).long()
        counts.scatter_add_(1,indices.long(),fg.long())
        tal.append(dict(topk=self.topk, gt=int(mask.sum()), positive=int(fg.sum()),
                        selected=int((counts>0).sum()), tiny_wh=int(small.sum()),
                        tiny_selected=int((counts[small]>0).sum()), tiny_positive=int(counts[small].sum()),
                        anchors=int(fg.shape[-1]), p2_positive=int(fg[:,:25600].sum()) if fg.shape[-1]>8400 else 0))
        return result

    def observe_native(graph, inputs):
        # Only autograd saved tensors in the native forward may move to host.
        # Loss, TAL, features, normals and gradients stay on their original devices.
        with ExitStack() as ctx:
            if offload:
                ctx.enter_context(torch.autograd.graph.save_on_cpu(pin_memory=True))
            pred = graph(inputs["img"])
        criterion = graph.criterion
        if graph.end2end:
            require(not any(v.requires_grad for v in pred["one2one"]["feats"]) and
                    not any(v.requires_grad for v in pred["one2one"]["proto"]),"Not detached")
            branch["dense"] = criterion.one2many.loss(pred["one2many"],inputs)[0].sum()
            branch["single"] = criterion.one2one.loss(pred["one2one"],inputs)[0].sum()
            loss = branch["dense"]*criterion.o2m + branch["single"]*criterion.o2o
        else:
            branch["dense"] = criterion(pred,inputs)[0].sum()
            loss = branch["dense"]
        return loss, {}

    start = time.monotonic()
    with ExitStack() as stack:
        stack.enter_context(patch.object(TaskAlignedAssigner,"_forward",observe))
        stack.enter_context(patch.object(old,"_native_forward",observe_native))
        stack.enter_context(patch.object(old,"PYRAMID_SHAPES",tuple((channels*2**i,80//2**i,80//2**i) for i in range(3))))
        stack.enter_context(patch.object(old,"PROTO_SHAPE",(channels,160,160)))
        stack.enter_context(patch.object(regions,"P3_CHANNELS",channels))
        with torch.autocast("cuda",dtype=torch.float16):
            result = old.forward_train(model,batch,reg,arm=arm,auxiliary=aux,class_weights=weights,output_size=(16,16))
            total = result["main"]
            if arm=="pcss":
                require(active and result["n_bn_unchanged"] and not result["feature_n"].requires_grad,"N gradient")
                branch["supcon8"] = result["supcon"]*8
                branch["pcss24"] = result["auxiliary"]["pcss"]["loss"]*24
                total = total+branch["pcss24"]
    require(torch.isfinite(total).item(),"Joint loss")
    evidence = {}
    if step==13:
        params = (model.model[16].cv2.conv.weight,model.model[-1].proto.cv2.conv.weight)
        for key, loss in branch.items():
            grads = torch.autograd.grad(loss,params,allow_unused=True,retain_graph=True)
            evidence[key] = [None if g is None else float(g.norm()) for g in grads]
        if model.end2end:
            require(evidence["single"]==[None,None],"One-to-one reached shared tensors")
    total.backward()
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True))
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if param.grad is not None:
            digest.update(name.encode())
            digest.update(param.grad.detach().cpu().contiguous().numpy().tobytes())
    return dict(offload=offload, postclip_sha256=digest.hexdigest(),
                maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                arm=arm,step=step,images=len(batch["img"]),normal=n,roi=sum(classes),
                native_sha256=identity["native_batch_sha256"], seconds=elapsed,
                grad_norm=grad, loss=float(total.detach()), shared_norm=evidence,
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                tal=tal)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--name",choices=("native","dense","small","p2"),required=True)
    parser.add_argument("--offload", action="store_true")
    args = parser.parse_args()
    out = args.out
    require(out.resolve()==out and out.parent.name=="p6final_20261214" and out.name.startswith("b06_"), "Run ID")
    out.mkdir()
    from tools.pcss_v04.pilot_run import set_scratch
    import os
    os.chdir(set_scratch(out) / "tmp")
    guard = train_io(out)
    audit = guard._audit
    def observed(event, values):
        try:
            audit(event, values)
        except PermissionError as exc:
            print("GUARD",event,str(exc), flush=True)
            raise
    guard._audit = observed
    from torch._functorch import config as functorch_config
    # Retained VJPs through the deterministic ROIAlign fallback need reusable buffers.
    with guard.scope(), functorch_config.patch(donated_buffer=False):
        from .variants import build, training
        import torch
        import torchvision
        from tools.pcss_phase5.run import profile
        from tools.pcss_phase5 import model as baseline
        from tools.pcss_v04.train_packets import _train_index
        from tools.pcss_v04.integration_cuda import weights_from_file
        from ultralytics.utils.loss import E2ELoss,v8SegmentationLoss
        torch.set_num_threads(2)
        torch.backends.cudnn.allow_tf32 = False
        config = profile()
        model, transfer = build(args.name,config,out.parent/"model_inputs01/yolo26s-seg.pt")
        reference,_ = baseline._build_model("j0",config)
        native_args = reference.args
        static = benchmark(model,reference if args.name in ("native","dense") else None)
        print("structure",static,flush=True)
        write_json_exclusive(out/"STRUCTURE.json",dict(**static,transfer=transfer))
        torch.backends.cudnn.allow_tf32 = True
        del reference
        gc.collect()
        torch.cuda.empty_cache()
        index = _train_index()
        extra = out.parent/"b02_extra03"
        require(sha256(extra/"EXTRA.json")==EXTRA, "Extra fixture changed")
        manifest = json.loads((extra/"EXTRA.json").read_bytes())
        weights = weights_from_file(Path(config["class_weights_path"]))
        observations = []
        for arm in ("j0","pcss"):
            trial = deepcopy(model)
            c = training(trial,native_args,arm)
            require(type(trial.criterion) is (v8SegmentationLoss if args.name=="dense" else E2ELoss),"Wrong objective")
            if trial.end2end:
                require(abs(trial.criterion.decay(199)-.1)<1e-8 and abs(trial.criterion.o2m-.8)<1e-8,"Clock")
            for step in (13,21,355,2129):
                packet = load(step,extra,manifest,index,arm)
                try:
                    row = run_step(trial,arm,packet,c,weights,step,args.offload)
                except torch.cuda.OutOfMemoryError:
                    row = dict(arm=arm,step=step,status="OOM",peak_allocated=torch.cuda.max_memory_allocated(),
                               peak_reserved=torch.cuda.max_memory_reserved())
                write_json_exclusive(out/f"{arm}_{step:04}.json",row)
                print(arm,step,row.get("status","PASS"),row["peak_allocated"],flush=True)
                observations.append(row)
                del packet
                if row.get("status")=="OOM":
                    break
            del trial
            gc.collect()
            torch.cuda.empty_cache()
        require(not any(guard.train.events.values()), "Access guard events")
        status = "HOLD_OOM" if any(r.get("status")=="OOM" for r in observations) else "PASS_L1"
        write_json_exclusive(out/"RESULT.json",dict(name=args.name,static=static,status=status,observations=observations,
                                                    events=guard.train.events,optimizer_steps=0))
        print(status,flush=True)


if __name__ == "__main__":
    main()
