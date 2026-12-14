"""Synthetic CPU wiring and postprocessing checks. No images, updates, or board access."""
import argparse
from collections import Counter
from copy import deepcopy
import gc
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.pcss_phase5 import export as old


def select(graph, view):
    require(not graph.training and view == old.DENSE, "Dense inference only")
    graph.end2end = False
    graph.set_head_attr(max_det=300, agnostic_nms=False)
    require(not graph.end2end and not graph.model[-1].end2end, "Wrong head")
    return graph


def postprocess(raw):
    """Cost of scanning each grid under the same fixed set of synthetic high-score positions."""
    import torch
    from ultralytics.utils import nms, ops
    pred, proto = raw
    pred = pred.clone()
    pred[:,4:11].zero_()
    for i in range(96):
        pred[0,:4,i] = torch.tensor([32+48*(i%12),40+64*(i//12),36,36])
        pred[0,4+i%7,i] = .99-.002*i
    results = []
    for _ in range(7):
        source = pred.clone()
        start = perf_counter()
        det, = nms.non_max_suppression(source, .25, .70, nc=7, max_det=300, multi_label=True, agnostic=False)
        middle = perf_counter()
        masks = ops.process_mask(proto[0], det[:,6:], det[:,:4], (640,640))
        end = perf_counter()
        require(len(det)==len(masks)==96, "Synthetic foreground mismatch")
        results.append([(middle-start)*1000,(end-middle)*1000])
    return dict(n=96, nms_ms=median(t[0] for t in results[2:]), mask_ms=median(t[1] for t in results[2:]),
                mask_shape=list(masks.shape), repeats=5)


def export(out, name, config, sample):
    import torch
    import onnx
    from .variants import build
    graph, _ = build(name,config,out.parent/"model_inputs01/yolo26s-seg.pt")
    graph = select(graph.eval().float().requires_grad_(False), old.DENSE)
    clone = deepcopy(graph).fuse(verbose=False)
    head = clone.model[-1]
    head.export, head.format, head.dynamic = True, "onnx", False
    file = out/(name+".onnx")
    require(not file.exists(), "Exclusive graph")
    with torch.inference_mode():
        inp = torch.from_numpy(sample)
        raw = clone(inp)
        require(len(raw)==2 and raw[0].shape[1]==43, "Dense segmentation")
        post = postprocess(raw)
        torch.onnx.export(clone, inp, str(file), dynamo=False, opset_version=17, do_constant_folding=True,
                          input_names=["images"],output_names=["output0","output1"])
    m = onnx.load(file)
    for key,value in (("task","segment"),("end2end","False"),("variant",name)):
        item = m.metadata_props.add()
        item.key,item.value = key,value
    onnx.save(m,file)
    operators = dict(Counter(v.op_type for v in m.graph.node))
    require(not any("one2one" in t.name for t in m.graph.initializer), "Unused head in ONNX")
    require(not any(k in operators for k in ("NonMaxSuppression","RoiAlign")), "Postprocessing or aux exported")
    shapes = ((1,43,34000 if name=="p2" else 8400),(1,32,160,160))
    with patch.dict(old.OUTPUT_SHAPES,{old.DENSE:shapes}),patch.object(old,"select_prediction_view",select):
        layout = old.validate_onnx(file,old.DENSE)
        report = old.parity(graph,file,old.DENSE,sample,atol=.001,rtol=.001)
    row = dict(variant=name,status="PASS" if report["tensor_parity"] else "HOLD_PARITY",
               sha256=sha256(file),bytes=file.stat().st_size,layout=layout,
               postprocess=post,operators=operators,comparison=report)
    write_json_exclusive(out/(name+".json"),row)
    print(name,row["status"],post,flush=True)
    return row["status"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    require(out.resolve()==out and out.parent.name=="p6final_20261214" and out.name.startswith("b06_export")
            and os.environ["CUDA_VISIBLE_DEVICES"]=="", "CPU-only scope")
    out.mkdir()
    from tools.pcss_v04.pilot_run import set_scratch
    os.chdir(set_scratch(out)/"tmp")
    from tools.pcss_phase5.run import profile
    import torch
    torch.set_num_threads(2)
    env = old.require_export_environment()
    require(env["onnx"]=="1.18.0" and env["onnxruntime"]=="1.22.1", "Previous isolated toolchain")
    sample, identity = old._inputs(None)
    statuses = {}
    config = profile()
    for name in ("native","dense","small","p2"):
        statuses[name] = export(out,name,config,sample)
        gc.collect()
    require(not torch.cuda.is_initialized(),"Unexpected CUDA")
    write_json_exclusive(out/"SUMMARY.json",dict(versions=env,sample=identity,statuses=statuses,
                         threads=2,opset=17,device="CPU",board=False,training=False))


if __name__=="__main__":
    main()
