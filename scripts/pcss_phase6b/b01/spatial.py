"""Frozen J2 L1 diagnostic. Select windows without ground truth and return to the base raster."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from scripts.pcss_phase6.evaluation.replay import plan
from tools.exp18.common import require, sha256, write_json_exclusive
from tools.exp18.formal_v2_outputs import frozen_val_labels
from tools.pcss_phase5 import paper_val as paper


def frame(h, w, side):
    scale = side / max(h, w)
    nh, nw = min(side, math.ceil(h*scale)), min(side, math.ceil(w*scale))
    return nw, nh, (side-nw)//2, (side-nh)//2


def infer(model, im, mode):
    import torch
    import cv2
    import numpy as np
    import torchvision
    from ultralytics.utils import nms, ops

    h, w = im.shape[:2]
    if mode == "whole960":
        windows, side = [(0, 0, w, h)], 960
    elif mode == "tile640":
        tw, th = math.ceil(.55*w), math.ceil(.55*h)
        windows = [(x, y, tw, th) for y in (0, h-th) for x in (0, w-tw)]
        side = 640
    else:
        raise ValueError(mode)
    crops, affine = [], []
    for x, y, tw, th in windows:
        nw, nh, l, t = frame(th, tw, side)
        img = np.full((side, side, 3), 114, dtype=np.uint8)
        img[t:t+nh, l:l+nw] = cv2.resize(im[y:y+th, x:x+tw], (nw, nh), interpolation=cv2.INTER_LINEAR)
        crops.append(img[:, :, ::-1])
        affine.append((nw/tw, nh/th, l, t))
    x = torch.from_numpy(np.stack(crops).transpose(0, 3, 1, 2).copy()).to("cuda").float().div_(255)
    (pred, proto), _ = model(x)
    outputs = nms.non_max_suppression(pred, .001, .7, nc=7, multi_label=True, max_det=300)
    # Convert every view to the exact image-letterbox coordinate system of the 640 capture.
    bw, bh, bl, bt = frame(h, w, 640)
    ys = (torch.arange(160, device=x.device) * 4. + 2. - bt) * h / bh
    xs = (torch.arange(160, device=x.device) * 4. + 2. - bl) * w / bw
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    all_det, all_masks, all_id = [], [], []
    for i, (out, (ox, oy, tw, th), (sx, sy, l, t)) in enumerate(zip(outputs, windows, affine, strict=True)):
        if not len(out):
            continue
        masks = ops.process_mask(proto[i], out[:, 6:], out[:, :4], (side, side))
        valid = (xx >= ox) & (xx < ox+tw) & (yy >= oy) & (yy < oy+th)
        u = (((xx - ox)*sx+l)/4).floor().long().clamp(0, side//4-1)
        v = (((yy - oy)*sy+t)/4).floor().long().clamp(0, side//4-1)
        mapped = masks[:, v, u].bool() & valid
        det = out[:, :6].clone()
        det[:, [0, 2]] = (((det[:, [0, 2]]-l) / sx).clamp(0, tw)+ox)*bw/w+bl
        det[:, [1, 3]] = (((det[:, [1, 3]]-t) / sy).clamp(0, th)+oy)*bh/h+bt
        all_masks.append(mapped)
        all_det.append(det)
        all_id.append(torch.full((len(det),), i, device=x.device))
    if all_det:
        det, masks, ids = map(torch.cat, (all_det, all_masks, all_id))
        # Whole-image detections have already undergone native NMS.
        keep = (torchvision.ops.batched_nms(det[:, :4], det[:, 4], det[:, 5].long(), .7)[:300]
                if len(windows) > 1 else torch.arange(len(det), device=x.device))
        det, masks, ids = (a[keep].cpu().numpy() for a in (det, masks, ids))
    else:
        det, masks, ids = np.empty((0, 6)), np.empty((0, 160, 160), dtype=np.uint8), np.empty(0, dtype=int)
    return dict(det=det, masks=np.packbits(masks, bitorder="little"), tile=ids, shape=np.array([h, w]),
                geometry=np.array([bw, bh, bl, bt]), windows=np.asarray(windows), affine=np.asarray(affine))


def main():
    import torch
    import torchvision
    import cv2
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out, arm = args.out.absolute(), args.prior / "formal/pcss"
    require(out.resolve() == out and not out.is_relative_to(args.prior) and out.parent.is_dir(), "Output scope")
    out.mkdir()
    paper.pilot_run.set_scratch(out)
    expected = plan()["pcss"]
    frozen, evaluator = paper.val_plan(args.prior / "source/configs/exp18/formal_h200/protocol.json")
    guard = paper.PaperIO(out, frozen, arm)
    cv2.setNumThreads(1)
    with guard.scope(), torch.inference_mode():
        from ultralytics.utils.torch_utils import init_seeds
        init_seeds(42, deterministic=True)
        ckpt, dense, _, sealed = paper.select_best(arm, args.prior / "FORMAL_EXIT_pcss.json",
                                                   paper.DENSE, evaluator, guard)
        require(ckpt["epoch"] == 200 and ckpt["sha256"] == expected["checkpoint_sha256"]
                and dense["sha256"] == expected["receipt_sha256"]
                and sealed["evaluation_sha256"] == expected["evaluation_sha256"], "J2 identity")
        graph, artifact, _ = paper.native_role(arm, ckpt, "MASTER")
        model = paper.select_prediction_view(graph.cuda(), paper.DENSE).fuse(verbose=False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with guard.val_reads():
            members = frozen_val_labels(frozen)
            require(len(members) == 154, "Incomplete frozen VAL roster")
            for mode in ("whole960", "tile640"):
                start = time.monotonic()
                results = {}
                torch.cuda.reset_peak_memory_stats()
                for i, path in enumerate(sorted(members)):
                    im = cv2.imread(path, cv2.IMREAD_COLOR)
                    require(im is not None, "Cannot decode frozen member")
                    result = infer(model, im, mode)
                    result["image_id"] = np.array(hashlib.sha256(Path(path).stem.encode()).hexdigest())
                    results.update({f"{i:03d}_" + k: v for k, v in result.items()})
                    if (i+1) % 30 == 0:
                        print(mode, i+1, flush=True)
                target = out / (mode + ".npz")
                with target.open("xb") as stream:
                    np.savez_compressed(stream, **results)
                info = dict(mode=mode, images=154, inputs=154 if mode == "whole960" else 616,
                            checkpoint=ckpt["sha256"], val_sha=sealed["binding"]["val_files_sha256"],
                            sha256=sha256(target), bytes=target.stat().st_size, elapsed_s=time.monotonic()-start,
                            peak_allocated=torch.cuda.max_memory_allocated(), source_sha=sha256(Path(__file__)))
                write_json_exclusive(target.with_suffix(".json"), info)
                print(json.dumps(info), flush=True)
        require(sha256(artifact) == ckpt["sha256"] and
                guard.cpu.events["blocked_TEST"] == guard.train.events["blocked_TEST"] == 0, "Scope")
        write_json_exclusive(out / "DONE.json", dict(status="PASS", images=154, inputs=770, TEST=0))


if __name__ == "__main__":
    main()
