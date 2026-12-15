"""B03P fixed TRAIN diagnostic. No trainable network or validation path."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import time

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .roster import roster, leave_one_out, CLASSES

ROSTER = "6d80d9e194a6ffa19a0ee6b3c5b72b0c7a4b237130457a83cc2c0d02035dc1a9"
CHECKS = (0, 8, 16, 24, 32, 40, 1, 33)
VIEWS = {"canvas560": 560, "canvas1120": 1120, "derived1120": 1120}


def derived_1120(s, coords):
    """Read only manifest-bound derived TRAIN RGB. Map physical points using both realized scales."""
    import cv2
    import numpy as np
    from scripts.pcss_phase6b.b05 import probe as ref
    raw = ref.checked(ref.DATA/s["native_image_relative"], s["a_sha256"])
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    w, h = s["source_size"]
    require(bgr.shape == (h, w, 3), "Unexpected derived TRAIN dimensions")
    scale = min(1120/w, 1120/h)
    rw, rh = round(w*scale), round(h*scale)
    x, y = round((1120-rw)/2-.1), round((1120-rh)/2-.1)
    frame = np.full((1120, 1120, 3), 114, dtype=np.uint8)
    frame[y:y+rh, x:x+rw] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                         (rw, rh), interpolation=cv2.INTER_LINEAR)
    w0, h0, x0, y0 = ref.letterbox(w, h)
    mapped = (coords-[x0, y0])*[rw/w0, rh/h0]+[x, y]
    return frame, mapped.astype(np.float32)


def sample(row, s, view):
    import numpy as np
    from scripts.pcss_phase6b.b05 import probe as ref
    require(str(s["source_id"]) == row["image"] and s["group_id"] == row["group"], "TRAIN sample identity")
    labels, xy, truth, valid = [], [], [], []
    ref.geometry(s, labels, xy, truth, valid)
    j = row["ordinal"]
    require(all(labels[j][k] == row[k] for k in ("cls", "group", "ordinal", "fg", "bg", "band")),
            "Probe coverage changed")
    if view == "derived1120":
        image, points = derived_1120(s, xy[j])
        grid = points/560-1
    else:
        image = ref.image(s)
        grid = xy[j]/320-1
    n = VIEWS[view]//14
    require((np.abs(grid[valid[j]]) <= 1-1/n+1e-6).all(), "Support outside teacher grid")
    return image, grid, truth[j].reshape(-1), valid[j].reshape(-1)


def readout(x, gt, valid, rows):
    """Same physical ROI samples and B05 binary ridge. Fit-only, equal per-ROI foreground/context."""
    import torch
    from scripts.pcss_phase6b.b05 import probe as ref
    fit = torch.tensor([r["side"] == "fit" for r in rows])
    fg, bg = gt & valid, (~gt) & valid
    selected = fit[:, None] & valid
    require((fg.sum(1) > 0).all() and (bg.sum(1) > 0).all() and int(selected.sum()) == 5947, "Fit support")
    matrix = x[selected].double()
    shift = matrix.mean(0)
    centered = matrix - shift
    values, vectors = torch.linalg.eigh(centered.T @ centered)
    require(values[-64] > 0, "Degenerate PCA")
    z = ref.standardize((x-shift.float()) @ vectors[:, -64:].float(), selected)
    weights = fg / fg.sum(1, keepdim=True) + bg / bg.sum(1, keepdim=True)
    coef, bias = ref.ridge(z[selected], gt[selected].float(), weights[selected])
    pred = (z @ coef+bias >= .5) & valid
    iou = (pred & fg).sum(1).double() / (pred | fg).sum(1)
    require(torch.isfinite(iou).all(), "Nonfinite probe readout")
    return iou.tolist()


def evaluate(view, model, rows, manifest):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from scripts.pcss_phase6b.b05 import probe_backbones as nets
    from scripts.pcss_phase6b.distill import run as ref
    from scripts.pcss_phase7.engine.native import check_lease
    from .teacher import BATCH, compare
    size = VIEWS[view]
    batch = BATCH[size]
    examples = [sample(r, manifest[r["image"]], view) for r in rows]
    images, grids, gt, valid = [torch.from_numpy(np.stack(t)) for t in zip(*examples)]
    result, checks, costs = [], [], []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(rows), batch):
        check_lease()
        stop = i+batch
        rgb = ref.pixels(images[i:stop])
        torch.cuda.synchronize()
        tick = time.monotonic()
        f = model(rgb, size)
        torch.cuda.synchronize()
        costs.append(time.monotonic()-tick)
        require(f.shape == (batch, 384, size//14, size//14) and torch.isfinite(f).all(), "Frozen teacher")
        gr = grids[i:stop].to(ref.DEVICE)
        sampled = F.grid_sample(f, gr, mode="bilinear", align_corners=False)
        result.append(sampled.flatten(2).transpose(1, 2).cpu())
        for j in sorted(set(CHECKS) & set(range(i, stop))):
            x = rgb[j-i:j-i+1]
            baseline = f[j-i:j-i+1]
            comparisons = dict(explicit=compare(baseline, model(x, size, explicit=True)))
            if size == 560:
                comparisons["phase6"] = compare(baseline, nets.DinoSpatial.forward(model, x))
            checks.append(dict(index=j, comparisons=comparisons))
    require(len(checks) == 8, "Numerical coverage")
    scores = readout(torch.cat(result, dim=0), gt, valid, rows)
    support = {name: sum(scores[i] for i in range(24, 48) if rows[i]["cls"] == cls)/8
               for cls, name in CLASSES.items()}
    report = dict(valid=all(c["passed"] for r in checks for c in r["comparisons"].values()),
                  size=size, batch=batch, per_group_checks=checks, iou=support,
                  inference_seconds=sum(costs), estimated_668_seconds=668*sum(costs[1:])/(48-batch),
                  allocated_peak=torch.cuda.max_memory_allocated(), reserved_peak=torch.cuda.max_memory_reserved(),
                  free_after=torch.cuda.mem_get_info()[0], target_bytes=668*384*(39 if size == 560 else 78)**2*4)
    return report, scores


def headroom():
    memory = Path("/sys/fs/cgroup")
    limit = (memory/"memory.max").read_text().strip()
    available = next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    return available if limit == "max" else min(available, int(limit)-int((memory/"memory.current").read_text()))


def decide(reports, rows, available):
    """Only the interpolation of the same 640 canvas is eligible for the training route."""
    base = reports["canvas560"]
    require(base["valid"], "560 reference gate failed")
    delta = {v: leave_one_out(rows, "canvas560", v) for v in ("canvas1120", "derived1120")
             if reports[v]["valid"]}
    higher = reports["canvas1120"]
    benefit = bool(delta.get("canvas1120")) and all(
        x["minimum_pp"] >= 1. for x in delta["canvas1120"].values())
    resources = (higher["valid"] and available > higher["target_bytes"] + 5*2**30 and
                 higher["free_after"] >= 2*2**30 and higher["estimated_668_seconds"] <= 360)
    return dict(selected=1120 if benefit and resources else 560, benefit=benefit, resources=resources,
                available_ram=available, changes=delta, excluded="derived1120", scope="TRAIN_diagnostic_only")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    out = cli.parse_args().out
    from scripts.pcss_phase7.engine.native import BASE, check_lease
    from scripts.pcss_phase6b.b02.isolation import train_io
    from tools.pcss_v04.pilot_run import set_scratch
    check_lease()
    require(out.parent == BASE and out.resolve() == out and re.fullmatch("b03_diag_[0-9]{2}", out.name),
            "Fresh B03 diagnostic directory")
    out.mkdir()
    start = time.monotonic()
    os.chdir(set_scratch(out)/"tmp")
    import torch
    from scripts.pcss_phase6b.distill import run as ref
    from scripts.pcss_phase6b.distill.prefix import tree_hash
    from .teacher import teacher, geometry_test, BUFFER_SHA

    guard = train_io(out)
    with guard.scope(), torch.no_grad():
        ref.configure()
        geometry_test()
        rows = roster(ref.data.OUTPUT/"b05_probe_01")
        require(digest(rows) == ROSTER, "Fixed TRAIN diagnostic roster changed")
        manifest = {str(s["source_id"]): s for s in ref.data.train_only()}
        model = teacher(ref.DEVICE)
        reports = {}
        for view in VIEWS:
            try:
                summary, scores = evaluate(view, model, rows, manifest)
            except torch.cuda.OutOfMemoryError:
                if view == "canvas560":
                    raise
                summary, scores = dict(valid=False, failure="CUDA_OOM"), [None]*48
            reports[view] = summary
            for row, value in zip(rows, scores, strict=True):
                row[view] = value
            gc.collect()
            torch.cuda.empty_cache()
            print("DIAGNOSTIC", view, summary["valid"], summary.get("iou"), flush=True)
        require(tree_hash(dict(model.named_buffers())) == BUFFER_SHA and not any(guard.train.events.values()),
                "Frozen teacher or I/O isolation changed")
        decision = decide(reports, rows, headroom())
        private = write_json_exclusive(out/"private_groups.json", rows)
        doc = dict(status="PASS_DIAGNOSTIC", task="B03P", TEST=0, VAL=0, updates=0, diagnostic=reports,
                   decision=decision, roster_sha256=ROSTER, group_scores_sha256=private["sha256"],
                   teacher=BUFFER_SHA, implementation="pinned P6 ViT-S/14 plus SDPA vs explicit all-key attention",
                   official_runtime_comparison=False, elapsed_seconds=time.monotonic()-start,
                   lease=os.environ["P7_TOKEN"], code={k: sha256(Path(__file__).with_name(k+".py"))
                                                     for k in ("roster", "diagnose", "teacher")})
        print("PASS", write_json_exclusive(out/"DONE.json", doc)["sha256"], decision, flush=True)


if __name__ == "__main__":
    main()
