"""B05 L1. Four frozen encoders, one group holdout inside V1 TRAIN only; never fine-tunes a backbone."""
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .probe_backbones import CHANNELS, PINS, backbone, require
else:
    from probe_backbones import CHANNELS, PINS, backbone, require

DATA = Path("/root/autodl-tmp/exp14_a11_0_a10_6c899ab76fab/release/dataset")
IDENTITY = Path("/root/autodl-tmp/exp17_j2_engineering_20261122/data/native_train_identity.json")
TRAIN_SHA = "289848daad87bbb8601251a88305d58dd48f41963f7d6adff0c4777603b14c4e"
NANO_DIR = Path("/root/p5env_y26_seed42_20261210")
INPUTS = Path("/root/p6final_20261214/model_inputs01")
OUTPUT = Path("/root/p6final_20261214")
LABELS = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
GRID, DIM, SEED, FACTOR = 16, 64, 42, 1.3
FORMAL = (0.0020196759259259256, 0.007364969135802469, 0.029209280303030303)
BANDS = ("tiny", "small", "medium", "large")


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, sort_keys=True)


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked(path, digest):
    require(path == path.resolve(strict=True) and path.is_file(), "Unsafe source")
    body = path.read_bytes()
    require(sha256(body).hexdigest() == digest, "Bound input differs")
    return body


def train_only():
    rows = json.loads(checked(IDENTITY, TRAIN_SHA))["sources"]
    require(len(rows) == 668 and len({s["group_id"] for s in rows}) == 632 and
            len({s["a_sha256"] for s in rows}) == 668, "Unexpected TRAIN population")
    # Explicitly ignore all annotation_path and a_path fields. Bind only derived native files.
    for s in rows:
        k = str(s["source_id"])
        ext = Path(s["native_image_relative"]).suffix
        require(s["split"] == "train" and k.isdigit() and ext in (".jpg", ".png")
                and s["native_image_relative"] == f"images/base/{k}{ext}"
                and s["native_label_relative"] == f"labels/base/{k}.txt", "Unexpected member")
    return rows


def choose_split(records):
    # Fixed seeded set of candidate assignments. Score only class / size / image support, before any feature extraction.
    groups = sorted({r["group"] for r in records})
    by_group = {g: i for i, g in enumerate(groups)}
    counts = np.zeros((len(groups), 10), np.int64)
    im = set()
    for r in records:
        row = counts[by_group[r["group"]]]
        row[r["cls"]] += 1
        row[7] += int(r["cls"] == 0 and r["band"] == "tiny")
        row[8] += int(r["cls"] == 6 and r["band"] == "large")
        row[9] += int(r["image"] not in im)
        im.add(r["image"])
    total = counts.sum(0)
    require(total.tolist() == [287, 95, 128, 184, 45, 27, 500, 31, 116, 668], "V1 support")
    rng = np.random.default_rng(SEED)
    score, winner = float("inf"), None
    for _ in range(2048):
        sample = rng.choice(len(groups), size=126, replace=False)
        support = counts[sample].sum(0)
        err = float(np.sum((support / total - .2) ** 2))
        if err < score and np.all((0 < support) & (support < total)):
            winner, score = sample, err
    require(winner is not None, "Holdout support")
    held = {groups[i] for i in winner}
    for r in records:
        r["side"] = "holdout" if r["group"] in held else "fit"
    return held


def letterbox(w, h):
    gain = min(640 / w, 640 / h)
    rw, rh = round(w * gain), round(h * gain)
    return rw, rh, round((640 - rw) / 2 - .1), round((640 - rh) / 2 - .1)


def image(s):
    raw = checked(DATA / s["native_image_relative"], s["a_sha256"])
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    w, h = s["source_size"]
    require(image.shape == (h, w, 3), "Unexpected frame dimensions")
    rw, rh, x, y = letterbox(w, h)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[y:y+rh, x:x+rw] = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (rw, rh), interpolation=cv2.INTER_LINEAR)
    return canvas


def points_in(poly, coords):
    if np.any(coords.max((0, 1)) < poly.min(0)) or np.any(coords.min((0, 1)) > poly.max(0)):
        return np.zeros((GRID, GRID), bool)
    return np.fromiter((cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
                        for x, y in coords.reshape(-1, 2)), dtype=bool, count=GRID*GRID).reshape(GRID, GRID)


def geometry(s, records, XY, GT, valid):
    # Same centre-in-polygon rule as Phase 1, with 16x16 cells and a fixed 1.3x context.
    w, h = s["source_size"]
    lines = checked(DATA / s["native_label_relative"], s["label_sha256"]).decode().splitlines()
    require(lines == [x["native_label_line"] for x in s["native_labels"]], "TRAIN ordinals")
    rw, rh, left, top = letterbox(w, h)
    polygons, meta = [], []
    for ordinal, line in enumerate(lines):
        fields = line.split()
        cls = int(fields[0])
        poly = np.asarray(fields[1:], dtype=np.float32).reshape(-1, 2)
        require(0 <= cls < 7 and len(poly) >= 3 and np.all((poly >= 0) & (poly <= 1)), "GT")
        # Frozen historical size bands use native W-1/H-1 raster fractions.
        raster = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(raster, [np.rint(poly * [w - 1, h - 1]).astype(np.int32)], 1)
        band = BANDS[sum(float(raster.mean()) > t for t in FORMAL)]
        native = np.float32(poly * [rw, rh] + [left, top])
        polygons.append(native)
        meta.append(dict(group=s["group_id"], image=str(s["source_id"]), ordinal=ordinal, cls=cls, label=LABELS[cls],
                         band=band, area640=float(cv2.contourArea(native))))
    for n, (r, poly) in enumerate(zip(meta, polygons)):
        lo, hi = poly.min(0), poly.max(0)
        midpoint, span = (lo + hi) / 2, (hi - lo) * (FACTOR / 2)
        l = np.maximum(midpoint - span, [left, top])
        u = np.minimum(midpoint + span, [left + rw, top + rh])
        axes = l + (np.arange(GRID)[:, None] + .5) * (u - l) / GRID
        coords = np.stack(np.meshgrid(axes[:, 0], axes[:, 1]), axis=-1).astype(np.float32)
        gt = points_in(poly, coords)
        other = np.zeros_like(gt)
        for m, p in enumerate(polygons):
            if m != n:
                other |= points_in(p, coords)
        # Restrict to common interpolation support. No vote from the padded image or other labelled GT.
        ok = ((coords >= [left + 8, top + 8]) & (coords <= [left + rw - 15.5, top + rh - 15.5])).all(-1)
        used = ok & (gt | ~other)
        r.update(fg=int((used & gt).sum()), bg=int((used & ~gt).sum()), gt_centres=int(gt.sum()),
                 ignored_other=int((other & ~gt & ok).sum()), excluded_edge=int((~ok).sum()),
                 under_cell=r["area640"] < 256, short640=float((hi - lo).min()))
        records.append(r)
        XY.append(coords)
        GT.append(gt)
        valid.append(used)


def coordinate_check():
    # Coordinates refer to pixel edges. Equal 40x40 shapes do not align the nominal convolution centres.
    patch = (np.arange(40) + .5) * 14 * (640 / 560)
    nominal = .5 + np.arange(40) * 16
    require(np.allclose(patch - nominal, 7.5), "Physical grid phase")
    return dict(frame=640, teacher=560, teacher_patch=14, teacher_first=float(patch[0]),
                conv_first=float(nominal[0]), step=16, nominal_shift=7.5, position_offset=.1,
                interpolation="grid_sample align_corners=False at common physical image coordinates",
                padding="ROI-edge support clipped; only padded pixels excluded, not receptive field context",
                osd="No authenticated static OSD masks available. No guessed obstruction removed.")


def features(key, model, images, mapping, coords, batch, device):
    out = torch.empty((len(coords), CHANNELS[key], GRID, GRID), dtype=torch.float32)
    info = {}
    offset = 8. if key == "dinov2" else .5
    grid = torch.from_numpy(((coords - offset) / 16 + .5) / 20 - 1).float().to(device)
    for base in range(0, len(images), batch):
        indices = list(range(base, min(base + batch, len(images))))
        rgb = torch.from_numpy(np.stack([images[i] for i in indices])).to(device).permute(0, 3, 1, 2).float() / 255
        fmap = model(rgb)
        require(fmap.shape == (len(indices), CHANNELS[key], 40, 40) and bool(fmap.isfinite().all()), "Frozen P4")
        if base == 0:
            info.update(shape=list(fmap.shape[1:]), mean=float(fmap.mean()), std=float(fmap.std()))
            if key == "dinov2":
                ref = model(rgb[:1], explicit_attention=True)
                cosine = float(F.cosine_similarity(fmap[0].reshape(1, -1), ref.reshape(1, -1)))
                info.update(explicit_attention_cosine=cosine, explicit_attention_max_error=float((ref-fmap[:1]).abs().max()))
                require(cosine > .9999, "Explicit attention mismatch")
        obj = [j for i in indices for j in mapping[i]]
        batch_ids = [j for j, i in enumerate(indices) for _ in mapping[i]]
        require(obj == list(range(obj[0], obj[-1]+1)), "Ordinal order")
        out[obj[0]:obj[-1]+1] = F.grid_sample(fmap[batch_ids], grid[obj], align_corners=False).cpu()
        if base % 128 == 0:
            print(key, "frozen", base, "/", len(images), flush=True)
    return out.permute(0, 2, 3, 1).contiguous().view(len(coords), GRID*GRID, -1), info

def standardize(x, fit):
    mean = x[fit].mean(0)
    std = x[fit].std(0, unbiased=False).clamp_min(1e-6)
    require(bool(torch.isfinite(x).all()), "Non-finite feature")
    return (x - mean) / std


def ridge(x, target, weights):
    # One deterministic closed-form solve. Equal total weight; do not regularize the intercept.
    x = torch.cat((x.double(), torch.ones((len(x), 1), dtype=torch.float64)), dim=1)
    w = weights.double()
    w = w / w.sum()
    xtw = x.T * w
    R = .01 * torch.eye(x.size(1), dtype=torch.float64)
    R[-1, -1] = 0
    coef = torch.linalg.solve(xtw @ x + R, xtw @ target.double())
    require(bool(coef.isfinite().all()), "Ridge solve")
    return coef[:-1].float(), coef[-1].float()


def linear_readout(x, records, gt, valid):
    fit = torch.tensor([r["side"] == "fit" for r in records], dtype=torch.bool)
    cls = torch.tensor([r["cls"] for r in records])
    fg, bg = gt & valid, (~gt) & valid
    usable = (fg.sum(1) > 0) & (bg.sum(1) > 0)
    selected = (fit & usable)[:, None] & valid
    # Identical sampled positions for fit-only PCA. Fit and holdout use one fixed transform.
    pop = selected.view(-1).nonzero().flatten()
    samples = pop[torch.randperm(len(pop), generator=torch.Generator().manual_seed(SEED))[:16384]]
    matrix = x.reshape(-1, x.size(-1))[samples].double()
    shift = matrix.mean(0)
    centered = matrix - shift
    val, vec = torch.linalg.eigh(centered.T @ centered)
    require(val[-DIM] > 0 and len(samples) == 16384, "Projection degeneracy")
    z = torch.empty((*x.shape[:-1], DIM))
    for offset in range(0, len(x), 64):
        part = slice(offset, offset + 64)
        z[part] = (x[part] - shift.float()) @ vec[:, -DIM:].float()
    z = standardize(z, selected)
    # Per ROI: equal total foreground and context weight. Ignore other defects in the context.
    W = fg / fg.sum(1, keepdim=True).clamp_min(1) + bg / bg.sum(1, keepdim=True).clamp_min(1)
    coef, bias = ridge(z[selected], gt[selected].float(), W[selected])
    margins = z @ coef + bias
    pred = (margins >= .5) & valid
    region = (z * fg[..., None]).sum(1) / fg.sum(1, keepdim=True).clamp_min(1)
    region = standardize(region, fit & usable)
    train = fit & usable
    hist = torch.bincount(cls[train], minlength=7)
    require(bool((hist > 0).all()), "Fit split missing class")
    w, intercept = ridge(region[train], F.one_hot(cls[train], num_classes=7), 1 / hist[cls[train]])
    guess = (region @ w + intercept).argmax(-1)
    rows = []
    for j, r in enumerate(records):
        if fit[j] or not usable[j]:
            continue
        tp = int((pred[j] & fg[j]).sum())
        fp = int((pred[j] & bg[j]).sum())
        npos, nneg = r["fg"], r["bg"]
        iou = tp / (npos + fp)
        dice = 2 * tp / (npos + tp + fp)
        bal = .5 * (tp / npos + 1 - fp / nneg)
        rows.append(dict(**r, guess=int(guess[j]), region_correct=int(guess[j] == r["cls"]),
                         iou=iou, dice=dice, balanced_fg_bg=bal, sensitivity=tp/npos, specificity=1-fp/nneg))
    require({x["cls"] for x in rows} == set(range(7)), "Holdout support")
    return rows, dict(fit_rois=int(train.sum()), holdout_rois=len(rows), pca_sample=len(samples),
                      fit_support=hist.tolist(), pca_fraction=float(val[-DIM:].sum() / val.sum()))


def f1_score(rows):
    table = np.zeros((7, 7), np.int64)
    for r in rows:
        table[r["cls"], r["guess"]] += 1
    f1 = 2 * np.diag(table) / (table.sum(0) + table.sum(1)).clip(min=1)
    return dict(region_macro_f1=float(f1.mean()), class_f1=dict(zip(LABELS, f1.tolist())),
                confusion_true_by_pred=table.tolist())


def strata(rows):
    index = defaultdict(list)
    for row in rows:
        for tag in ("all", row["label"], row["label"] + "_" + row["band"],
                    "below_one_cell" if row["under_cell"] else "at_least_one_cell"):
            index[tag].append(row)
    return index


def means_by_group(pop, field):
    buckets = defaultdict(list)
    for x in pop:
        buckets[x["group"]].append(x[field])
    return {g: float(np.mean(vals)) for g, vals in buckets.items()}


def describe(key, rows, ref):
    stats = []
    base = strata(ref)
    for tag, pop in sorted(strata(rows).items()):
        detail = dict(model=key, subset=tag, instances=len(pop), images=len({r["image"] for r in pop}),
                      groups=len({r["group"] for r in pop}))
        for score in ("iou", "dice", "balanced_fg_bg", "sensitivity", "specificity", "region_correct"):
            means, baseline = means_by_group(pop, score), means_by_group(base[tag], score)
            require(means.keys() == baseline.keys(), "Unpaired support")
            delta = np.asarray([means[g]-baseline[g] for g in means])
            detail[score] = float(np.mean([r[score] for r in pop]))
            detail[score + "_group_median"] = float(np.median(list(means.values())))
            detail[score + "_paired_group_delta_median"] = float(np.median(delta))
            detail[score + "_groups_better"] = int((delta > 1e-9).sum())
            detail[score + "_groups_worse"] = int((delta < -1e-9).sum())
        stats.append(detail)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4, choices=[1, 2, 4, 8])
    args = parser.parse_args()
    out = args.out.absolute()
    require(out.parent == OUTPUT and out.resolve() == out and out.name.startswith("b05_probe_"), "New isolated path")
    out.mkdir(exist_ok=False)
    import ultralytics
    require(ultralytics.__version__ == "8.4.117" and torch.cuda.is_available(), "Pinned GPU environment")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda:0")
    t0 = time.monotonic()
    manifest = train_only()
    images, records, XY, GT, valid, mapping = [], [], [], [], [], []
    for s in manifest:
        images.append(image(s))
        start = len(records)
        geometry(s, records, XY, GT, valid)
        mapping.append(list(range(start, len(records))))
    require(len(records) == 1266, "TRAIN polygons")
    held = choose_split(records)
    split = [dict(group=s["group_id"], image=str(s["source_id"]), side="holdout" if s["group_id"] in held else "fit")
             for s in manifest]
    table(out / "private_split.csv", split)
    table(out / "private_coverage.csv", records)
    support = []
    for side in ("fit", "holdout"):
        part = [r for r in records if r["side"] == side]
        for name, rows in sorted(strata(part).items()):
            support.append(dict(side=side, subset=name, images=len({r["image"] for r in rows}),
                                groups=len({r["group"] for r in rows}), instances=len(rows),
                                missing_fg=sum(r["fg"] == 0 for r in rows), missing_context=sum(r["bg"] == 0 for r in rows),
                                included=sum(bool(r["fg"] and r["bg"]) for r in rows)))
    table(out / "support.csv", support)
    geometry_note = coordinate_check()
    spec = dict(train_sha=TRAIN_SHA, seed=42, split_hash=sha256((out / "private_split.csv").read_bytes()).hexdigest(),
                groups=632, holdout_groups=126, group_overlap=0, source_independence_unknown=True,
                geometry=geometry_note, layers="YOLO backbone through layer 6, DINO final patch normalized",
                weights={name: pin for name, (_, pin) in PINS.items()}, torch=str(torch.__version__),
                ultralytics=ultralytics.__version__, device=torch.cuda.get_device_name(0),
                encoder_batch=args.batch, precision="FP32; FP64 ridge and PCA solves", pca_dim=DIM,
                region_grid=GRID, gt_context=FACTOR, threshold=.5, ridge=.01, evaluation="TRAIN group holdout only",
                legacy_preexposure="simsiam11 saw all TRAIN images including this holdout as SSL; descriptive only",
                formal_experiments=0, optimization_steps=0, encoder_updates=0, external_images=0)
    save(out / "protocol.json", spec)
    xy = np.stack(XY)
    target, allowed = [torch.from_numpy(np.stack(items)).reshape(len(records), -1) for items in (GT, valid)]
    reports, scores, ref = {}, [], None
    for key in PINS:
        t = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model = backbone(key, NANO_DIR, INPUTS, device)
        with torch.no_grad():
            bank, model_meta = features(key, model, images, mapping, xy, args.batch, device)
        del model
        torch.cuda.synchronize()
        sec = time.monotonic() - t
        metrics, fit_meta = linear_readout(bank, records, target, allowed)
        del bank
        if ref is None:
            require(key == "nano", "Expected Nano reference")
            ref = metrics
        require([(r["image"], r["ordinal"]) for r in metrics] == [(r["image"], r["ordinal"]) for r in ref],
                "Paired ROI identities")
        group_rows = describe(key, metrics, ref)
        scores.extend(group_rows)
        table(out / f"private_{key}.csv", metrics)
        reports[key] = dict(**model_meta, **fit_meta, **f1_score(metrics), extract_s=round(sec, 3),
                            total_s=round(time.monotonic()-t, 3), peak_cuda_bytes=torch.cuda.max_memory_allocated())
        save(out / f"{key}_report.json", reports[key])
        print(key, "done", reports[key]["region_macro_f1"], flush=True)
    table(out / "scores.csv", scores)
    save(out / "summary.json", dict(status="FROZEN_TRAIN_DIAGNOSTIC_ONLY", protocol=spec, reports=reports,
                                    total_seconds=round(time.monotonic()-t0, 3)))
    print("B05 probe complete", flush=True)


if __name__ == "__main__":
    main()
