"""A01 fixed TRAIN probes. No update, gradient, optimizer, VAL loader or data discovery."""

import argparse
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F
from ultralytics.nn.tasks import SegmentationModel, load_checkpoint

from tools.exp18.checkpoint import state_hash
from tools.exp18.common import require, sha256, write_json_exclusive
from tools.exp18.data import CLASSES
from tools.pcss_phase5.model import PARENTS, _validate_topology
from scripts.pcss_phase6b.b05 import probe as ref, probe_backbones as nets
from scripts.pcss_phase6b.distill import run as kd, prefix
from scripts.pcss_phase7.engine.native import check_lease
from . import inputs, rank

MANIFEST = Path(__file__).with_name("manifest.json")
PIN = "4ea218c04e9c1648561e0229d478133ab8791cef9fc21a21a59ac23d3265ec28"
TEACHER = {
    "images_sha256": "95aceeae280bd5e2b62ea3c2ebcc6f404a108947b49d662f47c3a76ee106518f",
    "mask_sha256": "58dbd8ac11da823d000a691c4736f070a2fa920994b7737ad22690fc0b499c0d",
    "target_sha256": "f9235680137b3c319ecc983f7e55f1f28f7be15c1680131db45062581f6d712d",
    "teacher_buffers": "2885b915004a587a8361983e359db7811274d557beda84caf25a311160f70efb",
    "valid_patch_count": 731991,
}
# (channels, spatial size, nominal first centre in input pixel edge coordinates)
LAYERS = {"L2": (64, 160, .5), "L4": (128, 80, .5), "L6": (128, 40, .5), "L10": (256, 20, .5),
          "L16": (64, 80, .5), "L19": (128, 40, .5), "fuse": (64, 80, .5), "cv2": (64, 160, 2.)}
BATCH = 4


def verified(path, pin):
    require(inputs.safe(path).is_file() and sha256(path) == pin, "Weight identity")
    return path


def read_manifest():
    spec = json.loads(verified(MANIFEST, PIN).read_bytes())
    require(spec["inputs"] == inputs.PROBE and spec["best"] == inputs.BEST and spec["archives"] == inputs.PINS
            and set(spec["checkpoints"]) == set(inputs.tasks()), "Manifest scope")
    return spec


def model_and_projection():
    from copy import deepcopy
    path = nets.verified(ref.NANO_DIR, "nano")
    require(sha256(path) == inputs.PROBE["nano"] and nets.PINS["dinov2"][1] == inputs.PROBE["teacher"],
            "COCO and teacher sources")
    # Reproduce the same seven-class COCO transfer as the original J0 factory.
    from ultralytics.utils.torch_utils import init_seeds
    init_seeds(42, deterministic=True)
    source, _ = load_checkpoint(str(path), device="cpu", fuse=False)
    model = SegmentationModel(deepcopy(source.yaml), ch=3, nc=7, verbose=False)
    _validate_topology(model)
    model.names = dict(enumerate(CLASSES))
    model.load(source, verbose=False)
    folder = inputs.prior.P6/"b05_distill_formal_01"
    trained = torch.load(verified(folder/"state_2000.pt", inputs.PROBE["kd_state"]),
                         map_location="cpu", weights_only=True)
    state = torch.load(verified(folder/"prefix_final.pt", inputs.PROBE["prefix"]),
                       map_location="cpu", weights_only=True)
    mapping = {k: t for k, t in trained["student"].items() if prefix.is_prefix(k)}
    initial = {k: t for k, t in model.state_dict().items() if prefix.is_prefix(k)}
    require(trained["update"] == state["updates"] == 2000 and state["scope"] == "FINAL"
            and prefix.tree_hash(initial) == state["source_prefix_sha256"]
            and prefix.tree_hash(mapping) == state["prefix_sha256"] == prefix.tree_hash(state["state_dict"]),
            "Original head and distilled prefix must match")
    projection = trained["student"]["project.weight"]
    require(projection.shape == (384, 128, 1, 1) and projection.isfinite().all(), "Historical 1x1 projection")
    return model.eval().requires_grad_(False), projection.to(kd.DEVICE), state["prefix_sha256"]


def load_master(model, record, key, prefix_pin):
    path = verified(inputs.server_path(key), record["sha256"])
    require(path.stat().st_size == record["bytes"], "State size")
    data = torch.load(path, map_location="cpu", weights_only=True)
    task, filename = key.split("/")
    epoch = int(filename[1:4])
    bindings = data["bindings"]
    arm = inputs.prior.ARMS[task]
    require(data["schema"] == "PCSS_PHASE5_FULL_CHECKPOINT_V1" and data["epoch"] == epoch
            and data["step"] == 21*epoch and data["policy"]["arm"] == bindings["arm_id"] == arm
            and bindings["seed"] == (142 if task in ("T06", "T07", "T08") else 42)
            and bindings["stage"] == "formal" and bindings["prediction_view"] == "one_to_many"
            and data["class_names"] == model.names and state_hash(data["state"]) == data["role_state_sha256"]["MASTER"],
            "Expected the original MASTER")
    state = {k: v for k, v in data["state"].items() if k.startswith("model.")}
    if epoch == 0:
        require(prefix.tree_hash({k: v for k, v in state.items() if prefix.is_prefix(k)}) == prefix_pin,
                "T02 E000 must contain the original B05 student prefix")
    model.load_state_dict(state, strict=True)
    return data["role_state_sha256"]["MASTER"]


def features(model, rgb):
    previous, cache, maps = rgb, [], {}
    for i in range(23):
        layer = model.model[i]
        if layer.f != -1:
            previous = (cache[layer.f] if isinstance(layer.f, int)
                        else [previous if j == -1 else cache[j] for j in layer.f])
        previous = layer(previous)
        cache.append(previous if i in model.save or i in PARENTS else None)
        if "L"+str(i) in LAYERS:
            maps["L"+str(i)] = previous
    proto = model.model[-1].proto
    feature = cache[PARENTS[0]]
    for k, refine in enumerate(proto.feat_refine):
        feature = feature + F.interpolate(refine(cache[PARENTS[k+1]]), scale_factor=2**(k+1), mode="nearest")
    maps["fuse"] = proto.feat_fuse(feature)
    maps["cv2"] = proto.cv2(proto.upsample(proto.cv1(maps["fuse"])))
    return maps


def confirm(model, rgb, maps):
    """At each frozen state, compare the feature-only route with the actual inference graph."""
    captures, hooks = {}, []
    for key in LAYERS:
        layer = (model.model[int(key[1:])] if key.startswith("L") else
                 getattr(model.model[-1].proto, "cv2" if key == "cv2" else "feat_fuse"))
        hooks.append(layer.register_forward_hook(
            lambda _m, _i, x, k=key: captures.setdefault(k, []).append(x.detach().clone())))
    try:
        model(rgb)
    finally:
        for hook in hooks:
            hook.remove()
    require(set(captures) == set(LAYERS) and all(len(rows) == 1 and torch.equal(rows[0], maps[k])
                                               for k, rows in captures.items()), "Feature path parity")


def grid(coords, size, offset):
    stride = 640 / size
    return ((coords - offset)/stride + .5)/(size/2) - 1


def prepare(out):
    kd.geometry_test()
    manifest = ref.train_only()
    records, xy, truth, valid, mapping = [], [], [], [], []
    for item in manifest:
        n = len(records)
        ref.geometry(item, records, xy, truth, valid)
        mapping.append(list(range(n, len(records))))
    held = ref.choose_split(records)
    split = [dict(group=s["group_id"], image=str(s["source_id"]),
                  side="holdout" if s["group_id"] in held else "fit") for s in manifest]
    ref.table(out/"private_split.csv", split)
    ref.table(out/"private_coverage.csv", records)
    require(sha256(out/"private_split.csv") == inputs.PROBE["split"]
            and sha256(out/"private_coverage.csv") == inputs.PROBE["coverage"], "Phase 6 B05 split and geometry")
    gt, allowed = [torch.from_numpy(np.stack(items)).reshape(len(records), -1) for items in (truth, valid)]
    held_images = torch.tensor([r["side"] == "holdout" for r in split])
    held_roi = torch.tensor([r["side"] == "holdout" for r in records])
    require(len(records) == 1266 and int(held_images.sum()) == 132 and int(held_roi.sum()) == 248, "TRAIN support")
    (images, masks, teacher), identity = kd.precompute()
    require(all(identity[k] == v for k, v in TEACHER.items()), "Historical teacher target drift")
    coords = torch.from_numpy(np.stack(xy)).to(kd.DEVICE)
    grids = {k: grid(coords, size, offset) for k, (_, size, offset) in LAYERS.items()}
    # Layer 10 has half the spatial resolution of the common B05 P4 support.
    # Record locations requiring border replication instead of inventing zero features.
    bounds = {}
    for k, (_, size, _) in LAYERS.items():
        outside = ((grids[k].abs() > (1.-1./size+1e-6)).any(-1)).reshape(len(records), -1).cpu() & allowed
        bounds[k] = dict(border_train=int(outside[~held_roi].sum()), border_holdout=int(outside[held_roi].sum()),
                         cells_train=int(allowed[~held_roi].sum()), cells_holdout=int(allowed[held_roi].sum()))
    teacher_gram = foreground_teacher(images, coords, held_images, held_roi, mapping, gt & allowed)
    return dict(records=records, mapping=mapping, images=images, masks=masks, teacher=teacher, grids=grids,
                split=split, teacher_gram=teacher_gram,
                gt=gt, valid=allowed, held=held_roi, held_images=held_images, bounds=bounds)


def centered_gram(x):
    """Centered linear Gram matrix from unwhitened known-foreground feature means."""
    x = x.double()
    x -= x.mean(0)
    gram = x @ x.T
    norm = gram.norm()
    require(gram.isfinite().all() and norm.isfinite(), "Nonfinite feature similarity")
    return gram/norm if norm > 0 else None


def foreground_teacher(images, coords, held_images, held_roi, mapping, fg):
    """Raw final teacher tokens on 40x40 before cosine normalization, sampled like B05."""
    ids = torch.nonzero(held_images).flatten().tolist()
    require(len(ids) == 132 and len(ids) % BATCH == 0, "Teacher batch support")
    teacher = nets.backbone("dinov2", ref.NANO_DIR, ref.INPUTS, kd.DEVICE)
    vectors, rows = [], []
    with torch.no_grad():
        for base in range(0, len(ids), BATCH):
            images_i = ids[base:base+BATCH]
            indices = [r for i in images_i for r in mapping[i]]
            rows.extend(indices)
            image_ids = [j for j, i in enumerate(images_i) for _ in mapping[i]]
            fmap = teacher(kd.pixels(images[images_i]))
            sampled = F.grid_sample(fmap[image_ids], grid(coords[indices], 40, 8.), align_corners=False)
            mask = fg[indices].float()
            values = torch.bmm(mask[:, None], sampled.flatten(2).transpose(1, 2).cpu())[:, 0]/mask.sum(1, keepdim=True)
            vectors.append(values)
    require(rows == torch.nonzero(held_roi).flatten().tolist(), "Teacher ROI order")
    target = centered_gram(torch.cat(vectors))
    require(target is not None, "Degenerate teacher similarity")
    return target


def gram(bank, info):
    fg = (info["gt"] & info["valid"])[info["held"]].float()
    values = torch.bmm(fg[:, None, :], bank[info["held"]])[:, 0, :]/fg.sum(1, keepdim=True)
    require(len(values) == 248, "Held-out ROI population")
    return centered_gram(values)


def frozen_hash(model):
    return state_hash({n: v.detach().cpu() for n, v in model.state_dict().items()})


def collect(model, info, projection):
    require(not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters()),
            "Frozen eval model required")
    before = frozen_hash(model)
    bank = {k: torch.empty((len(info["records"]), 256, channels), dtype=torch.float32)
            for k, (channels, _, _) in LAYERS.items()}
    cos, delta = [], []
    with torch.no_grad():
        for base in range(0, 668, BATCH):
            indices = range(base, base+BATCH)
            images = info["images"][base:base+BATCH]
            # Reproduce b05.probe.features for all ROI readouts (BHWC bytes -> channels-last NCHW).
            rgb = images.to(kd.DEVICE).permute(0, 3, 1, 2).float() / 255
            maps = features(model, rgb)
            if base == 0:
                require(rgb.is_contiguous(memory_format=torch.channels_last)
                        and torch.equal(rgb, kd.pixels(images)), "Input layout changed RGB values")
                confirm(model, rgb, maps)
            obj = [j for i in indices for j in info["mapping"][i]]
            image_ids = [j for j, i in enumerate(indices) for _ in info["mapping"][i]]
            require(obj == list(range(obj[0], obj[-1]+1)), "TRAIN instance order")
            region = slice(obj[0], obj[-1]+1)
            for layer, (channels, size, _) in LAYERS.items():
                current = maps[layer]
                require(current.shape == (BATCH, channels, size, size), "Layer geometry")
                x = F.grid_sample(current[image_ids], info["grids"][layer][region],
                                  align_corners=False, padding_mode="zeros" if layer == "L6" else "border")
                bank[layer][region] = x.flatten(2).transpose(1, 2).cpu()
            valid = info["masks"][base:base+BATCH].to(kd.DEVICE)
            target = info["teacher"][base:base+BATCH].to(kd.DEVICE)
            # P4's historical distillation implementation uses contiguous NCHW, including teacher targets.
            # Preserve that route for cosine and report the layout sensitivity on the same examples.
            p4 = kd.pixels(images)
            for i in range(7):
                p4 = model.model[i](p4)
            def angular(fmap):
                proj = F.normalize(kd.align(F.conv2d(fmap, projection)), dim=1, eps=1e-8)
                return ((proj*target).sum(1)*valid).sum((1, 2))/valid.sum((1, 2))
            current = angular(p4)
            cos.extend(current.cpu().tolist())
            delta.extend((current-angular(maps["L6"])).abs().cpu().tolist())
    require(len(cos) == len(delta) == 668 and np.isfinite(cos+delta).all() and before == frozen_hash(model),
            "Frozen state changed")
    grouped = {}
    for s, v in zip(info["split"], cos, strict=True):
        if s["side"] == "holdout":
            grouped.setdefault(s["group"], []).append(v)
    require(len(grouped) == 126, "Cosine group identity")
    return bank, dict(held_cosine=float(np.mean(np.array(cos)[info["held_images"].numpy()])),
                      held_group_cosine=float(np.mean([np.mean(v) for v in grouped.values()])),
                      all_cosine=float(np.mean(cos)), layout_max_abs_cosine=max(delta),
                      layout_mean_abs_cosine=float(np.mean(delta)), frozen=before)


def evaluate(key, model, projection, info, out, references, state_pin, source_pin):
    """Evaluate one frozen native model on A alone. Also used for D02 at the end of pretraining."""
    start = time.monotonic()
    bank, architecture = collect(model, info, projection)
    extract = time.monotonic()-start
    stats, held_rows, grams = {}, [], {}
    for layer in LAYERS:
        values = bank.pop(layer)
        require(values.isfinite().all(), "Nonfinite ROI sampling")
        g = gram(values, info)
        grams[layer] = g
        result, fit = rank.analyze(values, info["records"], info["gt"], info["valid"], layer, ref)
        del values
        if fit["readout"] != rank.OK:
            print("A01 spectrum", key, layer, fit["readout"], fit["effective_rank"], fit["lambda_64"], flush=True)
        if fit["readout"] == rank.MISSING:
            scores = dict(region_macro_f1=None, class_f1=None, confusion_true_by_pred=None, iou=None, dice=None)
        else:
            scores = dict(**ref.f1_score(result), iou=float(np.mean([r["iou"] for r in result])),
                          dice=float(np.mean([r["dice"] for r in result])))
        if key == "COCO" and layer == "L6":
            require(scores["iou"] is not None and abs(scores["region_macro_f1"]-.7019350138734607) < 1e-12
                    and abs(scores["iou"]-.3889) < .0001, "COCO P4 B05 reproduction")
        refs = {kind: other[layer] for kind, other in references.items()}
        refs["DINO"] = info["teacher_gram"]
        if key in ("COCO", "T02_E000"):
            require(g is not None, "Degenerate reference similarity")
            refs["COCO" if key == "COCO" else "B05"] = g
        cka = {k: float((g*v).sum()) if g is not None else None for k, v in refs.items()}
        require(all(-1e-10 < v <= 1+1e-10 for v in cka.values() if v is not None), "CKA range")
        stats[layer] = dict(**fit, **scores, cka=cka, cka_available=g is not None)
        held_rows.extend(dict(layer=layer, **r) for r in result)
    if key in ("COCO", "T02_E000"):
        references["COCO" if key == "COCO" else "B05"] = grams
    path = out/("private_"+key+".csv")
    ref.table(path, held_rows)
    record = dict(name=key, state=state_pin, file=source_pin, role="INITIAL" if key == "COCO" else "MASTER",
                  layers=stats, predictions=sha256(path), extraction_seconds=extract, seconds=time.monotonic()-start,
                  **architecture)
    proof = write_json_exclusive(out/(key+".json"), record)
    display = {k: round(v["iou"], 5) if v["iou"] is not None else "NA" for k, v in stats.items()}
    print("A01", key, round(record["seconds"], 2), "s", "held_cos", round(architecture["held_cosine"], 5),
          "L6", display["L6"], "L16", display["L16"], "cv2", display["cv2"], flush=True)
    return proof["sha256"]


def configure():
    check_lease()
    kd.configure()
    require(torch.__version__ == "2.8.0+cu128" and np.__version__ == "2.3.2" and ref.GRID == 16 and ref.DIM == 64,
            "Pinned GPU environment")
    require(os.environ.get("PYTHONHASHSEED") == "42" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
            "Reproducible process settings")
    torch.cuda.reset_peak_memory_stats()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    start = time.monotonic()
    out = args.out.absolute()
    require(out.resolve() == out and out.parent == inputs.prior.BASE and re.fullmatch("a01_probe_[0-9]{2}", out.name)
            and not out.exists(), "New isolated A01 output directory")
    configure()
    spec = read_manifest()
    for key, row in spec["checkpoints"].items():
        verified(inputs.server_path(key), row["sha256"])
    out.mkdir()
    info = prepare(out)
    model, projection, prefix_pin = model_and_projection()
    model.to(kd.DEVICE)
    references, reports = {}, {}
    print("A01 geometry and historical teacher PASS", round(time.monotonic()-start, 3), flush=True)
    require(frozen_hash(model) == "37baeaa58fd3c533ecdf4475e9f70c2d9d12ff04629df0dfde181ce44fa7eda7",
            "Seed42 seven-class COCO transfer")
    order = ["COCO", "T02/E000.pt"] + [k for k in inputs.tasks() if k != "T02/E000.pt"]
    for key in order:
        check_lease()
        state, source = frozen_hash(model), inputs.PROBE["nano"]
        if key != "COCO":
            state = load_master(model, spec["checkpoints"][key], key, prefix_pin)
            source = spec["checkpoints"][key]["sha256"]
        name = key.removesuffix(".pt").replace("/", "_")
        reports[name] = evaluate(name, model, projection, info, out, references, state, source)
    elapsed = time.monotonic()-start
    require(len(reports) == 30, "State coverage")
    proof = dict(status="PASS_TRAIN_FROZEN", updates=0, val=0, test=0, split="TRAIN", states=reports,
                 manifest=PIN, layers=LAYERS, inputs=inputs.PROBE, teacher=TEACHER,
                 wall_seconds=elapsed, peak_allocated=torch.cuda.max_memory_allocated(),
                 peak_reserved=torch.cuda.max_memory_reserved(), bounds=info["bounds"],
                 source=sha256(Path(__file__)), rank_code=sha256(Path(rank.__file__)), lease=os.environ["P7_TOKEN"])
    receipt = write_json_exclusive(out/"DONE.json", proof)
    print("PASS", len(reports), round(elapsed, 2), receipt["sha256"], flush=True)


if __name__ == "__main__":
    main()
