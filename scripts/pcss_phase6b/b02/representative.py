"""Phase 6B diagnostic. TRAIN only, CPU, no model or optimizer. Outputs are private."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time
from unittest.mock import patch

from tools.exp18 import data
from tools.exp18.common import digest, require, sha256
from .history import EPOCHS, json_out, roster, table


REFERENCE = "5f9d5dcd1583c0d4de1cb221e9d1e3b0aad6847d20401329ea4d0a6d98eebaf2"
RECIPES = {
    "A0": (.5, .1, 1.),
    "S": (.2, .1, 1.),
    "A2": ((.8, 1.5), .1, 1.),
    "T": (.2, .05, 1.),
    "H": (.2, .1, .5),
}


def configure(dataset, recipe):
    from tools.exp17.engineering.augmentation import _Perspective, _HSV

    def walk(transform):
        yield transform
        for child in getattr(transform, "transforms", ()):
            yield from walk(child)

    pipeline = list(walk(dataset.transforms))
    affine, = [x for x in pipeline if isinstance(x, _Perspective)]
    hsv, = [x for x in pipeline if isinstance(x, _HSV)]
    if recipe == "A0":
        require((affine.scale, affine.translate, hsv.hgain, hsv.sgain, hsv.vgain) == (.5, .1, .015, .7, .4),
                "Pinned recipe differs")
    affine.scale, affine.translate, ratio = RECIPES[recipe]
    hsv.hgain, hsv.sgain, hsv.vgain = (.015 * ratio, .7 * ratio, .4 * ratio)


def observe_segments(original):
    def wrapper(self, instances, cls, w, h):
        # Copy before native area ordering. Observation is absent from trace serialization.
        self.capture.trace.b02_preformat = instances.segments.copy()
        return original(self, instances, cls, w, h)
    return wrapper


def observe_affine(original):
    """Mirror the eight scalar draws on a detached Python RNG without touching the live sequence."""
    def wrapper(self, labels):
        mirror = random.Random(0)
        mirror.setstate(random.getstate())
        draws = tuple(mirror.random() for _ in range(8))
        result = original(self, labels)
        require(random.getstate() == mirror.getstate(), "Native affine RNG call count")
        self.capture.trace.b02_draws = draws
        return result
    return wrapper


def inspect_batch(prepared, evidence, context, lookup, recipe, epoch, step):
    import numpy as np
    from tools.pcss_v04.train_packets import _full_polygons, _polygon_transform
    from .geometry import masks, visibility

    positive, negative, active = prepared.a_regions.pairs()
    by_id = {row["polygon_id"]: j for j, row in enumerate(prepared.native_rows)}
    require(len(by_id) == len(active), "Native anchor alignment")
    eligible = {x.polygon_id for x in prepared.collection.candidates}
    selected = {x.polygon_id: z for x, z in zip(prepared.plan.selected_candidates, evidence["geometry"], strict=True)}
    require(selected.keys() <= eligible <= by_id.keys(), "Sparse pairing order")
    rows, random_draws, residual = [], [], 0.
    x, translate, ratio = RECIPES[recipe]
    lo, hi = x if isinstance(x, tuple) else (1 - x, 1 + x)
    for slot, trace in enumerate(prepared.batch["j2_replay"]):
        sid = context.index.source_for_image(trace.im_file)
        affine, = [v for v in trace.steps if v.operation == "RandomPerspective"]
        hsv, = [v for v in trace.steps if v.operation == "RandomHSV"]
        m = affine.params["M"]
        scale = float(affine.params["scale"])
        require(lo <= scale <= hi and abs(float(m[0][0]) - scale) < 1e-6
                and tuple(hsv.config[k] for k in ("hgain", "sgain", "vgain")) == (.015*ratio, .7*ratio, .4*ratio)
                and affine.config["translate"] == translate, "Observed parameters differ")
        height, width = affine.input_hw
        offset = np.asarray(m) @ [width / 2, height / 2, 1.]
        tx, ty = (offset[:2] / 640. - .5) / translate
        u = trace.b02_draws
        require(scale == lo + (hi-lo)*u[3], "Native scale draw")
        # Matrix and translation are stored as float32. Only their geometric consistency uses a
        # tolerance. Pairing always uses all eight unrounded 53-bit random draws.
        error_px = max(abs((float(tx) - (2*u[6]-1))*640*translate),
                       abs((float(ty) - (2*u[7]-1))*640*translate))
        require(error_px <= .0001, "Effective native offset disagrees with draw")
        residual = max(residual, error_px)
        random_draws.append(dict(source=sid, distribution=u, hsv=hsv.params["uniform_draw"].tolist(),
                                 flips=[bool(v.params["flip"]) for v in trace.steps if v.operation == "RandomFlip"]))
        transform = _polygon_transform(trace, (640, 640))
        full = _full_polygons(trace, context.index.train[sid], (640, 640))
        info = masks(trace, prepared.batch["img"][slot].numpy(), transform)
        for (pid, label, band), keep in zip(lookup[sid], affine.keep, strict=True):
            require((pid in info) == bool(keep), "Format survival")
            result = info.get(pid, {})
            native = by_id.get(pid)
            require(result.get("cells", 0) == (0 if native is None else prepared.native_rows[native]["p3_cells"]),
                    "Native P3 raster order")
            chosen = selected.get(pid, {})
            rows.append(dict(recipe=recipe, epoch=epoch, step=step, slot=slot, source=sid, polygon=pid,
                  label=label, band=band, scale=scale, xfactor=transform[0, 0], yfactor=transform[1, 1],
                  xstart=transform[0, 2], ystart=transform[1, 2], **visibility(full[pid]),
                  keep=int(keep), cells=result.get("cells", 0), effective=result.get("effective", 0),
                  peak=result.get("peak", 0), stride4=result.get("stride4", 0), independent=result.get("independent", 0),
                  stride2=result.get("stride2", 0), cells2=result.get("cells2", 0), effective2=result.get("effective2", 0),
                  peak2=result.get("peak2", 0), color=result.get("color"), texture=result.get("texture"),
                  saturated=result.get("saturated"), positives=0 if native is None else int(positive[native].sum()),
                  negatives=0 if native is None else int(negative[native].sum()),
                  active=int(native is not None and active[native]), trusted=int(pid in context.index.by_polygon),
                  candidate=int(pid in eligible), selected=int(pid in selected),
                  valid=int(chosen.get("ignored_centers", 256) < 256), fg=chosen.get("foreground_centers", 0),
                  valid_centers=chosen.get("valid_centers", 0), ignored=chosen.get("ignored_centers", 0),
                  clipped=int(chosen.get("frame_clipped", False))))
    return rows, digest(random_draws), residual


def one_epoch(context, lookup, assets, geometry, matching, recipe, epoch, refs, draws, out):
    from tools.exp18.replay import prepare_exposure
    from tools.pcss_v04.train_packets import adapt_prepared

    samples, batches = [], []
    assets.items.clear()
    assets.bytes = 0
    data.release_cpu_memory()
    loader = data.new_epoch_loader(context.dataset, epoch - 1, seed=42, horizon=200, numpy_transport=True)
    for i, transported in enumerate(loader):
        batch = data.restore_native_batch(transported)
        base = data.native_evidence(context, batch, epoch=epoch - 1, batch_index=i)
        step = base["step"]
        require(i < 21 and base["images"] == (28 if i == 20 else 32), "Unexpected loader")
        if recipe == "A0":
            require(base["augmented_tensors_sha256"] == refs[str(step)][0], f"A0 native step {step}")
        prep = prepare_exposure(batch, context, matching, epoch=epoch - 1, batch_index=i, decode_n=True,
                                asset_cache=assets, native_geometry=geometry, materialize_n=True)
        packet = adapt_prepared(prep, index=context.index)
        ev = packet["evidence"]
        require(base["augmented_tensors_sha256"] == ev["native_batch_sha256"], "A changed by N")
        if recipe == "A0":
            require(ev["matching_sha256"] == refs[str(step)][1], f"A0 matching step {step}")
        rows, rng, residual = inspect_batch(prep, ev, context, lookup, recipe, epoch, step)
        require(len(rows) == base["raw_targets"] and sum(r["keep"] for r in rows) == base["augmented_targets"],
                "Native label exposure")
        require(draws.setdefault(step, rng) == rng, f"Unpaired random draws {recipe} {step}")
        samples.extend(rows)
        batches.append(dict(**base, draw_sha256=rng, max_translation_error_px=residual, **{k: v for k, v in ev.items() if k != "geometry"}))
        del batch, transported, prep, packet, ev
        data.release_cpu_memory()
        if i == 0:
            print(recipe, epoch, "batch1 verified", flush=True)
    require(len(batches) == 21 and len(samples) == len({r["polygon"] for r in samples}) == 1266
            and set(lookup) == {r["source"] for r in samples}, "TRAIN epoch membership")
    stem = f"{recipe}_E{epoch:03d}"
    table(out / (stem + ".csv"), samples)
    json_out(out / (stem + ".json"), batches)
    return {stem + ext: sha256(out / (stem + ext)) for ext in (".csv", ".json")}


def main():
    from tools.exp18.guards import configure_cpu_environment
    from .observer import ObservedGuard, prepare_font_cache
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--recipes", choices=list(RECIPES), nargs="+", default=list(RECIPES))
    parser.add_argument("--epochs", type=int, choices=EPOCHS, nargs="+", default=EPOCHS)
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("PYTHONHASHSEED") == "42",
            "Use CPU mode with PYTHONHASHSEED=42")
    require(len(set(args.recipes)) == len(args.recipes) and len(set(args.epochs)) == len(args.epochs)
            and ("A0" not in args.recipes or args.recipes[0] == "A0"), "Duplicate or unordered diagnostic")
    out = args.out.resolve()
    require(out.parent == Path("/root/p6final_20261214") and out.name.startswith("b02_")
            and args.reference.resolve().parent.parent == out.parent, "Choose an independent B02 output root")
    out.mkdir(exist_ok=False)
    local, ipc = out / "scratch", out / "ipc"
    configure_cpu_environment(local, ipc=ipc)
    prepare_font_cache(local)
    guard = ObservedGuard((local, ipc, out), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    with guard:
        content = args.reference.read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(content).hexdigest() == REFERENCE, "Historical TRAIN reference identity")
        refs = json.loads(content)
        import cv2
        import numpy as np
        import scipy
        import torch
        from tools.exp18.replay import DecodedAssets
        from tools.exp18.protocol import make_protocol
        from tools.exp18.geometry import native_polygon_area_fraction
        from tools.exp17.engineering.augmentation import _Format, _Perspective
        require(scipy.__version__ == "1.18.0" and np.__version__ == "2.3.2", "Pinned solver")
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        random.seed(42)
        np.random.seed(42)
        torch.random.default_generator.manual_seed(42)
        context = data.build_dataset(data.load_runtime_config(), local / "dataset", horizon=200)
        lookup = roster(context.index.train.values(), context.dataset_root / "labels/base")
        require(len(context.index.by_polygon) == 521, "Trusted polygon count")
        matching = {**make_protocol(200)["matching"], "seed": 42, "expected_scipy_version": scipy.__version__}
        geometry = {r["polygon_id"]: {"source_area_fraction": native_polygon_area_fraction(
                    r["normalized_native_coordinates"])} for src in context.index.train.values() for r in src["native_labels"]}
        assets = DecodedAssets(max_bytes=32 * 1024**2)
        data.prepare_fork_memory()
        files, draws = {}, {}
        with patch.object(_Format, "_format_segments", observe_segments(_Format._format_segments)), \
                patch.object(_Perspective, "get_params", observe_affine(_Perspective.get_params)):
            for recipe in args.recipes:
                configure(context.dataset, recipe)
                for epoch in args.epochs:
                    start = time.monotonic()
                    files.update(one_epoch(context, lookup, assets, geometry, matching, recipe, epoch,
                                           refs, draws, out))
                    print(recipe, epoch, "completed seconds", round(time.monotonic() - start, 1), flush=True)
        context.postcheck()
        assets.postcheck()
        guard.report()
        require(not any(guard.events.values()) and not torch.cuda.is_initialized(), "Unexpected scope")
        json_out(out / "DONE.json", dict(split="train", seed=42, epochs=args.epochs, recipes=args.recipes,
                 definitions=RECIPES, reference=REFERENCE, files=files, scope=dict(guard.events),
                 modules={n: sha256(Path(__file__).with_name(n)) for n in ("history.py","geometry.py","representative.py")}))
    print("CPU TRAIN diagnostic complete", flush=True)


if __name__ == "__main__":
    main()
