"""Publish aggregate-only comparisons from authenticated L1 outputs in a fresh destination."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from tools.exp18.common import require, sha256
from .history import EPOCHS, table, json_out
from .isolation import WEIGHTS, FEATURES, PROBES, FIXTURES
from .layouts import sources
from .representative import RECIPES, REFERENCE


def convert(value):
    if value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return value
    require(math.isfinite(number), "Nonfinite output")
    return int(number) if number.is_integer() else number


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{k: (v if k in {"source", "polygon"} else convert(v)) for k, v in row.items()}
                for row in csv.DictReader(stream)]


def med(rows, col):
    values = [r[col] for r in rows if r[col] is not None]
    return median(values) if values else None


def receipt(path, files):
    doc = json.loads(path.read_bytes())
    require(doc["split"] == "train" and not any(doc["scope"].values()) and set(doc["files"]) == set(files),
            "Output scope or manifest membership")
    for file in sorted(files):
        require(sha256(path.parent / file) == doc["files"][file], "Changed result file")
    mapping = json.loads((Path(__file__).resolve().parents[3] /
                          "results/pcss_phase6b/b02/runtime_modules.json").read_bytes())
    modules = doc.get("modules", doc.get("sources"))
    for name, pin in modules.items():
        require(name in mapping and Path(name).name == name, "Unexpected module")
        current = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
        expected = mapping[name]
        repo = hashlib.sha256(current).hexdigest()
        suffix = expected["extra_final_lf"]
        require(suffix in (0, 1), "Unknown newline count")
        runtime = hashlib.sha256(current + b"\n"*suffix).hexdigest()
        require(repo == expected["repository_lf_sha256"] and runtime == expected["runtime_lf_sha256"]
                and pin in (runtime, repo),
                "Different diagnostic implementation " + name)
    return doc


def aggregate(rows, **meta):
    visible = [r for r in rows if r["visibility"] is not None]
    kept = [r for r in rows if r["keep"]]
    pool = [r for r in kept if r["cells"]]
    native = sum(r["stride4"] for r in kept)
    solo = sum(r["independent"] for r in kept)
    return dict(**meta, exposures=len(rows), polygons=len({r["polygon"] for r in rows}),
          groups=len({r["group"] for r in rows}), filtered=len(rows)-len(kept), raw_area_invalid=len(rows)-len(visible),
          fully_missing=sum(r["visibility"] <= 1e-6 for r in visible),
          partial=sum(1e-6 < r["visibility"] < .999999 for r in visible),
          lt_half=sum(r["visibility"] < .5 for r in visible), below_2px=sum(r["short_edge"] < 2 for r in visible),
          retained=len(kept), zero=len(kept)-len(pool), single=sum(r["cells"] == 1 for r in pool),
          effective_lt2=sum(r["effective"] < 2 for r in pool), effective_median=med(pool, "effective"),
          cells_median=med(pool, "cells"), peak_median=med(pool, "peak"), active=sum(r["active"] for r in pool),
          no_positive=sum(not r["positives"] for r in pool), no_negative=sum(not r["negatives"] for r in pool),
          positives=sum(r["positives"] for r in pool), negatives=sum(r["negatives"] for r in pool),
          trusted=sum(r["trusted"] for r in rows), candidates=sum(r["candidate"] for r in pool),
          selected=sum(r["selected"] for r in pool), valid=sum(r["valid"] for r in pool),
          with_fg=sum(r["fg"] > 0 for r in pool), clipped_roi=sum(r["clipped"] for r in pool),
          selected_polygons=len({r["polygon"] for r in pool if r["selected"]}),
          total_centers=256*sum(r["selected"] for r in pool), valid_centers=sum(r["valid_centers"] for r in pool),
          ignored_centers=sum(r["ignored"] for r in pool), fg_centers=sum(r["fg"] for r in pool),
          overlap_rows=sum(r["stride4"] < r["independent"] for r in kept), overlap_pixels_lost=solo-native,
          total_solo_pixels=solo, zero_solo=sum(not r["independent"] for r in kept),
          zero_stride2=sum(not r["cells2"] for r in kept), single_stride2=sum(r["cells2"] == 1 for r in kept),
          effective2_median=med([r for r in kept if r["cells2"]], "effective2"),
          recovered_stride2=sum(not r["cells"] and bool(r["cells2"]) for r in kept),
          lost_stride2=sum(r["cells"] > 0 and not r["cells2"] for r in kept))


def compare(a, b, **meta):
    require(len(a) == len(b) and all((l["step"], l["slot"], l["polygon"]) == (r["step"], r["slot"], r["polygon"])
                                    for l, r in zip(a, b)), "Unpaired exposure order")
    shared = [(l, r) for l, r in zip(a, b) if l["cells"] and r["cells"]]
    unit_delta = Counter()
    for l, r in zip(a, b):
        unit_delta[l["group"]] += r["keep"] - l["keep"]
    avg = [r["effective"] - l["effective"] for l, r in shared]
    return dict(**meta, exposures=len(a), groups=len(unit_delta),
                groups_gain=sum(v > 0 for v in unit_delta.values()), groups_loss=sum(v < 0 for v in unit_delta.values()),
                recovered=sum(l["keep"] < r["keep"] for l, r in zip(a, b)),
                lost=sum(l["keep"] > r["keep"] for l, r in zip(a, b)),
                shared_poolable=len(shared), eff_median_delta=median(avg) if avg else None,
                single_to_multi=sum(l["cells"] == 1 and r["cells"] > 1 for l, r in shared),
                multi_to_single=sum(l["cells"] > 1 and r["cells"] == 1 for l, r in shared),
                anchor_gain=sum(l["active"] < r["active"] for l, r in zip(a, b)),
                anchor_loss=sum(l["active"] > r["active"] for l, r in zip(a, b)))


def colour(a, b, tag):
    output = []
    require(all(all(l[k] == r[k] for k in l if k not in {"recipe", "color", "texture", "saturated", "selected",
          "fg", "valid", "valid_centers", "ignored", "clipped"}) for l, r in zip(a, b, strict=True)), "HSV geometry")
    for field in ("color", "texture", "saturated"):
        pairs = [(l[field], r[field]) for l, r in zip(a, b) if l[field] is not None and r[field] is not None]
        if not pairs:
            continue
        delta = [y-x for x, y in pairs]
        output.append(dict(tag=tag, field=field, pairs=len(delta), native=median([x for x, _ in pairs]),
                          half=median([y for _, y in pairs]), paired_delta=median(delta),
                          higher=sum(x > 0 for x in delta), lower=sum(x < 0 for x in delta),
                          mean_change=sum(delta)/len(delta)))
    return output


def cpu(folder, lookup, out, reference):
    files = [f"{k}_E{e:03d}.{ext}" for k in RECIPES for e in EPOCHS for ext in ("json", "csv")]
    doc = receipt(folder / "DONE.json", files)
    require(doc["reference"] == REFERENCE and doc["epochs"] == list(EPOCHS) and doc["seed"] == 42
            and doc["recipes"] == list(RECIPES) and doc["definitions"] == json.loads(json.dumps(RECIPES)), "Recipe")
    raw = reference.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == REFERENCE, "A0 reference")
    refs = json.loads(raw)
    strata, epochs, hashes = defaultdict(list), [], {}
    historical = {r["epoch"]:r for r in read(Path(__file__).resolve().parents[3] /
                                           "results/pcss_phase6b/b02/paired_h200_check.csv")}
    validation = []
    for recipe in RECIPES:
        for epoch in EPOCHS:
            stem = f"{recipe}_E{epoch:03d}"
            rows = read(folder / (stem+".csv"))
            batches = json.loads((folder / (stem+".json")).read_bytes())
            require(len(rows) == len(lookup) == 1266 and {r["polygon"] for r in rows} == set(lookup)
                    and len(batches) == 21 and sum(v["images"] for v in batches) == 668, "Train population")
            for v in batches:
                step = v["step"]
                require(v["epoch"] == epoch and v["native_batch_sha256"] == v["augmented_tensors_sha256"]
                        and hashes.setdefault(step, v["draw_sha256"]) == v["draw_sha256"]
                        and v["max_translation_error_px"] <= .0001, "Unmatched batch")
                if recipe == "A0":
                    require([v["native_batch_sha256"], v["matching_sha256"]] == refs[str(step)], "A0 digest")
            for r in rows:
                info = lookup[r["polygon"]]
                require((r["source"], r["band"], r["label"], r["epoch"], r["recipe"]) ==
                        (info["sid"], info["band"], info["label"], epoch, recipe), "Exposure binding")
                r["group"] = info["unit"]
                for tag in info["tags"]:
                    strata[recipe, tag].append(r)
            summary = aggregate(rows, recipe=recipe, epoch=epoch)
            for k, field in (("selected", "selected_pair_count"), ("with_fg", "foreground_survival_count"),
                             ("valid", "valid_pair_count"), ("retained", "augmented_targets")):
                require(summary[k] == sum(v[field] for v in batches), "Native closure")
            if recipe in ("A0","S"):
                check = historical[epoch]
                if recipe == "A0":
                    require(all(summary[k] == check[t] for k, t in (("filtered","removed"),("zero","zero"),
                            ("single","single"),("active","active"),("positives","positive"),("negatives","negative"))),
                            "Archived A0 and representative native anchors differ")
                tag = recipe.lower()
                pair = {f"delta_{key}":summary[key] - check[f"{tag}_{metric}"] for key,metric in
                        (("fully_missing","none"),("lt_half","lt_half"),("partial","partial"))}
                pair["delta_lt64"] = sum(r["visible_px"] < 64 for r in rows)-check[f"{tag}_lt64"]
                validation.append(dict(recipe=recipe, epoch=epoch, **pair))
            epochs.append(dict(**summary, n_images=sum(v["normal_image_count"] for v in batches),
                          peak_images=max(v["normal_image_count"] for v in batches),
                          peak_roi=max(v["selected_pair_count"] for v in batches),
                          active_batches=sum(v["valid_pair_count"] > 0 for v in batches),
                          translation_error_px=max(v["max_translation_error_px"] for v in batches)))
    require(len(hashes) == 105, "Representative steps")
    tags = sorted({tag for _, tag in strata})
    table(out / "representative.csv", [aggregate(strata[k, tag], recipe=k, tag=tag) for k in RECIPES for tag in tags])
    table(out / "per_epoch.csv", epochs)
    table(out / "h200_geometry_checks.csv", validation)
    table(out / "paired.csv", [compare(strata[a, tag], strata[b, tag], base=a, recipe=b, tag=tag)
        for a, b in (("A0", "S"), ("A0", "A2"), ("S", "A2"), ("S", "T"), ("S", "H")) for tag in tags])
    table(out / "hsv.csv", [record for tag in tags for record in colour(strata["S", tag], strata["H", tag], tag)])
    json_out(out / "cpu_receipt.json", dict(manifest_sha256=sha256(folder / "DONE.json"), **doc))


def features(rows, **tags):
    joined = [r for r in rows if r["feature_cos"] is not None]
    return dict(**tags, exposures=len(rows), unique_polygons=len({r["polygon"] for r in rows}),
          groups=len({r["group"] for r in rows}), positive=sum(r["positives"] for r in rows),
          negative=sum(r["negatives"] for r in rows), anchors=sum(r["active"] for r in rows),
          positive_cont=sum(r["positives_cont"] for r in rows), negative_cont=sum(r["negatives_cont"] for r in rows),
          anchors_cont=sum(r["active_cont"] for r in rows),
          zero=sum(not r["cells"] for r in rows), zero_cont=sum(not r["cells_cont"] for r in rows),
          single=sum(r["cells"] == 1 for r in rows), single_cont=sum(r["cells_cont"] == 1 for r in rows),
          shared=len(joined), median_effective=med(joined, "effective"), median_cont=med(joined, "effective_cont"),
          median_tv=med(joined,"tv"), median_tv_independent=med(joined,"tv_independent"),
          median_feature_cos=med(joined,"feature_cos"), median_embedding_cos=med(joined,"embedding_cos"),
          min_feature_cos=min((r["feature_cos"] for r in joined), default=None),
          min_embedding_cos=min((r["embedding_cos"] for r in joined), default=None),
          median_positive_delta=med(joined,"positive_delta"), median_negative_delta=med(joined,"negative_delta"),
          positive_up=sum(r["positive_delta"] is not None and r["positive_delta"] > 0 for r in joined),
          positive_down=sum(r["positive_delta"] is not None and r["positive_delta"] < 0 for r in joined),
          affected_overlap=sum(r["area_cont"] < r["area_independent"] - 1e-5 for r in rows))


def gpu(folder, lookup, out, arm):
    result = "isolated_steps.csv" if arm == "j0" else "features.csv"
    path = folder / "GPU.json"
    part = json.loads(path.read_bytes())["part"]
    expected = [arm+"_diagnostics.json", result] if part == arm else [
        "j0_diagnostics.json", "j1_diagnostics.json", "isolated_steps.csv", "features.csv"]
    doc = receipt(path, expected)
    require(doc["fixture_sha256"] == FIXTURES and doc["checkpoints"] == json.loads(json.dumps(WEIGHTS))
            and doc["part"] in ("all", arm), "GPU identity")
    report = json.loads((folder / (arm+"_diagnostics.json")).read_bytes())
    rows = read(folder / result)
    clips, vjps = [], []
    for z in report["steps"]:
        source = z["source"]
        step = z["step"]
        require(step in PROBES and z["criterion"]["updates"] == (0 if source == "coco" else WEIGHTS[source][0])
                and z["postclip"]["joint"] <= 10.0001 and z["amp_scale"] == 1., "GPU diagnostic")
        require(source == "coco" or z["state_before"] == WEIGHTS[source][2], "Unexpected checkpoint")
        conv = z["precision"]["cv2_calls"][0]["conv_fp32"]
        clips.append(dict(source=source, step=step, preclip=z["preclip"]["joint"], postclip=z["postclip"]["joint"],
                      loss=z["loss"], supcon=z["supcon"], criterion_o2m=z["criterion"]["o2m"],
                      cv2_outside_fp16_range=conv["outside_fp16_range"], peak_graph_bytes=z["peak_allocated"],
                      native_sha256=z["native"], master_sha256=z["state_before"]))
        for name, metrics in z["gradients"]["domains"].items():
            vjps.append(dict(source=source, step=step, domain=name, yolo=metrics["components"]["yolo"]["l2"],
                              supcon=metrics["components"]["supcon"]["weighted_l2"],
                              supcon_to_native=metrics["weighted_over_yolo"]["supcon"],
                              cosine=metrics["cosines"]["yolo_supcon"]))
    require(len(clips) == len(PROBES)*(2 if arm == "j0" else 1), "Incomplete VJP probes")
    table(out / f"{arm}_gradients.csv", vjps)
    table(out / f"{arm}_probes.csv", clips)
    if arm == "j0":
        require(len(rows) == 9 * len(PROBES) * 5, "Unexpected trial count")
        by_arm = defaultdict(list)
        for r in rows:
            by_arm[(r["source"], r["optimizer"], r["moment_steps"], r["rate"], r["domain"])].append(r)
        require(all({z["step"] for z in rr} == set(PROBES) for rr in by_arm.values()), "Optimizer inputs")
        table(out / "isolated_steps.csv", rows)
        table(out / "optimizer_summary.csv", [dict(source=s, optimizer=o, moment_steps=m, rate=lr, domain=d,
              n=len(rr), median_preclip=med(rr, "preclip"), median_relative=med(rr, "relative"),
              min_relative=min(r["relative"] for r in rr), max_relative=max(r["relative"] for r in rr),
              median_cosine=med(rr, "cosine_to_descent")) for (s, o, m, lr, d), rr in sorted(by_arm.items())])
    else:
        by_tag = defaultdict(list)
        for r in rows:
            info = lookup[r["polygon"]]
            require((r["label"], r["band"]) == (info["label"], info["band"]), "TRAIN feature join")
            r["group"] = info["unit"]
            tags = list(info["tags"])
            if r["overlap"]:
                tags.append("overlap")
            if r["area_cont"] < r["area_independent"] - 1.e-5:
                tags.append("occluded")
            for tag in tags:
                by_tag[tag].append(r)
        require({r["step"] for r in rows} == set(FEATURES), "Incomplete feature probes")
        table(out / "supcon.csv", [features(rr, tag=tag) for tag, rr in sorted(by_tag.items())])
        by_step = []
        for v in report["frozen_features"]:
            group = [r for r in rows if r["step"] == v["step"]]
            require(len(group) == len({r["polygon"] for r in group})
                    and sum(r["cells"] > 0 for r in group) == v["native_count"]
                    and sum(r["cells_cont"] > 0 for r in group) == v["cont_count"], "Feature membership")
            losses = v["same_rows_losses"]
            by_step.append(dict(step=v["step"], exposures=len(group), native_count=v["native_count"],
                          cont_count=v["cont_count"], same_rows=v["equal_rows"],
                          max_replication_error=v["max_native_embedding_difference"],
                          loss=losses[0] if losses else None, loss_cont=losses[1] if losses else None))
        table(out / "supcon_batches.csv", by_step)
    json_out(out / (arm+"_receipt.json"), dict(manifest_sha256=sha256(path), **doc))
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--j0", type=Path)
    parser.add_argument("--j1", type=Path)
    args = parser.parse_args()
    require(args.cpu or args.j0 or args.j1, "Select an authenticated input")
    require(all(p is None or not args.output.resolve().is_relative_to(p.resolve())
                for p in (args.cpu, args.j0, args.j1)), "Use an independent destination")
    lookup = {r["pid"]: r for records in sources(args.source.resolve()).values() for r in records}
    if args.cpu:
        require(args.reference, "Expected historical replay reference")
        cpu(args.cpu, lookup, args.output, args.reference)
    if args.j0:
        gpu(args.j0, lookup, args.output, "j0")
    if args.j1:
        gpu(args.j1, lookup, args.output, "j1")
