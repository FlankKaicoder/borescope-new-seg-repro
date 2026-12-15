"""Independent NumPy-only validation of A01 private probe receipts and paired readouts."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from tools.exp18.common import require, sha256, write_json_exclusive
from . import inputs, rank

MANIFEST = Path(__file__).with_name("manifest.json")
MANIFEST_PIN = "4ea218c04e9c1648561e0229d478133ab8791cef9fc21a21a59ac23d3265ec28"
NANO = "0e00bf3018fe9e9c9bb9ab4704ccbe0d2187fd0e16219de3672e769bd47780c1"
LAYERS = ("L2", "L4", "L6", "L10", "L16", "L19", "fuse", "cv2")
LABELS = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")


def checked(path, pin):
    path = inputs.safe(path)
    require(path.is_file() and sha256(path) == pin, "Receipt mismatch")
    return path


def read(path, pin):
    return json.loads(checked(path, pin).read_bytes())


def rows(path, pin):
    with checked(path, pin).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, data):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    return sha256(path)


def split(root):
    members = rows(root/"private_split.csv", inputs.PROBE["split"])
    population = rows(root/"private_coverage.csv", inputs.PROBE["coverage"])
    assignment = {r["image"]: (r["group"], r["side"]) for r in members}
    fit, held = [{r["group"] for r in members if r["side"] == side} for side in ("fit", "holdout")]
    included = [r for r in population if int(r["fg"]) and int(r["bg"])]
    holdout = [r for r in included if r["side"] == "holdout"]
    require((len(members), len(assignment), len(population), len(included), len(holdout)) ==
            (668, 668, 1266, 1264, 248) and len({r["image"] for r in holdout}) == 132
            and len(fit) == 506 and len(held) == 126 and not fit & held
            and all(assignment[r["image"]] == (r["group"], r["side"]) for r in population), "TRAIN split")
    return holdout


def contribution(data, roster):
    require(len(data) == len(roster) == 248, "Need complete TRAIN holdout")
    table = np.zeros((7, 7), dtype=int)
    vals = defaultdict(list)
    for row, gt in zip(data, roster, strict=True):
        require(all(row[k] == v for k, v in gt.items()), "Changed ROI membership")
        label, pred = int(row["cls"]), int(row["guess"])
        require(0 <= pred < 7 and LABELS[label] == row["label"] and int(row["region_correct"]) == (label == pred),
                "Label readout")
        table[label, pred] += 1
        fg, bg = int(gt["fg"]), int(gt["bg"])
        tp = int(round(fg*float(row["sensitivity"])))
        fp = int(round(bg*(1-float(row["specificity"]))))
        expected = dict(iou=tp/(fg+fp), dice=2*tp/(fg+tp+fp), sensitivity=tp/fg,
                        specificity=1-fp/bg, balanced_fg_bg=.5*(tp/fg+1-fp/bg))
        require(0 <= tp <= fg and 0 <= fp <= bg and all(abs(float(row[k])-x) < 1e-12
                for k, x in expected.items()), "Inconsistent pixel denominators")
        for key, val in expected.items():
            vals[key].append(val)
        vals["correct"].append(int(label == pred))
    class_f1 = 2*np.diag(table)/(table.sum(0)+table.sum(1))
    return table, class_f1, {k: np.asarray(x) for k, x in vals.items()}


def subsets(roster):
    index = defaultdict(list)
    for j, r in enumerate(roster):
        for key in ("all", r["label"], r["label"]+"_"+r["band"],
                    "below_cell" if r["under_cell"] == "True" else "at_least_cell"):
            index[key].append(j)
    return index


def groups(scores, roster, ids):
    buckets = defaultdict(list)
    for j in ids:
        buckets[roster[j]["group"]].append(scores[j])
    return np.asarray([np.mean(buckets[k]) for k in sorted(buckets)])


def summarize(key, layer, detail, data, roster, population):
    note = detail["layers"][layer]
    metric = rank.spectrum(note["eigenvalues"], note["pca_sample"], layer)
    require(all(note[k] == value for k, value in metric.items())
            and note["fit_rois"] == 1016 and note["holdout_rois"] == len(data) == len(roster) == 248
            and note["fit_support"] == rank.SUPPORT, "Inconsistent rank or probe population")
    cka = note["cka"]
    available = note["cka_available"]
    require(set(cka) == ({"COCO", "DINO"} if key == "COCO" else {"COCO", "DINO", "B05"})
            and isinstance(available, bool)
            and all((-1e-10 < value <= 1+1e-10) if available else value is None for value in cka.values()),
            "CKA identities")
    for ref, identity in (("COCO", "COCO"), ("T02_E000", "B05")):
        if key == ref:
            require(available and abs(cka[identity]-1) < 1e-10, "Self CKA")
    main = dict(state=key, layer=layer, **metric, pca_fraction=note["pca_fraction"],
                cka_available=available, cka_coco=cka["COCO"], cka_b05=cka.get("B05"), cka_dino=cka["DINO"])
    if metric["readout"] == rank.MISSING:
        require((key, layer) != ("COCO", "L6") and all(note[k] is None for k in
                ("pca_fraction", "confusion_true_by_pred", "class_f1", "region_macro_f1", "iou", "dice")),
                "An unavailable readout must not contribute a score")
        for row, gt in zip(data, roster, strict=True):
            require(all(row[k] == v for k, v in gt.items()) and all(row[k] == "" for k in rank.OUTCOMES),
                    "Missing prediction must retain exactly the original ROI identity")
        main.update(macro_f1=None, iou=None, group_iou=None, dice=None, balanced=None)
        vals, f1 = None, None
    else:
        confusion, f1, vals = contribution(data, roster)
        eig = np.asarray(note["eigenvalues"])
        require(confusion.tolist() == note["confusion_true_by_pred"]
                and abs(f1.mean()-note["region_macro_f1"]) < 1e-12
                and all(abs(note["class_f1"][name]-value) < 1e-12 for name, value in zip(LABELS, f1, strict=True))
                and all(abs(vals[k].mean()-note[k]) < 1e-12 for k in ("iou", "dice"))
                and 0 < note["pca_fraction"] <= 1.0000001
                and abs(note["pca_fraction"]-eig[-rank.DIM:].sum()/eig.sum()) < 1e-12, "Mismatched probe readout")
        main.update(macro_f1=f1.mean(), iou=vals["iou"].mean(),
                    group_iou=groups(vals["iou"], roster, population["all"]).mean(),
                    dice=vals["dice"].mean(), balanced=vals["balanced_fg_bg"].mean())
    stats = []
    for label, ids in population.items():
        stats.append(dict(state=key, layer=layer, readout=metric["readout"], effective_rank=metric["effective_rank"],
                      subset=label, instances=len(ids), groups=len({roster[j]["group"] for j in ids}),
                      images=len({roster[j]["image"] for j in ids}), scored=len(ids) if vals is not None else 0,
                      class_f1=f1[LABELS.index(label)] if f1 is not None and label in LABELS else None,
                      group_iou=groups(vals["iou"], roster, ids).mean() if vals is not None else None,
                      **{k: vals[k][ids].mean() if vals is not None else None for k in
                         ("iou", "dice", "sensitivity", "specificity", "balanced_fg_bg", "correct")}))
    if vals is not None:
        vals["readout"] = metric["readout"]
    return main, stats, vals


def historical_plan():
    result = [("COCO", "T02_E000", "initial")]
    for task, best in inputs.BEST.items():
        initial = "COCO" if task.startswith("H") else "T02_E000"
        for epoch in sorted({100, best, 200} | ({5, 50} if task in ("T02", "T06") else set())):
            result.append((initial, f"{task}_E{epoch:03d}", "initial_to_state"))
    for a, b in (("H0", "H1"), ("H1", "H2"), ("H0", "H2"), ("T02", "T04"), ("T04", "T05"),
                 ("T02", "T05"), ("T06", "T07"), ("T07", "T08"), ("T06", "T08"),
                 ("H0", "T02"), ("H1", "T04"), ("H2", "T05")):
        for span in ("e100", "best", "last"):
            p, q = [inputs.BEST[k] if span == "best" else 100 if span == "e100" else 200 for k in (a, b)]
            result.append((f"{a}_E{p:03d}", f"{b}_E{q:03d}", span))
    return result


def paired(values, roster, population, plan):
    out = []
    for a, b, span in plan:
        for layer in LAYERS:
            base, candidate = values[a, layer], values[b, layer]
            for subset in ("all", "Burn", "Crack", "corrosion", "Burn_tiny", "corrosion_large"):
                ids = population[subset]
                record = dict(reference=a, candidate=b, span=span, layer=layer, subset=subset, instances=len(ids),
                              groups=len({roster[j]["group"] for j in ids}),
                              reference_readout=base["readout"] if base is not None else rank.MISSING,
                              candidate_readout=candidate["readout"] if candidate is not None else rank.MISSING)
                if base is None or candidate is None:
                    out.append(dict(**record, scored=0, iou_pp=None, group_mean_pp=None, group_median_pp=None,
                                    groups_better=None, groups_worse=None, loo_min_pp=None, loo_max_pp=None,
                                    class_hit_pp=None))
                    continue
                gap = candidate["iou"]-base["iou"]
                means = groups(gap, roster, ids)
                loo = (means.sum()-means)/(len(means)-1) if len(means) > 1 else None
                out.append(dict(**record, scored=len(ids), iou_pp=100*gap[ids].mean(), group_mean_pp=100*means.mean(),
                    group_median_pp=100*np.median(means), groups_better=int((means > 1e-9).sum()),
                    groups_worse=int((means < -1e-9).sum()), loo_min_pp=100*loo.min() if loo is not None else None,
                    loo_max_pp=100*loo.max() if loo is not None else None,
                    class_hit_pp=100*(candidate["correct"]-base["correct"])[ids].mean()))
    return out


def reduce(root, pin, out, reference):
    result = read(root/"DONE.json", pin)
    require(result["status"] == "PASS_TRAIN_FROZEN" and result["manifest"] == MANIFEST_PIN
            and result["split"] == "TRAIN" and result["updates"] == result["test"] == result["val"] == 0
            and result["inputs"] == inputs.PROBE and result["teacher"]["valid_patch_count"] == 731991
            and set(result["layers"]) == set(LAYERS)
            and result["rank_code"] == sha256(Path(rank.__file__)), "Frozen probe only")
    spec = read(MANIFEST, MANIFEST_PIN)
    roster = split(root)
    nano = rows(reference/"private_nano.csv", NANO)
    old_table, _, old = contribution(nano, roster)
    population = subsets(roster)
    wanted = {"COCO": inputs.PROBE["nano"]}
    wanted.update({k.removesuffix(".pt").replace("/", "_"): v["sha256"] for k, v in spec["checkpoints"].items()})
    require(set(result["states"]) == set(wanted), "Unexpected state set")
    values, overall, summary, subgroups = {}, [], [], []
    for key in wanted:
        detail = read(root/(key+".json"), result["states"][key])
        require(detail["name"] == key and detail["file"] == wanted[key] and set(detail["layers"]) == set(LAYERS)
                and detail["role"] == ("INITIAL" if key == "COCO" else "MASTER")
                and all(re.fullmatch("[0-9a-f]{64}", detail[z]) for z in ("frozen", "state"))
                and all(-1 <= detail[z] <= 1 for z in ("held_cosine", "held_group_cosine", "all_cosine")),
                "Frozen state identity")
        if key == "T02_E000":
            require(detail["state"] == "2e972d1055f7ab703d9cd428e2c25faf81f98f04be1023bed7723e000777d71f",
                    "Unexpected B05 initial state")
        overall.append({z: detail[z] for z in ("name", "file", "state", "frozen", "role", "held_cosine",
                                              "held_group_cosine", "all_cosine", "layout_max_abs_cosine",
                                              "layout_mean_abs_cosine", "extraction_seconds", "seconds")})
        cases = rows(root/("private_"+key+".csv"), detail["predictions"])
        require(len(cases) == 248*len(LAYERS) and set(r["layer"] for r in cases) == set(LAYERS), "ROI count")
        for layer in LAYERS:
            data = [r for r in cases if r["layer"] == layer]
            main, stats, scores = summarize(key, layer, detail, data, roster, population)
            values[key, layer] = scores
            if key == "COCO" and layer == "L6":
                require(detail["layers"][layer]["confusion_true_by_pred"] == old_table.tolist()
                        and np.allclose(scores["iou"], old["iou"], atol=1e-12, rtol=0), "B05 Nano parity")
            summary.append(main)
            subgroups.extend(stats)
    diffs = paired(values, roster, population, historical_plan())
    require(not out.exists() and out.resolve() == out and not out.is_relative_to(root)
            and not out.is_relative_to(reference), "Fresh separate publication directory")
    out.mkdir(parents=True)
    hashes = {}
    for name, records in (("states", overall), ("probes", summary), ("subsets", subgroups), ("paired", diffs)):
        hashes[name] = write(out/(name+".csv"), records)
    flags = {label: [f"{r['state']}/{r['layer']}" for r in summary if r["readout"] == label]
             for label in (rank.MISSING, rank.WEAK)}
    absent = len(flags[rank.MISSING])
    proof = dict(status="PASS_A01_FROZEN_TRAIN", source=pin, states=len(wanted), probes=len(summary),
                 rank_code=result["rank_code"], flagged=flags, scored_probes=len(summary)-absent,
                 scored_rows=248*(len(summary)-absent), missing_pairs=sum(r["scored"] == 0 for r in diffs),
                 missing_cka=[f"{r['state']}/{r['layer']}" for r in summary if not r["cka_available"]],
                 manifest=MANIFEST_PIN, tables=hashes, held_rois=248, fit_rois=1016, held_groups=126, fit_groups=506,
                 sample_rows=248*len(summary), inputs=inputs.PROBE, bounds=result["bounds"], updates=0,
                 gpu_lease=result["lease"], peak_allocated=result["peak_allocated"],
                 peak_reserved=result["peak_reserved"], wall_seconds=result["wall_seconds"],
                 server_code=result["source"], local_code=sha256(Path(__file__)))
    print("PASS", write_json_exclusive(out/"AUDIT.json", proof)["sha256"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "reference"):
        cli.add_argument("--"+name, required=True, type=Path)
    cli.add_argument("--done-sha", required=True)
    args = cli.parse_args()
    reduce(inputs.safe(args.root.absolute()), args.done_sha, args.out.absolute(), inputs.safe(args.reference.absolute()))


if __name__ == "__main__":
    main()
