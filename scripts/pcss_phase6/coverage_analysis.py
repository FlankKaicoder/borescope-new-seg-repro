"""Phase 6A PCSS audit. No model or validation inputs are used."""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from coverage_steps import LEDGERS, check, sha
from coverage_pairs import TRAIN, CATALOGUE, ANCHOR, CONFIG

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.exp14.a11_full_eval import polygon_metadata, size_bin, SIZE_NAMES

CLASSES = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
AUX = (0, 1, 2, 3, 4, 6)
PINS = {
    "runtime": CONFIG, "train": TRAIN, "catalogue": CATALOGUE, "anchors": ANCHOR,
    "weights": "81a90fb5e468cd426c2976c97bba0eef7c89e3c495a8325674fda2af9cc17abe",
    "train_probe": "4c69b02c6a37c3a581f3f553d3b52fead0ff118f66f27b6c3c5171df48fa5216",
    "seed42_geometry": "3c595741fcad9c45af89cc0ac9c6db0e420d61118dfb2c0e0fe24b5ef92077b7",
    "seed42_plan": "0af9af4c63302c4463f4c53ced05d358856275c24ba1a78beeeade6e5b00d7f5",
    "seed142_replay": "5e841d4515bab0d7e3bb223cba0b31f45b7e1a7d687843ad1185f1ad363bb536",
    **{k: v[1] for k, v in LEDGERS.items()}
}


def checked(path, key):
    data = path.read_bytes()
    check(sha(data) == PINS[key], "Input SHA256 differs " + key)
    return data


def table(data):
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig")))


def output(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inputs(args):
    records = [json.loads(line) for line in (args.pairs / "geometry.jsonl").read_bytes().splitlines()]
    population = {r["polygon_id"]: r for r in records}
    check(len(records) == len(population) == 1266 and sum("view" in r for r in records) == 497, "TRAIN counts")
    native = json.loads(checked(args.train / "train.json", "train"))
    probe = {(r["image_id"], int(r["polygon_ordinal"])): r for r in table(checked(args.probe, "train_probe"))}
    check(len(probe) == 1266 and all(r["split"] == "train" for r in native["sources"]), "TRAIN provenance")
    for src in native["sources"]:
        i = src["source_id"]
        check(i.isdigit(), "Unsafe source")
        label = args.train / "train" / (i + ".txt")
        check(sha(label.read_bytes()) == src["label_sha256"], "TRAIN label")
        meta = polygon_metadata(label, *src["source_size"])
        for j, (item, cls, area) in enumerate(zip(src["native_labels"], meta["classes"], meta["areas"], strict=True)):
            r, p = population[item["polygon_id"]], probe[i, j]
            check(r["image_id"] == i and r["ordinal"] == j and r["group"] == src["group_id"]
                  and int(p["class_id"]) == r["class_id"] == cls == item["class_id"], "Polygon identity")
            r.update(area640=float(p["polygon_area_px2_640"]), raster_fraction=area, band=size_bin(area),
                     exposure42=0, exposure142=0, bins=0, foreground=0, incomplete_support=0,
                     class_name=CLASSES[cls])
    for r in records:
        if "view" in r:
            check(r["fg_n"] and r["bg_n"] and r["n_shift"] >= 1024, "Missing local support")
            gain = r["mae_zero"] - r["mae_best"]
            r.update(shift_gain=gain, shift_screen=gain >= 1 and gain >= .10*r["mae_zero"],
                     delta_mae=r["fg_mae"] - r["bg_mae"])
    return population


def replay42(args, population):
    geometry = defaultdict(list)
    for v in table(checked(args.c5 / "SHUFFLE_GEOMETRY_PRIVATE.csv", "seed42_geometry")):
        # Read the original recipient side only. Counterfactual donor fields are excluded.
        key = v["recipient_polygon"]
        r = population[key]
        check(v["recipient_n_sha256"] == r["n_sha256"] and int(v["class_id"]) == r["class_id"]
              and v["recipient_group"] == r["group"] and "view" in r, "Seed42 pair identity")
        r["exposure42"] += 1
        r["bins"] += int(v["supervised_bins"])
        r["foreground"] += int(v["foreground_bins"])
        r["incomplete_support"] += int(v["true_footprint_invalid"])
        check(0 < int(v["foreground_bins"]) <= int(v["supervised_bins"]) <= 256, "Invalid local grid")
        geometry[int(v["step"])].append(r["class_id"])
    rows = []
    for j, line in enumerate(checked(args.c5 / "SHUFFLE_REPLAY_PLAN.jsonl", "seed42_plan").splitlines(), 1):
        v = json.loads(line)
        cls = geometry[j]
        check(v["step"] == j and len(cls) == v["matched_roi_count"], "Seed42 schedule")
        rows.append((v["native_batch_sha256"], v["trace_sha256"], v["matching_sha256"], v["target_bytes_sha256"],
                     v["normal_replay_sha256"], v["normal_image_count"], [cls.count(c) for c in AUX]))
    ledger = REPO / "results/exp18_cpu/storage_v2/coverage/partner_diversity_by_anchor.csv"
    anchors = list(table(checked(ledger, "anchors")))
    check({k for k, r in population.items() if r["trusted"]} == {v["polygon_id"] for v in anchors}, "Catalogue")
    for v in anchors:
        r = population[v["polygon_id"]]
        check(r["exposure42"] == int(v["aux_exposures"]), "Anchor count mismatch")
        r["eligible42"] = int(v["K_exposures"])
    return rows


def replay142(args, population):
    epochs, eligible = {}, Counter()
    with tarfile.open(fileobj=io.BytesIO(checked(args.replay, "seed142_replay")), mode="r:gz") as tar:
        for member in tar:
            if member.isfile() and member.name.startswith("p4replay_seed142_20261208/epochs/epoch_") and member.name.endswith(".jsonl.gz"):
                epochs[member.name] = gzip.decompress(tar.extractfile(member).read()).splitlines()
    check(len(epochs) == 200, "Seed142 epochs")
    rows = []
    for e, name in enumerate(sorted(epochs), 1):
        check(len(epochs[name]) == 21, "Seed142 batch count")
        for line in epochs[name]:
            v = json.loads(line)
            native, aux = v["native"], v["auxiliary"]
            check(native["epoch"] == e and native["step"] == len(rows)+1, "Seed142 order")
            cls = []
            eligible.update({int(c): n for c, n in aux["candidate_by_class"].items()})
            for p in aux["true_pairs"]:
                r = population[p["polygon_id"]]
                check(p["n_sha256"] == r["n_sha256"] and p["class_id"] == r["class_id"]
                      and p["source_group_id"] == r["group"] and p["has_supervision"], "Seed142 pair identity")
                cls.append(p["class_id"])
                r["exposure142"] += 1
            check(len(cls) == aux["foreground_roi_count"] == aux["valid_roi_count"] == aux["matched_roi_count"],
                  "Seed142 supervision")
            rows.append((native["augmented_tensors_sha256"], v["trace_sha256"], aux["matching_sha256"],
                         aux["roi_target_sha256"], aux["n_replay_sha256"], aux["normal_images"],
                         [cls.count(c) for c in AUX]))
    return rows, eligible


def verify_steps(args, schedules):
    result, totals, coefficients = [], {}, {}
    path = REPO / "results/pcss_v04/class_weights_20261129/weights.json"
    weights = json.loads(checked(path, "weights"))["weights_by_class"]
    for name in LEDGERS:
        seed = 142 if name == "y11_142" else 42
        steps = checked(args.steps / (name + ".jsonl"), name).splitlines()
        check(len(steps) == 4200, "Step count")
        n, active, counts, coeff = 0, 0, Counter(), Counter()
        for j, (line, identity) in enumerate(zip(steps, schedules[seed], strict=True), 1):
            r = json.loads(line)
            actual = tuple(r[k] for k in ("native_batch_sha256", "trace_sha256", "matching_sha256", "roi_target_sha256",
                                          "n_replay_sha256", "normal_images", "class_exposures"))
            check(identity == actual and r["class_exposures"] == r["selected_class_exposures"]
                  and sum(r["class_exposures"]) == r["active_rois"], f"Replay mismatch {name} {j}")
            active += int(r["active_rois"] > 0)
            n += r["normal_images"]
            check(j == r["step"] == r["ema_updates"] and r["adamw_calls"] == 1 and r["amp_skips"] == 0
                  and r["decoder_updates"] == active, "Update clock")
            for c, count in zip(AUX, r["class_exposures"], strict=True):
                counts[c] += count
                if count:
                    coeff[c] += count * weights[CLASSES[c]] / r["active_rois"]
        check(seed not in totals or totals[seed] == counts, "Repeated Seed42 differs")
        totals[seed], coefficients[seed] = counts, coeff
        result.append(dict(arm=name, seed=seed, steps=len(steps), active_steps=active, n_images=n,
                           selected=sum(counts.values()), active=sum(counts.values()),
                           **{label: counts[c] for c, label in enumerate(CLASSES)}))
    return result, totals, coefficients, weights

def pct(n, d):
    return round(100*n/d, 4) if d else None


def q(rows, field, quantile=.5):
    return round(float(np.quantile([r[field] for r in rows], quantile)), 5) if rows else None


def summarize(data, totals, coefficients, weights, eligible):
    coverage, scales, shape, support = [], [], [], []
    for c, name in enumerate(CLASSES):
        all_c = [r for r in data if r["class_id"] == c]
        chosen = [r for r in all_c if r["exposure42"]]
        n = sum(r["exposure42"] for r in chosen)
        trusted = [r for r in all_c if r["trusted"]]
        for seed in (42, 142):
            key = "exposure" + str(seed)
            seen = [r for r in all_c if r[key]]
            observed = sum(r[key] for r in seen)
            check(observed == totals[seed][c], "Step to cohort reconciliation")
            candidates = sum(r["eligible42"] for r in trusted) if seed == 42 else eligible[c]
            coverage.append(dict(seed=seed, label=name, train=len(all_c), trusted=len(trusted), selected=len(seen),
                                 pct_trusted=pct(len(trusted), len(all_c)), pct_selected=pct(len(seen), len(all_c)),
                                 images=len({r["image_id"] for r in seen}), groups=len({r["group"] for r in seen}),
                                 eligible_exposures=candidates, active_exposures=observed,
                                 selected_pct_of_eligible=pct(observed, candidates),
                                 exposure_p10=q(seen, key, .1), exposure_median=q(seen, key), exposure_p90=q(seen, key, .9),
                                 raw_share_pct=pct(observed, sum(totals[seed].values())), instance_weight=weights.get(name),
                                 normalized_coefficient_pct=pct(coefficients[seed][c], sum(coefficients[seed].values()))))
        bins = sum(r["bins"] for r in chosen)
        fg = sum(r["foreground"] for r in chosen)
        bad = sum(r["incomplete_support"] for r in chosen)
        support.append(dict(label=name, exposures=n, supervised_bins=bins, ignored=256*n-bins, foreground=fg,
                            partial_support=bad, supervised_pct=pct(bins,256*n), foreground_pct=pct(fg,bins),
                            partial_pct=pct(bad,bins)))
        cut = float(np.quantile([r["area640"] for r in all_c], .1))
        for band in (*SIZE_NAMES, "within_class_p10_640"):
            rows = [r for r in all_c if (r["area640"] <= cut if band == "within_class_p10_640" else r["band"] == band)]
            scales.append(dict(label=name, band=band, p10_640=cut if band == "within_class_p10_640" else None,
                               train=len(rows), trusted=sum(r["trusted"] for r in rows),
                               selected42=sum(r["exposure42"]>0 for r in rows),
                               exposures42=sum(r["exposure42"] for r in rows),
                               selected142=sum(r["exposure142"]>0 for r in rows),
                               exposures142=sum(r["exposure142"] for r in rows)))
        groups = dict(selected42=chosen, other42=[r for r in all_c if not r["exposure42"]],
                      trusted_unused42=[r for r in trusted if not r["exposure42"]],
                      outside_catalogue=[r for r in all_c if not r["trusted"]],
                      selected142=[r for r in all_c if r["exposure142"]],
                      other142=[r for r in all_c if not r["exposure142"]])
        for group, rows in groups.items():
            shape.append(dict(label=name, cohort=group, n=len(rows),
                              **{f"{field}_p{k}": q(rows, field, k/100) for field in
                                 ("area640", "aspect", "fill", "vertices", "image_density")
                                 for k in (25, 50, 75)}))
    return {"coverage": coverage, "by_size": scales, "shape": shape, "grid42": support}


def risks(data, args):
    from PIL import Image, ImageDraw, ImageFont

    selected = [r for r in data if r["exposure42"]]
    by_class = {c: [r for r in selected if r["class_name"] == c] for c in CLASSES if c != "Tip curl"}
    by_repair = {k: [r for r in selected if r["repair"] == k] for k in sorted({r["repair"] for r in selected})}
    rows = []
    for label, items in dict(All=selected, **by_class, **by_repair).items():
        rows.append(dict(label=label, n=len(items), images=len({r["image_id"] for r in items}),
                         gt_partial=sum(r["valid_gt"]<1 for r in items), min_valid=round(min(r["valid_gt"] for r in items), 6),
                         fg_mae_p50=q(items,"fg_mae"), bg_mae_p50=q(items,"bg_mae"), bg_mae_p90=q(items,"bg_mae",.9),
                         fg_le_bg=sum(r["delta_mae"]<=0 for r in items),
                         shift_nonzero=sum(bool(r["dx"] or r["dy"]) for r in items),
                         shift_gain_p50=q(items,"shift_gain"), shift_gain_p90=q(items,"shift_gain",.9),
                         shift_screen=sum(r["shift_screen"] for r in items),
                         shift_screen_images=len({r["image_id"] for r in items if r["shift_screen"]})))
    queue = []
    for key, score in (("min_fg_minus_bg", lambda r:-r["delta_mae"]), ("max_bg", lambda r:r["bg_mae"]),
                       ("max_shift_gain", lambda r:r["shift_gain"])):
        board = Image.new("RGB", (832, 236*6+22), (240, 244, 248))
        draw = ImageDraw.Draw(board)
        font = ImageFont.load_default(size=15)
        draw.text((5, 1), "TRAIN A                                 Polygon                                 Archived N                           Mean |A-N| x4",
                  fill="#234453", font=font)
        for i, (name, items) in enumerate(by_class.items()):
            r = max(items, key=score)
            view = r["view"]
            caption = (f"{name}   {view}   {r['repair']}   FG {r['fg_mae']:.2f}   BG {r['bg_mae']:.2f}   "
                       f"Shift ({r['dx']}, {r['dy']})   gain {r['shift_gain']:.2f}")
            draw.text((5, 24+236*i), caption, fill="#173444", font=font)
            with Image.open(args.pairs/view) as im:
                board.paste(im, (0, 48+236*i))
            queue.append(dict(screen=key, view=view, label=name, polygon_id=r["polygon_id"], repair=r["repair"],
                              review="expert_review_pending"))
        board.save(args.private/(key+".png"))
    output(args.private/"review_queue.csv", queue)
    return rows


def plot(rows, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.7, 4.8), sharey=True)
    rows = [r for r in rows if r["seed"] == 42]
    y = np.arange(len(rows))
    ax.barh(y, [r["pct_trusted"] for r in rows], height=.6, color="#c9d8e8", label="Trusted catalogue")
    ax.barh(y, [r["pct_selected"] for r in rows], height=.37, color="#146a79", label="Selected at least once")
    for i, r in enumerate(rows):
        ax.text(r["pct_trusted"]+2, i, f'{r["selected"]}/{r["train"]}', va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=CLASSES, xlim=(0, 112), xticks=np.arange(0,101,20), xlabel="Share of class instances (%)")
    ax.invert_yaxis()
    ax.set_title("A    Polygon coverage", loc="left", fontweight="bold", pad=12)
    bx.set_title("B    Class representation", loc="left", fontweight="bold", pad=12)
    tr = [100*r["train"]/1266 for r in rows]
    ex = [r["raw_share_pct"] for r in rows]
    co = [r["normalized_coefficient_pct"] for r in rows]
    bx.scatter(tr, y, edgecolor="#405266", facecolor="white", s=58, zorder=3, label="TRAIN")
    bx.scatter(ex, y, marker="s", s=32, color="#146a79", zorder=4, label="Exposures")
    bx.scatter(co, y, marker="D", s=26, color="#c5662c", zorder=5, label="Loss coefficients")
    bx.set(xlim=(-1,41), xlabel="Share of total (%)")
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="x", color="#e3eaf0")
        a.tick_params(axis="y", length=0, pad=6)
        a.legend(loc="upper left", bbox_to_anchor=(0,-.17), frameon=False, ncol=3, fontsize=9, columnspacing=1.1)
    fig.subplots_adjust(left=.15, right=.98, top=.91, bottom=.23, wspace=.14)
    fig.savefig(target/"coverage42.png", dpi=210)
    fig.savefig(target/"coverage42.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def extra_diagnostics(data, raster):
    bases = []
    for label in CLASSES:
        for band in SIZE_NAMES:
            chosen = [r for r in data if r["class_name"] == label and r["band"] == band and r["exposure42"]]
            bases.append(dict(label=label, band=band, selected42=len(chosen),
                              images=len({r["image_id"] for r in chosen}), groups=len({r["group"] for r in chosen}),
                              **{k:sum(r[k] for r in chosen) for k in
                                 ("exposure42", "bins", "foreground", "incomplete_support")}))
    tests = list(table(raster.read_bytes()))
    check(len(tests) == 497 and sum(int(r["original_outside"]) for r in tests) == 0, "Original raster support")
    selected = [r for r in data if r["exposure42"]]
    affected = [r for r in tests if int(r["rounded_outside"]) > 0]
    check(len(affected) == 1 and int(affected[0]["class_id"]) == 0 and
          np.allclose(min(r["valid_gt"] for r in selected),
                      1-int(affected[0]["rounded_outside"])/int(affected[0]["rounded_pixels"])), "Rounded support")
    masks = dict(weak_signal=lambda r: r["delta_mae"] <= 0, shift=lambda r: r["shift_screen"],
                 raster_sensitivity=lambda r: r["valid_gt"] < 1)
    screens = []
    for key in (*masks, "union"):
        cohort = [r for r in selected if (any(f(r) for f in masks.values()) if key == "union" else masks[key](r))]
        screens.append(dict(screen=key, polygons=len(cohort), images=len({r["image_id"] for r in cohort}),
                            exposures42=sum(r["exposure42"] for r in cohort)))
    return {"support_by_size42": bases, "screen_counts42": screens,
            "raster_check": [dict(raster=k, pairs=len(tests),
                                  affected=sum(int(r[k+"_outside"]) > 0 for r in tests),
                                  outside_pixels=sum(int(r[k+"_outside"]) for r in tests))
                             for k in ("original","rounded")]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "probe", "c5", "replay", "pairs", "steps", "raster", "private", "public"):
        cli.add_argument("--"+name, required=True, type=Path)
    args = cli.parse_args()
    check(not args.private.resolve().is_relative_to(REPO), "Private outputs must be outside Git")
    population = inputs(args)
    s42 = replay42(args, population)
    s142, eligible = replay142(args, population)
    all_steps, totals, coeff, weights = verify_steps(args, {42:s42, 142:s142})
    data = list(population.values())
    a, b = [{r["polygon_id"] for r in data if r[key]} for key in ("exposure42", "exposure142")]
    check(len(a) == 497 and len(b) == 495 and sum(totals[42].values()) == 22437
          and sum(totals[142].values()) == 22618, "Exposure population mismatch")
    tables = summarize(data, totals, coeff, weights, eligible)
    tables.update(extra_diagnostics(data, args.raster))
    args.private.mkdir(exist_ok=False)
    tables.update(formal_runs=all_steps, repair_risks=risks(data, args))
    output(args.private / "train_geometry_exposures.csv", data)
    args.public.mkdir(exist_ok=False)
    for name, rows in tables.items():
        output(args.public / (name + ".csv"), rows)
    plot(tables["coverage"], args.public)
    result = dict(inputs_sha256=PINS, train=len(data), trusted=521, seed42=len(a), seed142=len(b),
                  intersection=len(a & b), union=len(a | b), selected_only_42=len(a-b),
                  selected_only_142=len(b-a), verified_updates=sum(r["steps"] for r in all_steps),
                  grids42={key:sum(r[key] for r in data) for key in ("bins", "foreground", "incomplete_support")})
    (args.public / "receipt.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
