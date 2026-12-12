"""Phase 6A. Verify the private receipt snapshot, then publish aggregate VAL diagnostics."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .fetch import RUNS
else:
    from fetch import RUNS

LABELS = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
N = (81, 24, 37, 32, 10, 3, 109)
SIZES = ("tiny", "small", "medium", "large")
THRESHOLDS = [0.0020196759259259256, 0.007364969135802469, 0.029209280303030303]
EVAL = "7332fdfe473f44ba9cb51e9958fcf5995d613b4d816409d39286548664f8596c"
VAL = "50e4561534750edc5f1d739c4c8c24591edb6e75a9d70f8d1a640e2bd139c467"
HIST_GT = "3e69096ebfbd1383621480037d1ce2ed059d5db801525e5b9465f1ce8292abf1"
ARCHIVE = dict(p2="pcss-phase2-five-arm-20261207/execution-r2",
               p3="pcss-phase3-pair-ablation-20261208", p4="pcss-phase4-seed142-20261208",
               p5="pcss-phase5-yolo26-seed42-20261210/run-03",
               p5lambda12="pcss-phase5-yolo26-seed42-20261210/run-04-pcss12")
ROOT = Path(__file__).resolve().parents[3] / "results"
P5 = ROOT / "pcss_phase5/seed42_h200_20261210"
SCHEDULE = tuple(range(5, 201, 5))
LATE = SCHEDULE[-6:]


def check(condition, label):
    if not condition:
        raise ValueError(label)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, data):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def model(tag, arm):
    code = {"c0": "J1", "c1": "A-only", "c2": "PCSS", "pcss": "PCSS"}.get(arm, arm.upper())
    return ("26" if tag.startswith("p5") else "11") + ("-142-" if tag == "p4" else "-42-") + (
        "PCSS12" if tag == "p5lambda12" else code)


def verify_inputs(snapshot, archive):
    with gzip.open(snapshot, "rb") as private:
        runs = json.load(private)
    paths = [next((ROOT / ("pcss_phase" + n)).glob("seed*/comparison/val_overall_by_epoch.csv"))
             for n in "234"] + [P5 / "val_overall_by_epoch.csv", P5 / "pcss_lambda12/val_overall_by_epoch.csv"]
    reports = {}
    for path in paths:
        for r in rows(path):
            reports[r["val_receipt_sha256"]] = r
    keys = "box_map box_map50 box_precision box_recall configuration fixed_counts images instances " \
           "macro7_mask_map mask_map mask_map50 mask_precision mask_recall per_class schema size_recall tip_curl"
    inventory, series, bindings, sources = [], {}, {}, {}
    for tag, names in RUNS:
        for arm in names.split():
            key = model(tag, arm)
            run = runs[tag + "/" + arm]
            folder = archive / ARCHIVE[tag] / ("formal-" + arm)
            verified = json.loads((folder / "VERIFIED.json").read_bytes())
            manifest = (folder / "REMOTE_SHA256SUMS").read_bytes()
            mhash = sha256(manifest).hexdigest()
            check(mhash == verified["remote_member_manifest_sha256"] and verified["status"] == "VERIFIED"
                  and verified["arm"] == arm and verified["stage"] == "formal", key + " manifest")
            files = {name: h for h, name in (line.split("  ", 1) for line in manifest.decode().splitlines())}
            check(len(files) == verified["member_count"], "Member count mismatch")
            check(not any("/predictions/" in f or f.endswith((".json.gz", ".npy", ".npz")) for f in files),
                  "Inspect possible individual outputs")
            for directory in ("val", "val_e2e", "val_runtime"):
                prefix = arm + "/" + directory + "/"
                check(sorted(f[len(prefix):] for f in files if f.startswith(prefix)) ==
                      run["listings"].get(directory, []), key + " VAL file list")
            expected = {f[len(arm)+1:] for f in files if f.startswith(
                (arm + "/val/validation_", arm + "/val_e2e/validation_"))}
            check(expected == set(run["receipts"]), key + " receipt membership")
            selected = {}
            validated = {}
            for filename, raw in run["receipts"].items():
                rec = json.loads(raw)
                h = sha256(raw.encode()).hexdigest()
                check(h == files[arm + "/" + filename], key + " remote receipt hash")
                b, m = rec["binding"], rec["evaluation"]
                epoch, mode, role = b["epoch"], b["mode"], b["role"]
                primary = filename.startswith("val/")
                check((b["arm_id"], b["stage"], b["split"], b["step"], b["val_files_sha256"]) ==
                      (arm, "formal", "VAL", 21 * epoch, VAL) and epoch in SCHEDULE
                      and b.get("seed", 42) == (142 if tag == "p4" else 42)
                      and b.get("prediction_view", "one_to_many") == ("one_to_many" if primary else "one_to_one")
                      and filename.endswith(f"/validation_{epoch:03d}_{role}_{mode}.json")
                      and b["evaluator_sha256"] == digest(rec["evaluator"]) == EVAL
                      and b["checkpoint_sha256"] == files[f"{arm}/checkpoints/E{epoch:03d}.pt"],
                      key + " binding")
                check(set(m) == set(keys.split()) and rec["evaluation_sha256"] == digest(m)
                      and (m["images"], m["instances"]) == (154, 296)
                      and tuple(x["class"] for x in m["per_class"]) == LABELS
                      and tuple(x["support"] for x in m["per_class"]) == N, key + " summary")
                cfg = m["configuration"]
                check((cfg["conf"], cfg["matching_iou"], cfg["fixed_conf"], cfg["size_thresholds"],
                       cfg["save_txt"], cfg["save_json"]) ==
                      (.001 if mode == "STANDARD" else .25, .50, .25, THRESHOLDS, False, False), key + " settings")
                if primary:
                    public = reports[h]
                    check(float(public["native_mask_ap50_95"]) == m["mask_map"]
                          and float(public["native_box_ap50_95"]) == m["box_map"]
                          and b["checkpoint_sha256"] == public["checkpoint_sha256"]
                          and b["evaluation_state_sha256"] == public["state_sha256"], key + " public report")
                    validated[role, epoch, mode] = m
                    if role == "MASTER" and mode == "STANDARD":
                        selected[epoch] = m
                        bindings[key, epoch] = dict(model=key, epoch=epoch, arm=arm, source_phase=tag,
                            checkpoint_sha256=b["checkpoint_sha256"], state_sha256=b["evaluation_state_sha256"],
                            receipt_sha256=h, evaluation_sha256=rec["evaluation_sha256"],
                            mask_map=m["mask_map"], box_map=m["box_map"])
            check(sorted(selected) == list(SCHEDULE) and len(validated) == 160, "Incomplete series")
            for role in ("MASTER", "EMA"):
                for epoch in SCHEDULE:
                    s = validated[role, epoch, "STANDARD"]
                    f = validated[role, epoch, "FIXED"]
                    check(s["fixed_counts"] == f["fixed_counts"] and s["size_recall"] == f["size_recall"],
                          "Standard subset differs from Fixed counts")
            series[key] = selected
            inventory.append(dict(model=key, phase=tag, archive_members=len(files), primary_receipts=160,
                                  e2e_receipts=len(expected)-160, verified_fixed_pairs=80, per_image_files=0,
                                  sha256_manifest=mhash))
    check(len(series) == 14 and sum(x["e2e_receipts"] for x in inventory) == 22, "Matrix mismatch")
    for path in paths + [P5 / "selected_val" / s for s in ("PAPER_VAL.json", "val_box_confusion.csv")]:
        sources[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return series, bindings, inventory, sources


def metric(m):
    cls = [x["mask_ap50_95"] for x in m["per_class"]]
    counts = m["fixed_counts"]["overall"]
    check(abs(mean(cls) - m["mask_map"]) < 1e-12, "Class mean mismatch")
    return dict(box_map=m["box_map"], mask_map=m["mask_map"], mask_ap50=m["mask_map50"],
                mask_ap55_95=(10*m["mask_map"]-m["mask_map50"])/9,
                no_tip=mean(cls[:5]+cls[6:]), weighted=sum(a*b for a, b in zip(cls, N))/sum(N),
                **{k: counts[k] for k in ("mask_tp", "mask_fp", "mask_fn", "mask_precision", "mask_recall",
                                           "box_tp", "box_fp", "box_fn")})


def endpoints(series):
    best = {model: max(s, key=lambda t: (s[t]["mask_map"]+s[t]["box_map"], t)) for model, s in series.items()}
    output, span = [], {}
    for key, s in series.items():
        for point, steps in (("best", [best[key]]), ("last", [200]), ("late", LATE)):
            values = [metric(s[t]) for t in steps]
            avg = {k: mean(row[k] for row in values) for k in values[0]}
            span[key, point] = avg
            output.append(dict(model=key, point=point, epochs="|".join(map(str, steps)), **avg))
    return best, output, span


def comparisons():
    for prefix in ("11-42-", "11-142-", "26-42-"):
        for method, reference in (("PCSS", "J0"), ("PCSS", "J1"), ("J1", "J0")):
            yield prefix + method, prefix + reference
        if prefix.startswith("11"):
            yield prefix + "PCSS", prefix + "A-only"
    for method in ("J0", "J1", "PCSS"):
        yield "26-42-" + method, "11-42-" + method
    yield "26-42-PCSS12", "26-42-PCSS"


def contrasts(series, best, span):
    deltas, classes, sizes, bounds, windows = [], [], [], [], []
    for new, ref in comparisons():
        pair = dict(model=new, reference=ref)
        late = [100*(series[new][e]["mask_map"]-series[ref][e]["mask_map"]) for e in LATE]
        windows.append(dict(**pair, **{f"E{e}_pp": d for e, d in zip(LATE, late)}, positive=sum(d > 0 for d in late),
                            minimum_pp=min(late), maximum_pp=max(late), mean_pp=mean(late)))
        for point in ("best", "last", "late"):
            meta = dict(**pair, point=point)
            s, r = span[new, point], span[ref, point]
            delta = {}
            for k in s:
                count = k.endswith(("_tp", "_fp", "_fn"))
                delta[k + ("_delta" if count else "_pp")] = (s[k]-r[k])*(1 if count else 100)
            deltas.append(dict(**meta, **delta))
            if point == "late":
                continue
            q, p = (series[m][best[m] if point == "best" else 200] for m in (new, ref))
            recovered_min = recovered_max = lost_min = lost_max = 0
            for i, label in enumerate(LABELS):
                qa, pa = q["per_class"][i], p["per_class"][i]
                qn, pn = q["fixed_counts"]["per_class"][i], p["fixed_counts"]["per_class"][i]
                d = 100*(qa["mask_ap50_95"]-pa["mask_ap50_95"])
                classes.append(dict(**meta, label=label, gt=N[i], ref_ap=pa["mask_ap50_95"], model_ap=qa["mask_ap50_95"],
                    delta_pp=d, delta_ap50_pp=100*(qa["mask_ap50"]-pa["mask_ap50"]),
                    contribution_macro_pp=d/7, contribution_weighted_pp=d*N[i]/296,
                    delta_if_excluded_pp=(7*delta["mask_map_pp"]-d)/6,
                    **{"ref_"+k: pn[k] for k in ("mask_tp","mask_fp","mask_fn","box_tp")},
                    **{"model_"+k: qn[k] for k in ("mask_tp","mask_fp","mask_fn","box_tp")}))
                for size in SIZES:
                    a, b = (m["size_recall"]["per_class"][label][size] for m in (p, q))
                    n, x, y = a["gt"], a["mask_tp"], b["mask_tp"]
                    check(n == b["gt"] and 0 <= x <= n and 0 <= y <= n, "Size population")
                    recovered_min += max(0, y-x)
                    recovered_max += min(n-x, y)
                    lost_min += max(0, x-y)
                    lost_max += min(n-y, x)
                    sizes.append(dict(**meta, label=label, size=size, gt=n, ref_tp=x, model_tp=y, delta_tp=y-x,
                                      ref_recall=x/n if n else None, model_recall=y/n if n else None))
            check(recovered_min-lost_min == recovered_max-lost_max == delta["mask_tp_delta"], "Bounds")
            bounds.append(dict(**meta, gain_min=recovered_min, gain_max=recovered_max,
                               loss_min=lost_min, loss_max=lost_max, delta_tp=delta["mask_tp_delta"]))
    return deltas, classes, sizes, bounds, windows


def resampling_support(gt, final):
    check(sha256(gt.read_bytes()).hexdigest() == HIST_GT, "Historical VAL GT metadata hash")
    groups, images, cells = defaultdict(set), defaultdict(set), Counter()
    for item in rows(gt):
        cid = int(item["class_id"])
        groups[item["near_duplicate_group_id"] or "singleton_"+item["stem"]].add(cid)
        images[item["stem"]].add(cid)
        cells[LABELS[cid], item["size_bin"]] += 1
    for label in LABELS:
        for size in SIZES:
            check(cells[label, size] == final["size_recall"]["per_class"][label][size]["gt"], "Stratum mismatch")
    check((len(groups), len(images)) == (89, 154), "Sampling units")
    result = []
    for unit, mapping in (("group", groups), ("image", images)):
        n = len(mapping)
        def missing(subset):
            containing = sum(bool(labels.intersection(subset)) for labels in mapping.values())
            return containing, ((n-containing)/n)**n
        for i, name in enumerate(LABELS):
            support, prob = missing([i])
            result.append(dict(unit=unit, total=n, label=name, units_with_class=support, probability_absent=prob))
        for label, ids in (("any_7", range(7)), ("any_6_except_tip", (0, 1, 2, 3, 4, 6))):
            prob = sum((-1)**(k+1)*missing(subset)[1] for k in range(1,len(ids)+1) for subset in combinations(ids, k))
            result.append(dict(unit=unit, total=n, label=label, units_with_class=None, probability_absent=prob))
    return result


def confusion(binding):
    base = P5 / "selected_val"
    meta = json.loads((base / "PAPER_VAL.json").read_bytes())
    check(meta["status"] == "PASS" and meta["formal_standard_val_receipt_sha256"] == binding["receipt_sha256"]
          and meta["evaluation_sha256"] == binding["evaluation_sha256"], "Paper identity")
    matrix = {(r["true_class"],r["predicted_class"]):int(r["count"]) for r in rows(base/"val_box_confusion.csv")}
    out = []
    for i, label in enumerate(LABELS):
        correct = matrix[label,label]
        wrong = sum(matrix[label,j] for j in LABELS if j != label)
        check(correct+wrong+matrix[label,"Background"] == N[i], "Confusion population")
        out.append(dict(label=label, gt=N[i], class_correct=correct, other_class=wrong,
                        unmatched_gt=matrix[label,"Background"], unmatched_predictions=matrix["Background",label]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dest in ("snapshot", "archive", "gt", "out"):
        parser.add_argument("--"+dest, type=Path, required=True)
    args = parser.parse_args()
    series, bindings, inventory, sources = verify_inputs(args.snapshot, args.archive)
    best, summary, span = endpoints(series)
    delta, classes, sizes, bounds, windows = contrasts(series, best, span)
    final = "26-42-PCSS"
    resample = resampling_support(args.gt, series[final][best[final]])
    matrix = confusion(bindings[final, best[final]])
    minimal = [bindings[m,best[m]] for m in ("26-42-J0", final, "26-42-J1")]
    files = dict(inventory=inventory, endpoints=summary, contrasts=delta, class_sensitivity=classes,
                 size_sensitivity=sizes, tp_change_bounds=bounds, late_trajectory=windows,
                 sampling_support=resample, box_error_counts=matrix, replay_plan=minimal)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        write(args.out/(name+".csv"), data)
    status = dict(primary_validation_receipts=2240, endpoint_one_to_one_receipts=22,
                  exact_ap_recomputation=False, inference_passes=0, bootstrap_replicates=0,
                  reason="Aggregate formal receipts only. No per-image matches.",
                  val_files_sha256=VAL, evaluator_sha256=EVAL, gt_metadata_sha256=HIST_GT,
                  receipt_snapshot_sha256=sha256(args.snapshot.read_bytes()).hexdigest(),
                  source_reports_sha256=sources, rows={name:len(data) for name,data in files.items()})
    with (args.out/"verification.json").open("x", encoding="utf-8") as stream:
        json.dump(status, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
