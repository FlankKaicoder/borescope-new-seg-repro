"""Future CPU paired AP sensitivity on private exact replay exports only."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

if __package__:
    from .replay import METRICS_SHA, ap_matrix, plan, require
else:
    from replay import METRICS_SHA, ap_matrix, plan, require

ROUNDS = 2000
SEED = 20261213
GT_SHA = "3e69096ebfbd1383621480037d1ce2ed059d5db801525e5b9465f1ce8292abf1"
LABELS = ("Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion")
COLUMNS = ("macro7", "macro6_without_tip", *LABELS)


def load_gt(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == GT_SHA, "Wrong frozen VAL group index")
    labels, groups = defaultdict(dict), {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            image = hashlib.sha256(r["stem"].encode()).hexdigest()
            group = r["near_duplicate_group_id"] or "singleton_" + image
            require(groups.setdefault(image, group) == group, "Conflicting source group")
            labels[image][int(r["gt_index"])] = int(r["class_id"])
    require(len(labels) == 154 and len(set(groups.values())) == 89, "VAL population mismatch")
    return labels, groups


def load_export(path, expected, labels):
    require(path.is_file() and path.suffix == ".npz", "Expected a local private capture")
    records = {}
    with np.load(path, allow_pickle=False) as data:
        receipt = json.loads(str(data["receipt"]))
        require(receipt["status"] == "PASS" and receipt["split"] == "VAL"
                and receipt["evaluation_sha256"] == expected["evaluation_sha256"]
                and receipt["formal_standard_val_receipt_sha256"] == expected["receipt_sha256"]
                and receipt["checkpoint_sha256"] == expected["checkpoint_sha256"]
                and receipt["role_state_sha256"] == expected["state_sha256"], "Unexpected endpoint")
        for i in range(154):
            prefix = f"{i:03d}_"
            image = str(data[prefix+"image_id"])
            row = {key:data[prefix+key] for key in ("conf","tp","tp_m","target_cls","pred_cls","gt_ordinals")}
            pairs = dict(zip(row["gt_ordinals"].tolist(), row["target_cls"].tolist(), strict=True))
            require(image not in records and pairs == labels[image] and len(pairs) == len(row["target_cls"]),
                    "Mismatched GT ordering or image")
            records[image] = row
        for domain in ("mask", "box"):
            ap = ap_matrix(list(records.values()), domain)
            require(np.array_equal(ap, data["ap_"+domain])
                    and abs(ap.mean()-float(expected[domain+"_map"])) <= 1e-12,
                    "Full native AP not exactly reproduced before resampling")
    return records


def metrics(records, ids):
    chosen = [records[image] for image in ids]
    result = []
    for domain in ("mask", "box"):
        ap = ap_matrix(chosen, domain).mean(axis=1)
        # Missing classes propagate NaN through their fixed macro, never through other classes.
        result.append(np.r_[ap.mean(), np.delete(ap, 5).mean(), ap])
    return np.array(result)


def sample_groups(groups, order, unit):
    buckets = defaultdict(list)
    for image in order:
        buckets[groups[image] if unit == "group" else image].append(image)
    return list(buckets.values())


def paired(arms, ids):
    values = {arm:metrics(data, ids) for arm, data in arms.items()}
    return np.stack([100*(values["pcss"] - values[key]) for key in arms if key != "pcss"])


def intervals(delta, observed, refs, unit):
    rows = []
    for r, ref in enumerate(refs):
        for d, domain in enumerate(("mask", "box")):
            for j,label in enumerate(COLUMNS):
                values = delta[:,r,d,j]
                valid = values[np.isfinite(values)]
                require(len(valid), "No valid draws")
                lower, upper = np.quantile(valid, [.025, .975])
                rows.append(dict(unit=unit, reference=ref, domain=domain, label=label, draws=len(values),
                                 valid=len(valid), missing=len(values)-len(valid),
                                 observed_pp=observed[r,d,j], q025_pp=lower, q975_pp=upper))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("gt","pcss","j0","j1","out"):
        parser.add_argument("--"+arg, type=Path, required=arg != "j1")
    args = parser.parse_args()
    require(not args.out.resolve().is_relative_to(Path(__file__).resolve().parents[3]),
            "Keep private resamples outside Git")
    import ultralytics.utils.metrics as native
    require(hashlib.sha256(Path(native.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            == METRICS_SHA, "Expected pinned AP reducer")
    labels, groups = load_gt(args.gt)
    expected = plan()
    arms = {k:load_export(getattr(args, k), expected[k], labels)
            for k in ("j0", "pcss", "j1") if getattr(args, k)}
    order = list(arms["j0"])
    refs = [key for key in arms if key != "pcss"]
    require(all(list(data) == order for data in arms.values()), "VAL image order mismatch")
    observed = paired(arms, order)
    args.out.mkdir(parents=True, exist_ok=False)
    output = []
    for unit in ("group","image"):
        buckets = sample_groups(groups, order, unit)
        rng = np.random.default_rng(SEED)
        draws = rng.integers(len(buckets), size=(ROUNDS, len(buckets)))
        delta = np.stack([paired(arms, [i for b in draw for i in buckets[b]]) for draw in draws])
        influence = np.stack([paired(arms, [i for i in order if i not in omitted])-observed for omitted in buckets])
        output.extend(intervals(delta, observed, refs, unit))
        with (args.out / (unit+".npz")).open("xb") as stream:
            np.savez_compressed(stream, draws=draws, paired_delta_pp=delta, leave_one_out_change_pp=influence,
                                bucket_image_ids=np.array(json.dumps(buckets)), observed=observed,
                                references=np.array(refs), domains=np.array(["mask","box"]), labels=np.array(COLUMNS))
    with (args.out/"intervals.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
