"""Exact support and FN bounds from the formal class-size marginals and VAL group membership.

There is no per-image prediction inference here. Membership is chosen from GT counts alone.
"""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from itertools import accumulate

GT_SHA = "3e69096ebfbd1383621480037d1ce2ed059d5db801525e5b9465f1ce8292abf1"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fn_bounds(gt, sensitivity):
    partitions, coverage = [], []
    if sha256(gt.read_bytes()).hexdigest() != GT_SHA:
        raise ValueError("Incorrect historical VAL-only group evidence")
    items = read(gt)
    margins = [r for r in read(sensitivity) if r["model"] == "26-42-PCSS" and
               r["reference"] == "26-42-J0" and r["point"] == "best"]
    for unit in ("image", "group"):
        for label in sorted({r["label"] for r in margins}):
            cells = {r["size"]:r for r in margins if r["label"] == label}
            for scope in (*cells, "all"):
                units = defaultdict(Counter)
                for r in items:
                    if r["class_name"] == label and scope in (r["size_bin"], "all"):
                        group = r["near_duplicate_group_id"] or "singleton_"+r["stem"]
                        units[r["stem"] if unit=="image" else group][r["size_bin"]] += 1
                sizes = [scope] if scope != "all" else list(cells)
                counts = sorted((sum(c.values()) for c in units.values()), reverse=True)
                if any(sum(c[size] for c in units.values()) != int(cells[size]["gt"]) for size in sizes):
                    raise ValueError("GT stratum mismatch")
                if not counts:
                    continue
                for model, column in (("J0", "ref_tp"), ("PCSS", "model_tp")):
                    total = sum(int(cells[size]["gt"]) - int(cells[size][column]) for size in sizes)
                    meta = dict(model=model, unit=unit, label=label, size=scope, gt=sum(counts),
                                units=len(counts), total_fn=total)
                    min_units = next((i for i, c in enumerate(accumulate(counts), 1) if c >= total), 0) if total else 0
                    coverage.append(dict(**meta, units_with_fn_lower_bound=min_units,
                                         units_with_fn_upper_bound=min(len(counts), total)))
                    seen = set()
                    for k in (3, 5):
                        if k >= len(counts):
                            continue
                        # Include all ties at the kth rank. Suppress duplicate and all-unit partitions.
                        minimum = counts[k-1]
                        if minimum == counts[-1] or minimum in seen:
                            continue
                        seen.add(minimum)
                        selected = sum((c for c in units.values() if sum(c.values()) >= minimum), Counter())
                        lower = upper = 0
                        for size in sizes:
                            tp, n, inside = int(cells[size][column]), int(cells[size]["gt"]), selected[size]
                            lower += max(0, inside-tp)
                            upper += min(inside, n-tp)
                        partitions.append(dict(**meta, k=k, selected_units=sum(c >= minimum for c in counts),
                                               selected_gt=sum(selected.values()), inside_fn_min=lower,
                                               inside_fn_max=upper, outside_fn_min=total-upper, outside_fn_max=total-lower))
    return {"fn_concentration_bounds": partitions, "fn_affected_units": coverage}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for name, data in fn_bounds(args.gt, args.out/"size_sensitivity.csv").items():
        with (args.out/(name+".csv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(name, len(data), "rows. Zero reconstructed instance identities.")
