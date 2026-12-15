"""Seeded, group-disjoint diagnostic population selected only from historical TRAIN metadata."""
import csv
from hashlib import sha256 as raw
from pathlib import Path

from scripts.pcss_phase7.a01.inputs import PROBE
from tools.exp18.common import digest, require, sha256

CLASSES = {0: "Burn", 1: "Crack", 6: "corrosion"}


def roster(folder):
    split = Path(folder)/"private_split.csv"
    coverage = Path(folder)/"private_coverage.csv"
    require(all(p.resolve(strict=True) == p and sha256(p) == PROBE[k] for p, k in
                ((split, "split"), (coverage, "coverage"))), "A01 and P6 B05 split binding")
    with split.open(encoding="utf-8-sig", newline="") as f:
        members = {r["image"]: (r["group"], r["side"]) for r in csv.DictReader(f)}
    with coverage.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    require(len(members) == 668 and len(records) == 1266 and all(
        members[r["image"]] == (r["group"], r["side"]) for r in records), "TRAIN population")
    selected, groups = [], set()
    for side in ("fit", "holdout"):
        for cls in CLASSES:
            options = [r for r in records if r["side"] == side and int(r["cls"]) == cls
                       and int(r["fg"]) > 0 and int(r["bg"]) > 0]
            def order(r):
                key = f"B03:42:{side}:{cls}:{r['group']}:{r['image']}:{r['ordinal']}"
                return raw(key.encode()).hexdigest()
            count = 0
            for r in sorted(options, key=order):
                if r["group"] in groups:
                    continue
                groups.add(r["group"])
                selected.append(dict(image=r["image"], group=r["group"], ordinal=int(r["ordinal"]),
                                     side=side, cls=cls, band=r["band"], fg=int(r["fg"]), bg=int(r["bg"])))
                count += 1
                if count == 8:
                    break
            require(count == 8, "Insufficient distinct groups")
    require(len(groups) == len(selected) == len({r["image"] for r in selected}) == 48, "Group coverage")
    return selected


def leave_one_out(rows, source, target):
    result = {}
    for cls, name in CLASSES.items():
        subset = [r for r in rows if r["side"] == "holdout" and r["cls"] == cls]
        require(len(subset) == 8 and len({r["group"] for r in subset}) == 8, "Paired group support")
        diffs = [100*(r[target] - r[source]) for r in subset]
        leave = [(sum(diffs)-v)/7 for v in diffs]
        result[name] = dict(groups=len(subset), delta_pp=sum(diffs)/8, minimum_pp=min(leave),
                            maximum_pp=max(leave), positive_groups=sum(d > 0 for d in diffs))
    return result
