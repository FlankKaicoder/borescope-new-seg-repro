"""Recheck pinned Recipe-S TRAIN coverage, shared sources and simultaneous K/S peaks."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.pcss_phase6b.replay_s.ledger import read_manifest, read_member
from tools.exp18.common import require, write_json_exclusive
from .adapter import read_plan_epoch
from .evidence import REVIEW, ROOT, ROUND, checked, metadata, opinion, table

PUBLIC = ROOT / "results/pcss_phase6b/b04"
PINS = {42: "c2ded606e8a6ea717b51332137efd6be9180db8ab17afa62641ceae3f3cff188",
        142: "72c911ead2c98780390b8f215907ba4d4055e4bc14d26e048b9e8c06be37cb82"}


def summarize(work, roster, seed):
    out = work / f"b04/s_seed{seed}_01"
    original = work / f"b02/rs_s_{seed}_merged01"
    pub = PUBLIC / f"s_seed{seed}"
    receipt = checked(pub / "VERIFIED.json", PINS[seed])
    require(receipt == checked(out / "VERIFIED.json", PINS[seed]), "Receipt drift")
    verified = json.loads(receipt)
    budgets = {r["schedule"]: r for r in table(pub / "budgets.csv", verified["budgets_sha256"])}
    checked(pub / "by_class_scale.csv", verified["strata_sha256"])
    native = read_manifest(original, verified["source_manifest_sha256"], full=True)
    require(verified["status"] == "PASS_OFFLINE_ONLY" and verified["seed"] == native["seed"] == seed
            and verified["recipe"] == native["recipe"] == "S" and verified["review_sha256"] == REVIEW,
            "Only the original frozen Recipe-S review and ledger are supported")
    source = lambda keys: {roster[k]["image_id"] for k in keys}
    flags = {k for k in roster if roster[k]["risk"]}
    flagged_images = source(flags)
    coverage = {"historical": set(), "strict": set()}
    peaks, counts = [], Counter()
    for entry in native["epochs"]:
        rows = read_member(original, native, entry)
        rules = read_plan_epoch(out / "plan", verified["manifest_sha256"], entry["epoch"]-1)
        for row, rule in zip(rows, rules, strict=True):
            proj = row["b04"]
            before, after = set(proj["historical"]), set(rule["selected"])
            old, new = source(before), source(after)
            k, n = len(after), len(new)
            require(rule["step"] == proj["step"] == len(peaks)+1 and rule["b04_sha256"] == row["b04_sha256"]
                    and rule["source_manifest_sha256"] == verified["source_manifest_sha256"]
                    and len(before) == k == len(rule["selected"]) == len(proj["historical"])
                    and len(old) == n == proj["slots"] and before & flags == after & flags
                    and Counter(roster[i]["class_id"] for i in before) == Counter(roster[i]["class_id"] for i in after),
                    "Selection, review or strict budget drift")
            coverage["historical"].update(before)
            coverage["strict"].update(after)
            counts.update(rois=k, slots=n, risk_exposures=len(after & flags), added=len(after-before),
                          edited_steps=int(before != after), steps_with_changed_N=int(old != new),
                          new_N_slots=len(new-old), removed_N_slots=len(old-new),
                          new_N_slots_on_flagged_images=len((new-old) & flagged_images),
                          removed_N_slots_on_flagged_images=len((old-new) & flagged_images),
                          added_roi_on_flagged_images=sum(roster[i]["image_id"] in flagged_images for i in after-before))
            peaks.append((k, n, rule["step"]))
    counts.update(peak_rois=max(k for k, _, _ in peaks), peak_slots=max(n for _, n, _ in peaks))
    for mode in coverage:
        require(len(coverage[mode]) == int(budgets[mode]["polygons"])
                and all(counts[f] == int(budgets[mode][f])
                        for f in ("rois", "slots", "risk_exposures", "peak_rois", "peak_slots")),
                "Published aggregate changed")
    require(len(peaks) == 4200 and coverage["historical"] <= coverage["strict"]
            and all(counts[f] == verified["changes"][f] for f in ("added", "edited_steps")),
            "Horizon or instance coverage differs")
    choose = lambda dim: max(peaks, key=lambda p: (p[dim], p[1-dim], -p[2]))[2]
    tied = [dict(step=t, rois=k, slots=n) for k, n, t in peaks
            if k == counts["peak_rois"] or n == counts["peak_slots"]]
    return coverage, dict(receipt_sha256=PINS[seed], **counts, roi_probe=choose(0), slots_probe=choose(1),
                          all_tied_peaks=tied)


def run(root):
    work = root / ROUND
    pending = work / "b03/returns"
    require(pending.resolve(strict=True) == pending and not any(pending.iterdir()), "Review snapshot requires update")
    _, roster, _ = metadata(root)
    states = opinion(roster, work / "b03/baseline/pcss_review.csv", REVIEW)
    require(set(states.values()) == {"UNREVIEWED"}, "Review changed")
    data, seeds = {}, {}
    for seed in PINS:
        data[seed], seeds[str(seed)] = summarize(work, roster, seed)
    joint = []
    for mode in ("historical", "strict", "newly_covered"):
        for label in ("all", "tiny Burn", "Burn", "corrosion"):
            scope = {k for k, x in roster.items() if label == "all" or x["class_name"] == label
                     or (label == "tiny Burn" and x["tiny_burn"])}
            x, y = (scope & (d[mode] if mode in d else d["strict"]-d["historical"]) for d in data.values())
            row = dict(mode=mode, label=label, common_instances=len(x & y), union_instances=len(x | y))
            for name, field in (("groups", "group"), ("images", "image_id")):
                a, b = ({roster[k][field] for k in s} for s in (x, y))
                row["common_"+name], row["union_"+name] = len(a & b), len(a | b)
            joint.append(row)
    require(not any(pending.iterdir()), "New review arrived during verification")
    return dict(status="PASS_OFFLINE_ONLY", model_updates=0, seeds=seeds, cross_seed=joint)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exp18", type=Path, required=True)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    summary = run(args.exp18.absolute())
    target = PUBLIC / "s_joint.json"
    if args.publish:
        write_json_exclusive(target, summary)
    require(summary == json.loads(target.read_bytes()), "Public coverage or peak receipt drift")
    print(summary["status"])
