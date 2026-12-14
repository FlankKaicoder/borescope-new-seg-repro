"""Independent readback of B04 offline positions, source risk adjacency and cross-seed agreement."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from tools.exp18.common import digest, require, write_json_exclusive
from .evidence import ROUND, REVIEW, CATALOGUE, PACK, ROOT, file_sha, metadata, opinion, output, checked
from .audit import OUTPUT, bind
from .schedule import bind_candidate_plan


MODES = ("historical", "strict", "global_once")


def replay(root, seed, roster, states):
    base = root / ROUND / "b04"
    out = base / f"a0_seed{seed}"
    public = OUTPUT / f"a0_seed{seed}"
    run = json.loads((public / "audit.json").read_bytes())
    require(run == json.loads((out / "PASS.json").read_bytes()) and run["status"] == "PASS_OFFLINE_ONLY"
            and run["seed"] == seed, "Audit mismatch")
    rows, info = bind(base / "source02", base / "bridge", seed, roster)
    require(info == run["source"], "Source shards changed")
    raw = checked(out / "schedules.jsonl.gz", run["schedules_sha256"])
    saved = [json.loads(v) for v in gzip.decompress(raw).splitlines()]
    flags = {k for k in roster if roster[k]["risk"]}
    risky = {roster[k]["image_id"] for k in flags}
    group = lambda keys: {roster[k]["group"] for k in keys}
    images = lambda keys: {roster[k]["image_id"] for k in keys}
    stats, population, plan_pins = [], {}, {}
    with (public / "budgets.csv").open(encoding="utf-8-sig") as stream:
        budgets = {r["schedule"]: r for r in csv.DictReader(stream)}
    for mode in MODES:
        plan = []
        counts, by_group, totals, density, group_counts = Counter(), Counter(), Counter(), Counter(), Counter()
        for b, row in zip(rows, saved, strict=True):
            scheme = row["schemes"][mode]
            selected = [key for key, _, _ in scheme["rows"]]
            require((b.step, b.native, b.trace, b.matching) == (row["step"], row["native"], row["trace"],
                    row["historical_matching"]) and len(selected) == len(set(selected))
                    and set(selected) <= b.cells.keys() and list(b.budget(selected)) == scheme["ks"]
                    and all(b.cells[k].slot == slot and b.cells[k].target == target for k, slot, target in scheme["rows"]),
                    "Bound target or source changed")
            original, active = set(b.original), set(selected)
            if mode == "historical":
                require(original == active, "Historical drift")
            require(original & flags == active & flags, "Flagged position changed")
            plan.append(active)
            counts.update(active)
            by_group.update(roster[k]["group"] for k in active)
            old_n, new_n = images(original), images(active)
            added_n, removed_n = new_n - old_n, old_n - new_n
            added = active - original
            require(all(not roster[k]["risk"] for k in added), "New risky location")
            density.update([tuple(scheme["ks"])])
            group_counts.update(group(active))
            totals.update(selected=len(active), slots=len(new_n), steps_edited=int(active != original),
                          steps_with_changed_N=int(new_n != old_n), new_N_positions=len(added_n),
                          removed_N_positions=len(removed_n), added_roi=len(added), removed_roi=len(original-active),
                          flagged_positions=len(active & flags), flagged_image_slots=len(new_n & risky),
                          flagged_image_slots_new=len(added_n & risky), flagged_image_slots_removed=len(removed_n & risky),
                          nonflagged_roi_on_flagged_image=sum(roster[k]["image_id"] in risky for k in active - flags),
                          added_roi_on_flagged_image=sum(roster[k]["image_id"] in risky for k in added))
        if mode != "historical":
            plan_pins[mode] = bind_candidate_plan(rows, plan, roster, states, mode, seed, PACK[seed][1], CATALOGUE, REVIEW)
            require(totals["added_roi"] == run[mode]["added"] == totals["removed_roi"]
                    and totals["steps_edited"] == run[mode]["edited_steps"]
                    and totals["new_N_positions"] == totals["removed_N_positions"], "Transfer balance")
        expected = budgets[mode]
        require((totals["selected"], totals["slots"], len(counts), len(by_group)) ==
                tuple(int(expected[k]) for k in ("rois", "slots", "polygons", "groups")), "Joined budget")
        population[mode] = set(counts)
        stats.append(dict(seed=seed, mode=mode, **totals, groups=len(by_group), max_group=max(by_group.values()),
                          effective_groups=round(totals["selected"]**2/sum(v*v for v in by_group.values()), 4),
                          groups_by_step=sum(group_counts.values()), ks_distribution_sha256=digest(sorted(density.elements()))))
    require(len({s["ks_distribution_sha256"] for s in stats}) == 1, "Joint K/S distribution")
    return stats, population, plan_pins


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exp18", type=Path, required=True)
    cli.add_argument("--verify", action="store_true", help="Read-only comparison to an existing release")
    cli.add_argument("--single", type=int, choices=(42, 142), help="Read-only single seed diagnostic")
    args = cli.parse_args()
    root = args.exp18.absolute()
    _, roster, _ = metadata(root)
    states = opinion(roster, root / ROUND / "b03/baseline/pcss_review.csv", REVIEW)
    if args.single:
        stats, _, _ = replay(root, args.single, roster, states)
        print(json.dumps(stats))
        return
    pins, domains, results = {}, {}, []
    for seed in (42, 142):
        rows, domains[seed], pins[str(seed)] = replay(root, seed, roster, states)
        results.extend(rows)
    cross = []
    for mode in MODES:
        a, b = domains[42][mode], domains[142][mode]
        for label in ("all", "tiny Burn", "Burn", "corrosion"):
            keys = {k for k, x in roster.items() if label == "all" or label == x["class_name"]
                    or (label == "tiny Burn" and x["tiny_burn"])}
            x, y = a & keys, b & keys
            g, h = ({roster[k]["group"] for k in p} for p in (x, y))
            cross.append(dict(mode=mode, label=label, common_instances=len(x & y), union_instances=len(x | y),
                              common_groups=len(g & h), union_groups=len(g | h)))
    summary = dict(status="PASS_OFFLINE_ONLY", model_updates=0, training_authorized=False,
                   schedules_rebound_sha256=pins, confirmed_by_expert=False,
                   coverage_history="A0", transfer_to_new_recipe_allowed=False,
                   prior_receipts={str(s): file_sha(OUTPUT / f"a0_seed{s}/audit.json") for s in (42, 142)})
    for path, rows in ((OUTPUT / "cross_seed.csv", cross), (OUTPUT / "source_adjacency.csv", results)):
        if args.verify:
            with path.open(encoding="utf-8-sig") as f:
                require(list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rows],
                        "Summary mismatch")
        else:
            output(path, rows)
    path = OUTPUT / "verification.json"
    if args.verify:
        require(json.loads(path.read_bytes()) == summary, "Receipt mismatch")
    else:
        write_json_exclusive(path, summary)
    print(summary["status"])


if __name__ == "__main__":
    main()
