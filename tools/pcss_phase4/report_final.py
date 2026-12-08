"""Compare Seed142 H200 receipts with the independently accepted Seed42 arms."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.pcss_phase2 import report as phase2
from tools.pcss_phase3 import report_final as phase3
from tools.pcss_v04 import pilot_report as pilot
from . import report_seed42, report_seed142


ARMS = report_seed142.ARMS
SEEDS = (42, 142)
PAIRS = (("c0", "j0"), ("c2", "c0"), ("c2", "c1"), ("c2", "j0"))
GROUP_KEYS = {"overall": phase3.KEYS, "classes": phase3.CLASS_KEYS, "sizes": phase3.SIZE_KEYS}
PRIMARY = "native_mask_ap50_95"
FIRST = "E200_LAST"
LATE = "E175_E200_MEAN"
BEST = "BEST_STANDARD_FITNESS"
SPANS = (FIRST, LATE, BEST)


def seeded(rows, seed):
    return [{"seed": seed, **row} for row in rows]


def fields(kind, rows):
    if kind == "sizes":
        return ("gt", "mask_tp", "mask_fn", "mask_recall")
    return tuple(key for key in rows[0] if key.startswith(
        ("native_", "macro7_", "macro6_", "support_weighted_", "burn_", "corrosion_", "tip_curl_", "fixed_")))


def spans(kind, rows, endpoints):
    groups, measures = GROUP_KEYS[kind], fields(kind, rows)
    candidates = {(r["seed"], r["arm"], r["job"]): r["epoch"] for r in endpoints if r["endpoint"] == BEST}
    latest = phase2.windows(rows, ("seed", *groups), measures)
    return ([{"span": FIRST, **r} for r in rows if r["epoch"] == phase2.EPOCHS]
            + [{"span": LATE, **r} for r in latest]
            + [{"span": BEST, **r} for r in rows if r["epoch"] == candidates.get((r["seed"], r["arm"], r["job"]))])


def unit(metric, paired=False):
    bounded = metric.endswith(("_ap50_95", "_ap50", "_recall", "_precision"))
    return "pp" if bounded and paired else "fraction" if bounded else "count"


def statistics(values):
    present = [values.get(seed) for seed in SEEDS]
    observed = [value for value in present if value is not None]
    enough = len(observed) == len(SEEDS)
    return {"seed42": present[0], "seed142": present[1], "n_seeds": len(observed),
            "mean": mean(observed) if enough else None, "sample_sd": stdev(observed) if enough else None}


def combine(kind, records):
    keys = ("span", *GROUP_KEYS[kind])
    clusters = defaultdict(dict)
    for row in records:
        seed = row["seed"]
        found = clusters[tuple(row[k] for k in keys)]
        require(seed not in found, f"Duplicate seed metric group: {seed}/{kind}")
        found[seed] = row
    return [{**dict(zip(keys, group, strict=True)), "metric": metric, "unit": unit(metric),
             **statistics({seed: row[metric] for seed, row in measured.items()})}
            for group, measured in clusters.items() for metric in fields(kind, records)]


def paired(kind, records):
    keys = ("span", *(k for k in GROUP_KEYS[kind] if k != "arm"))
    clusters = defaultdict(dict)
    for row in records:
        k = (row["seed"], row["arm"])
        found = clusters[tuple(row[key] for key in keys)]
        require(k not in found, f"Duplicate paired metric group: {k}/{kind}")
        found[k] = row
    output = []
    for group, rows in clusters.items():
        for arm, reference in PAIRS:
            for metric in fields(kind, records):
                values = {}
                out_unit = unit(metric, True)
                scale = 100. if out_unit == "pp" else 1.
                for seed in SEEDS:
                    value, baseline = rows.get((seed, arm), {}).get(metric), rows.get((seed, reference), {}).get(metric)
                    if value is not None and baseline is not None:
                        values[seed] = scale * (value - baseline)
                stat = statistics(values)
                directions = {"positive" if v > 0 else "negative" if v < 0 else "zero" for v in values.values()}
                output.append({**dict(zip(keys, group, strict=True)), "arm": arm, "reference_arm": reference,
                               "metric": metric, "unit": out_unit, **stat,
                               "direction": ",".join(sorted(directions)) if directions else None})
    return output


def verify_population(data):
    supports = {}
    for row in data["classes"]:
        key = row["class"], row["class_id"]
        require(supports.setdefault(key, row["support"]) == row["support"], f"Frozen VAL class support changed: {key}")
    sizes = {}
    for row in data["sizes"]:
        key = row["class"], row["size_bin"]
        require(sizes.setdefault(key, row["gt"]) == row["gt"], f"Frozen VAL area support changed: {key}")


def describe(arms):
    return {a.name: {"status": a.status, "committed_updates": len(a.steps), "committed_epochs": len(a.epochs),
                     "val_receipts": sum(map(len, a.evaluations.values())), "hold": a.hold,
                     "out_of_ledger_val_receipts": a.outside_epoch_ledger, "input_sha256": a.input_sha256,
                     "training_wall_seconds": a.done.get("seconds") if a.done else None,
                     "peak_allocated_bytes": max((row["peak_allocated_bytes"] for row in a.steps), default=None),
                     "peak_reserved_bytes": max((row["peak_reserved_bytes"] for row in a.steps), default=None)}
            for a in arms}


def primary(rows):
    return [r for r in rows if r["job"] == "MASTER_STANDARD" and r["metric"] == PRIMARY]


def show_number(value, *, decimal=2, scale=1.):
    return f"{scale * value:.{decimal}f}" if value is not None else "—"


def markdown(output, status, metrics, effects):
    lines = ["# Phase 4 双种子冻结 VAL 汇总", "", "E200 MASTER Standard Mask AP50–95（%）", "",
             "| 臂 | Seed42 | Seed142 | 双种子均值 | 样本标准差 |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in sorted(primary(metrics), key=lambda r: (r["span"], ARMS.index(r["arm"]))):
        if row["span"] == FIRST:
            cells = [show_number(row[k], scale=100.) for k in ("seed42", "seed142", "mean", "sample_sd")]
            lines.append("| " + " | ".join([row["arm"].upper(), *cells]) + " |")
    lines.extend(["", "Seed 内配对差值（百分点）", "",
                  "| 差值 | Seed42 | Seed142 | 双种子均值 | 样本标准差 |", "| --- | ---: | ---: | ---: | ---: |"])
    for row in primary(effects):
        if row["span"] == FIRST:
            cells = [show_number(row[k]) for k in ("seed42", "seed142", "mean", "sample_sd")]
            lines.append("| " + " | ".join([f"{row['arm'].upper()} − {row['reference_arm'].upper()}", *cells]) + " |")
    lines.extend(["", "Seed142 执行状态", "", *[f"- {arm.upper()} {item['status']}，{item['committed_updates']} 次更新，"
                                                  f"{item['val_receipts']} 份 VAL 回执。" for arm, item in status.items()],
                  "", "样本标准差以两个种子为统计单位。两个种子的结果只支持描述性比较。", "", phase2.NOTE, ""])
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines))


def report(run, phase2_root, phase3_root, output, *, verify=False, figures=True):
    accepted, historical_init, prior = report_seed42.read(phase2_root, phase3_root)
    run = run.resolve(strict=True)
    config, identities, preseal = report_seed142.controls(run)
    replay = preseal["replay_summary_sha256"]
    new_arms = [report_seed142.read_arm(run, name, config, identities, replay, verify) for name in ARMS]
    parity = report_seed142.validate_parity(new_arms, historical_init, accepted, preseal["initialization_sha256"])
    completed = [arm for arm in new_arms if arm.status == "COMPLETE"]
    incomplete = [arm for arm in new_arms if arm.status != "COMPLETE"]
    measured = {kind: seeded(prior[kind], 42) + seeded(phase2.measured_rows(completed, kind), 142) for kind in GROUP_KEYS}
    verify_population(measured)
    endpoints = seeded(prior["endpoints"], 42) + seeded(phase2.endpoints(completed), 142)
    training = seeded(prior["training"], 42) + seeded(phase2.training_tables(new_arms)[0], 142)
    steps = seeded(phase3.step_rows(new_arms), 142)
    raw_steps = (step for arm in new_arms for step in arm.steps)
    for row, source in zip(steps, raw_steps, strict=True):
        row.update({f"native_loss_{name}": value
                    for name, value in sorted(source.get("native_loss_parts", {}).items())})
    output.mkdir(parents=True, exist_ok=False)
    summaries, comparisons = {}, {}
    for kind, rows in measured.items():
        metric_rows = spans(kind, rows, endpoints)
        summaries[kind], comparisons[kind] = combine(kind, metric_rows), paired(kind, metric_rows)
        name = report_seed42.TABLES[kind]
        phase2.csv_rows(output / f"{name}.csv", rows)
        phase2.csv_rows(output / f"partial_{name}.csv", seeded(phase2.measured_rows(incomplete, kind), 142))
        phase2.csv_rows(output / f"val_{kind}_by_span.csv", metric_rows)
        phase2.csv_rows(output / f"val_{kind}_two_seed.csv", summaries[kind])
        phase2.csv_rows(output / f"val_{kind}_paired.csv", comparisons[kind])
    phase2.csv_rows(output / "val_best_and_last.csv", endpoints)
    phase2.csv_rows(output / "train_by_epoch.csv", training)
    phase2.csv_rows(output / "seed142_training_steps.csv", steps)
    status = describe(new_arms)
    summary = {"schema": "PCSS_PHASE4_TWO_SEED_REPORT_V1", "status": "COMPLETE" if len(completed) == len(ARMS) else "PARTIAL",
               "seed42_val_receipts": len(prior["overall"]), "seed142_val_receipts": sum(x["val_receipts"] for x in status.values()),
               "seed142_promoted_val_receipts": sum(len(a.evaluations) * len(pilot.JOBS) for a in completed),
               "seed142": status, "seed142_controls_sha256": identities, "seed142_train_parity": parity,
               "seed142_replay_vs_seed42": replay["seed42_comparison"],
               "source_phase2_acceptance_sha256": phase3.P2_ACCEPTANCE_SHA,
               "source_phase3_acceptance_sha256": report_seed42.PHASE3_ACCEPTANCE,
               "val_files_sha256": accepted["val_files_sha256"], "evaluator_sha256": accepted["evaluator_sha256"],
               "verify_checkpoint_binaries": verify, "primary_mask_ap": primary(summaries["overall"]),
               "primary_paired_mask_ap": primary(comparisons["overall"]), "comparison_notes": phase2.NOTE}
    write_json_exclusive(output / "summary.json", summary)
    markdown(output / "REPORT.md", status, summaries["overall"], comparisons["overall"])
    if figures:
        from .report_figures import render
        render(output, measured, summaries, comparisons, training)
    with (output / "SHA256SUMS").open("x", encoding="utf-8", newline="\n") as stream:
        for path in sorted(p for p in output.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
            stream.write(f"{sha256(path)}  {path.name}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase4-run", required=True, type=Path)
    parser.add_argument("--phase2-results", required=True, type=Path)
    parser.add_argument("--phase3-results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify-checkpoints", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    report(args.phase4_run, args.phase2_results, args.phase3_results, args.output,
           verify=args.verify_checkpoints, figures=not args.skip_figures)


if __name__ == "__main__":
    main()
