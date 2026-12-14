"""Join the sealed A0 histories and verified geometry. Emit private schedules and anonymous aggregates."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from tools.exp18.common import digest, require, sha256 as file_sha, write_json_exclusive
from .evidence import (CLASSES, CATALOGUE, GEOM, LEDGERS, PACK, PAIRS, REVIEW, ROOT, ROUND, SCREEN, SEEDS,
                       SIZES, TRAIN, WEIGHTS, checked, metadata, opinion, output, serial, table)
from .schedule import Allocation, Batch, Cell, aperture, exposures, stock, validate

SOURCE_PIN = "39ea6fe95c22683e5477968b0052213ec1f94d084bb07489cb9d8814079b9ec1"
OUTPUT = ROOT / "results/pcss_phase6b/b04"
FROZEN = ("native", "trace", "matching", "historical", "target")
HEAD = "B04_PCSS_TRAIN_GEOMETRY_V1"


def read_shard(bridge, seed, part):
    base = bridge / f"s{seed}e{part}"
    path = base / "PASS.json"
    require(path.resolve(strict=True) == path and base.parent == bridge, "Unexpected shard path")
    info = json.loads(path.read_bytes())
    require((info["status"], info["schema"], info["seed"], info["native_identity"],
             info["paired_identity"], info["model_updates"]) == ("PASS", HEAD, seed, TRAIN, CATALOGUE, 0)
            and set(info["guard"]) == {"blocked_CUDA", "blocked_TEST", "blocked_delete", "blocked_load",
                                       "blocked_real_model", "blocked_write", "verified_CPU_loads"}
            and not any(info["guard"].values()), "CPU scope")
    rows = [json.loads(v) for v in gzip.decompress(checked(base / "geometry.jsonl.gz",
                                                           info["archive_sha256"])).splitlines()]
    expected = [1] if part == 1 else list(range(part, 201, 3))
    require(len(rows) == len(expected)*21 and len(info["epochs"]) == len(expected), "Shard incomplete")
    for j, e in enumerate(expected):
        event, epoch = info["epochs"][j], rows[j*21:(j+1)*21]
        require(event["seed"] == seed and event["epoch"] == e and event["digest"] == digest(epoch)
                and event["candidates"] == sum(len(r["candidates"]) for r in epoch)
                and event["historical"] == sum(len(r["historical"]) for r in epoch)
                and [r["step"] for r in epoch] == list(range(e*21-20, e*21+1)), "Shard metadata")
    return rows, info, file_sha(path)


def batch(frozen, row, roster, seed):
    """Check a historical reference. A new recipe must bind its own replay before using schedule.Batch."""
    require(all(frozen[k] == row[k] for k in FROZEN) and row["step"] == frozen["step"]
            and (seed != 42 or row["candidate_digest"] == frozen["candidate_digest"]), "Frozen step mismatch")
    cells = {k: Cell(*rest) for k, *rest in row["candidates"]}
    require(len(cells) == len(row["candidates"]) and cells.keys() <= roster.keys(), "Candidate identity collision")
    expected = {int(c): n for c, n in frozen["count"].items() if n}
    require(Counter(int(roster[k]["class_id"]) for k in cells) == expected, "Candidate class totals")
    sources = {}
    for k, c in cells.items():
        x = roster[k]
        require(0 <= c.slot < (28 if frozen["step"] % 21 == 0 else 32) and c.p3 > 0 and min(c.fg, c.bg, c.invalid) >= 0
                and c.fg+c.bg+c.invalid <= 256 and re.fullmatch(r"[0-9a-f]{64}", c.target)
                and sources.setdefault(c.slot, (x["image_id"], x["n_sha256"])) == (x["image_id"], x["n_sha256"]),
                "Slot or support incoherent")
    require(len({v[0] for v in sources.values()}) == len(sources), "TRAIN image repeated in batch")
    b = Batch(row["step"], row["native"], row["trace"], row["matching"], cells, tuple(row["historical"]))
    require(b.budget(b.original)[1] == frozen["slots"], "N image slots")
    return b


def bind(source, bridge, seed, roster):
    freeze = json.loads(checked(source / "PASS.json", SOURCE_PIN))
    pin = next(r["compressed_sha256"] for r in freeze["runs"] if r["seed"] == seed)
    frozen = gzip.decompress(checked(source / f"frozen{seed}.jsonl.gz", pin)).splitlines()
    packets, events, seals = {}, [], {}
    for part in range(1, 5):
        rows, info, seals[str(part)] = read_shard(bridge, seed, part)
        events.extend(info["epochs"])
        for row in rows:
            t = row["step"]
            require(t not in packets and 1 <= t <= 4200, "Overlap between shards")
            packets[t] = batch(json.loads(frozen[t-1]), row, roster, seed)
    require(len(packets) == len(frozen) == 4200, "Incomplete native replay")
    ordered = [packets[t] for t in range(1, 4201)]
    for s in range(0, 4200, 21):
        epoch = ordered[s:s+21]
        keys = [k for row in epoch for k in row.cells]
        require(len(set(keys)) == len(keys), "A candidate repeated within an epoch")
    info = dict(shard_pass_sha256=seals, sealed_history_sha256=pin,
                cpu_epoch_seconds_sum=round(sum(r["seconds"] for r in events), 3),
                peak_parent_kib=max(r["peak_rss_kib"] for r in events),
                peak_one_child_kib=max(r["child_peak_rss_kib"] for r in events),
                minimum_free_bytes=min(r["free_bytes"] for r in events), events_zero=True)
    return ordered, info


def report(seed, name, rows, roster, plan, candidates, weights, floor):
    counts = exposures(plan)
    coefficient = Counter()
    bins = Counter()
    budgets = []
    for row, keys in zip(rows, plan, strict=True):
        budgets.append(row.budget(keys))
        for k in sorted(keys):
            cell = row.cells[k]
            bins[k, "fg"] += cell.fg
            bins[k, "bg"] += cell.bg
            coefficient[k] += weights[roster[k]["class_name"]] / len(keys)
    total = sum(counts.values())
    overall = sum(coefficient.values())
    summary = dict(seed=seed, schedule=name, rois=total, slots=sum(s for _, s in budgets),
                   active_steps=sum(bool(k) for k, _ in budgets), peak_rois=max(k for k, _ in budgets),
                   peak_slots=max(s for _, s in budgets), polygons=len(counts), images=len({
                       roster[k]["image_id"] for k in counts}), groups=len({roster[k]["group"] for k in counts}),
                   risk_exposures=sum(counts[k] for k in counts if roster[k]["risk"]),
                   floor_shortfall=sum(max(0, floor-counts[k]) for k in roster),
                   coefficient_total=round(overall, 6))
    tables = []
    for label in (*CLASSES, "all"):
        for size in (*SIZES, "all"):
            selected = {k for k, x in roster.items()
                        if label in (x["class_name"], "all") and size in (x["band"], "all")}
            used = {k for k in selected if counts[k]}
            hist = [counts[k] for k in selected]
            n = sum(hist)
            c = sum(candidates[k] for k in selected)
            grouped = Counter()
            for k in used:
                grouped[roster[k]["group"]] += counts[k]
            base = dict(seed=seed, schedule=name, label=label, size=size, approved=len(selected),
                        candidates=c, selected=n, utilization_pct=round(100*n/c, 4) if c else "",
                        unique_polygons=len(used), images=len({roster[k]["image_id"] for k in used}),
                        groups=len(grouped), group_max_pct=round(100*max(grouped.values())/n, 4) if n else "",
                        group_effective_n=round(n*n/sum(v*v for v in grouped.values()), 3) if n else 0,
                        median_including_zero=median(hist) if hist else "", below_floor=sum(v < floor for v in hist),
                        risk_exposures=sum(counts[k] for k in used if roster[k]["risk"]),
                        foreground=sum(bins[k, "fg"] for k in used), background=sum(bins[k, "bg"] for k in used),
                        coefficient_pct=round(100*sum(coefficient[k] for k in sorted(used))/overall, 5))
            tables.append(base)
    return summary, tables, counts


def save_plan(folder, rows, schedules):
    dest = folder / "schedules.jsonl.gz"
    with dest.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as archive:
        for i, b in enumerate(rows):
            schedules_at_step = {}
            for name, selected in schedules.items():
                keys = selected[i]
                entry = [[k, c.slot, c.target] for k, c in b.cells.items() if k in keys]
                require(len(entry) == len(keys), "Incomplete position export")
                schedules_at_step[name] = dict(ks=b.budget(keys), rows=entry)
            archive.write(serial(dict(step=b.step, native=b.native, trace=b.trace, historical_matching=b.matching,
                                      schemes=schedules_at_step)))
    return file_sha(dest)


def constraint_report(source, roster):
    records = {row["polygon"]: row for row in table(source / "constraints42.csv",
               json.loads(checked(source / "PASS.json", SOURCE_PIN))["constraints_sha256"])}
    require(records.keys() == roster.keys(), "Constraint keys")
    result = []
    for group, keys in [(c, [k for k, x in roster.items() if x["class_name"] == c]) for c in CLASSES] + [
            ("tiny Burn", [k for k, x in roster.items() if x["tiny_burn"]]),
            ("tiny Burn historically unused", [k for k, x in roster.items() if x["tiny_burn"] and not int(x["exposure42"])]),
            ("all", list(roster))]:
        counts = Counter()
        for key in keys:
            counts.update({k: int(v or 0) for k, v in records[key].items() if k != "polygon"})
        result.append(dict(label=group, total=sum(counts.values()),
                           **{k: counts[k] for k in ("no_same_class_cross_group", "repair_version", "area",
                                                    "p3", "assignment", "selected")}))
    return result


def report_risk(roster):
    result = []
    for group in ("original", "supplement", "all"):
        for label in (*CLASSES, "all"):
            xs = [x for x in roster.values() if group in ("all", x["origin"]) and label in ("all", x["class_name"])]
            flags = [x for x in xs if x["risk"]]
            result.append(dict(population=group, label=label, examined=len(xs), flagged=len(flags),
                               images=len({x["image_id"] for x in flags}), groups=len({x["group"] for x in flags}),
                               weak=sum("weak_fg_vs_context" in x["risk"] for x in xs),
                               shift=sum("shift_screen" in x["risk"] for x in xs),
                               partial=sum("partial_valid" in x["risk"] for x in xs),
                               exposure42=sum(int(x["exposure42"]) for x in flags),
                               exposure142=sum(int(x["exposure142"]) for x in flags)))
    return result


def run_seed(root, source, seed, roster, states, private, public, weights):
    rows, info = bind(source, root / "bridge", seed, roster)
    old, all_rows, supported, allowed, fixed = stock(roster, states, rows)
    floor = aperture(rows)
    candidates = exposures(all_rows)
    require(floor == 9 and len(candidates) == 521 and sum(candidates.values()) == SEEDS[seed][0]
            and (seed != 42 or all(n == int(roster[k]["eligible42"]) for k, n in candidates.items())),
            "A0 candidate horizon or agreed low-exposure definition changed")
    engine = Allocation(roster, rows, old, allowed, fixed, floor)
    strict = engine.strict()
    first = validate(rows, roster, old, strict, allowed, fixed, floor, True)
    global_plan = engine.global_once()
    second = validate(rows, roster, old, global_plan, allowed, fixed, floor, False)
    require(len(engine.edits) == second["added"], "Double edit")
    schemes = dict(historical=old, strict=strict, global_once=global_plan, all_candidates=all_rows,
                   support_ceiling=supported, quality_ceiling=allowed)
    summaries, strata, group_records = [], [], []
    poly = {k: dict(polygon=k, image=x["image_id"], group=x["group"], label=x["class_name"], size=x["band"],
                    risk=x["risk"], opinion=states[k], evidence=x["evidence"]) for k, x in roster.items()}
    for name, plan in schemes.items():
        summary, grouped, count = report(seed, name, rows, roster, plan, candidates, weights, floor)
        summaries.append(summary)
        strata.extend(grouped)
        groups = defaultdict(list)
        for k, item in poly.items():
            item[name] = count[k]
            groups[item["group"]].append(k)
        group_records.extend(dict(seed=seed, schedule=name, group=g, selected=sum(count[k] for k in keys),
                                  candidates=sum(candidates[k] for k in keys), trusted=len(keys),
                                  covered=sum(bool(count[k]) for k in keys),
                                  risks=sum(bool(roster[k]["risk"]) for k in keys)) for g, keys in sorted(groups.items()))
    require(summaries[0]["coefficient_total"] == summaries[1]["coefficient_total"], "Strict coefficient drift")
    output(private / "per_polygon.csv", list(poly.values()))
    output(private / "per_group.csv", group_records)
    if engine.edits:
        output(private / "exchanges.csv", engine.edits)
    pin = save_plan(private, rows, {k: schemes[k] for k in ("historical", "strict", "global_once")})
    result = dict(seed=seed, status="PASS_OFFLINE_ONLY", floor=floor, source=info,
                  prior_sha256=digest([b.matching for b in rows]), schedules_sha256=pin,
                  strict=first, global_once=second, global_additional=second["added"]-first["added"],
                  different_band_replacements=sum(not x["same_band"] for x in engine.edits),
                  total_candidates=SEEDS[seed][0], support_excluded=sum(map(len, all_rows))-sum(map(len, supported)),
                  quality_extra_excluded=sum(map(len, supported))-sum(map(len, allowed)),
                  same_source_only=True, smoke_passed=False, deployment_or_ap_claim=False)
    output(public / "budgets.csv", summaries)
    output(public / "by_class_scale.csv", strata)
    write_json_exclusive(public / "audit.json", result)
    write_json_exclusive(private / "PASS.json", result)
    print(json.dumps(dict(summary=summaries, details=result), ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp18", required=True, type=Path)
    p.add_argument("--seed", type=int, choices=(42, 142), required=True)
    p.add_argument("--name", default="a0")
    p.add_argument("--history", default="source02")
    p.add_argument("--opinion", default="baseline")
    p.add_argument("--opinion-sha256", default=REVIEW)
    args = p.parse_args()
    require(all(re.fullmatch(r"[a-z0-9_-]+", k) for k in (args.name, args.history, args.opinion)),
            "Invalid snapshot key")
    base = args.exp18.absolute()
    root = base / ROUND / "b04"
    source = root / args.history
    require(base.resolve(strict=True) == base and base.name == "exp18" and root.resolve(strict=True) == root
            and source.resolve(strict=True) == source, "Expected historical TRAIN archive")
    _, roster, _ = metadata(base)
    feedback = root.parent / "b03"
    returns = feedback / "returns"
    require(returns.resolve(strict=True) == returns, "Expected private B03 inbox")
    if any(p.name.startswith("B03_decisions_") and p.suffix.lower() == ".json" for p in returns.iterdir()):
        require(args.opinion != "baseline" and args.opinion_sha256 != REVIEW,
                "New B03 decisions require an updated, validated review table before scheduling")
    states = opinion(roster, feedback / args.opinion / "pcss_review.csv", args.opinion_sha256)
    weights = json.loads(checked(ROOT / "results/pcss_v04/class_weights_20261129/weights.json", WEIGHTS))[
        "weights_by_class"]
    folder = f"{args.name}_seed{args.seed}"
    private, public = root / folder, OUTPUT / folder
    require(not private.exists() and not public.exists(), "Use a new independent release name")
    private.mkdir()
    public.mkdir(parents=True)
    assignment = dict(protocol="B04_PCSS_A0_V1", seed=args.seed, manifest=CATALOGUE, train=TRAIN,
                      source_sha256=SOURCE_PIN, pair_supplement_sha256=PAIRS, previous_coverage=GEOM,
                      previous_screen=SCREEN, opinion_sha256=args.opinion_sha256, replay_sha256=PACK[args.seed][1],
                      historical_ledgers={k: v[1] for k, v in LEDGERS.items()}, weights=WEIGHTS,
                      review_states=dict(Counter(states.values())), model_updates=0, heldout_reads=0)
    write_json_exclusive(public / "inputs.json", assignment)
    if args.seed == 42:
        output(public / "constraints.csv", constraint_report(source, roster))
        output(public / "quality.csv", report_risk(roster))
    run_seed(root, source, args.seed, roster, states, private, public, weights)


if __name__ == "__main__":
    main()
