"""Paired grouped bootstrap for completed endpoints. Keep the native confidence tie order."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.pcss_phase6b.analysis import common as c
from . import run, stats

N = 2000
SEED = 20261213
GRID = np.linspace(0., 1., 101)
MEASURES = ("AP50_95", "AP50", "AP75")


def sample_plan(table):
    _, groups, _, _ = table
    ids = {g: i for i, g in enumerate(sorted(set(groups.values())))}
    m = len(ids)
    c.require(m == 89, "Group count")
    draws = np.random.default_rng(SEED).integers(m, size=(N, m))
    counts = np.zeros((N, m), dtype=int)
    np.add.at(counts, (np.arange(N)[:, None], draws), 1)
    return ids, np.vstack((np.ones(m, dtype=int), counts, 1-np.eye(m, dtype=int)))


def prepare(data, table, reverse=False):
    _, groups, _, _ = table
    ids, samples = sample_plan(table)
    images = data["images"]
    c.require(len(images) == len(groups) and set(images) == set(groups), "Image group alignment")
    bucket = np.array([ids[groups[i]] for i in images])
    gt_id = np.repeat(bucket, data["n_gt"])
    classes = data["target_cls"].astype(int)
    counts = np.zeros((len(ids), 7), dtype=int)
    np.add.at(counts, (gt_id, classes), 1)
    nt = samples @ counts
    order = data["order"].copy()
    c.require(np.array_equal(np.sort(order), np.arange(len(order))), "Native rank permutation")
    scores = data["conf"][order]
    c.require(np.all(np.diff(scores) <= 0.), "Native descending scores")
    if reverse:
        begin = np.r_[0, np.flatnonzero(np.diff(scores)) + 1, len(order)]
        for left, right in zip(begin[:-1], begin[1:], strict=True):
            order[left:right] = order[left:right][::-1]
    pred_group = np.repeat(bucket, data["n_pred"])
    tp = np.stack([data["tp_m"], data["tp"]], axis=1)
    prepared = []
    for cls in range(7):
        selected = order[data["pred_cls"][order] == cls]
        # All-zero suffixes matter. Native integration places a zero-precision sentinel at final recall.
        prepared.append((pred_group[selected], tp[selected]))
    return samples, nt, prepared


def resample(samples, nt, prepared, limit=None):
    """Native 101-point interpolation. The 7 predefined class slots are never dropped."""
    n = len(samples) if limit is None else limit
    out = np.full((n, 2, 7, 10), np.nan)
    for cls, (groups, flags) in enumerate(prepared):
        for k in range(n):
            total = nt[k, cls]
            if not total:
                continue
            tp = np.repeat(flags, samples[k, groups], axis=0)
            if not len(tp):
                out[k, :, cls] = 0.
                continue
            good = tp.cumsum(0)
            precision = good/np.arange(1, len(good)+1)[:, None, None]
            recall = good/total
            xp = np.empty((2, 10, len(tp)+3))
            xp[:, :, 0] = 0.
            xp[:, :, 1:-2] = recall.transpose(1, 2, 0)
            xp[:, :, -2] = recall[-1]
            xp[:, :, -1] = 1.
            yp = np.zeros_like(xp)
            yp[:, :, 0] = 1.
            yp[:, :, 1:-2] = precision.transpose(1, 2, 0)
            np.maximum.accumulate(yp[:, :, ::-1], axis=2, out=yp[:, :, ::-1])
            for domain in range(2):
                for threshold in range(10):
                    values = np.interp(GRID, xp[domain, threshold], yp[domain, threshold])
                    out[k, domain, cls, threshold] = .01*(values.sum()-.5*(values[0]+values[-1]))
    with_macro = np.concatenate((out.mean(2, keepdims=True), np.delete(out, 5, axis=2).mean(2, keepdims=True), out),
                                axis=2)
    return np.stack((with_macro.mean(3), with_macro[:, :, :, 0], with_macro[:, :, :, 5]), axis=3)


def read_sample(path, pin):
    c.require(c.sha256(c.safe(path)) == pin, "Resampling source")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def run_one(item):
    path, pin, gt, dest = item
    data, table = read_sample(path, pin), c.load_gt_rows(gt)
    result = resample(*prepare(data, table))
    reverse = resample(*prepare(data, table, reverse=True), limit=1)[0]
    target = dest/path.name
    with target.open("xb") as stream:
        np.savez_compressed(stream, values=result, reversed_ties=reverse)
    print(path.stem, "PASS paired resamples", flush=True)
    return path.stem, result, reverse, c.sha256(target)


def verify(replay):
    seal = c.read(replay/"REPLAY.json")
    c.require(seal["status"] == "PASS" and seal["gt"] == c.GT_SHA
              and set(seal["tables"]) == set(run.DATA), "Completed replay required")
    for key, pin in seal["tables"].items():
        c.require(c.sha256(c.safe(replay/(key+".csv"))) == pin, "Replay table changed")
    return seal


def name(row):
    return f'{row["task"]}_{row["role"]}_{int(row["epoch"]):03d}'


def read_plan(replay_dirs, private_dirs):
    c.require(len(replay_dirs) == len(private_dirs) > 0, "Pair public and private replay directories")
    sources, jobs, aliases, aps = {}, {}, {}, {}
    for replay, private in zip(replay_dirs, private_dirs, strict=True):
        seal = verify(replay)
        c.require(not set(sources).intersection(seal["inputs"]), "Ambiguous task identity")
        sources.update({k: c.sha256(replay/"REPLAY.json") for k in seal["inputs"]})
        for row in run.csv_rows(replay/"identities.csv"):
            if not row["sample"]:
                continue
            key = name(row)
            c.require(key not in jobs, "Duplicate sample identity")
            jobs[key] = (private/(key+".npz"), row["sample"])
            for role in ("best", "last"):
                if row[role] == "True":
                    aliases[row["task"], row["role"], role] = key
        for row in run.csv_rows(replay/"aps.csv"):
            key = name(row)
            if key in jobs:
                arr = aps.setdefault(key, np.full((2, len(stats.LABELS), len(MEASURES)), np.nan))
                arr[stats.DOMAINS.index(row["domain"]), stats.LABELS.index(row["label"])] = [
                    float(row[m.lower()]) for m in MEASURES]
    return sources, jobs, aliases, aps


def historical_pairs(aliases):
    result = []
    for tasks in [tuple(run.P5), ("T02", "T04", "T05"), ("T06", "T07", "T08")]:
        roles = ("MASTER",) if tasks[0] in run.P5 else c.ROLES
        for role in roles:
            for span in (("best",) if tasks[0] in run.P5 else ("best", "last")):
                a, b, d = (aliases[t, role, span] for t in tasks)
                result.extend([(a, b, span), (b, d, span), (a, d, span)])
    for i, task in enumerate(("T02", "T04", "T05")):
        result.append((aliases[f"P5J{i}", "MASTER", "best"], aliases[task, "MASTER", "best"], "phase_change"))
    for ref, candidate in (("T02", "T04"), ("T06", "T07")):
        for epoch in run.SPECIAL[ref]:
            result.append((f"{ref}_MASTER_{epoch:03d}", f"{candidate}_MASTER_{epoch:03d}", "aligned"))
    return result


def summarize_delta(ref, candidate, span, diff, tie_change):
    rows = []
    for d, domain in enumerate(stats.DOMAINS):
        for k, label in enumerate(stats.LABELS):
            for j, metric in enumerate(MEASURES):
                raw = 100*diff[:, d, k, j]
                observed, resamples, omitted = raw[0], raw[1:N+1], raw[N+1:]
                valid = np.isfinite(resamples)
                keep = np.isfinite(omitted)
                c.require(keep.any() and valid.any() and np.isfinite(observed), "No valid contrast")
                q025, q975 = np.quantile(resamples[valid], [.025, .975])
                rows.append(dict(reference=ref, candidate=candidate, span=span, domain=domain, label=label,
                    metric=metric, observed_pp=observed, draws=N, valid=int(valid.sum()), q025_pp=q025,
                    q975_pp=q975, fraction_positive=(resamples[valid] > 0).mean(), loo_valid=int(keep.sum()),
                    loo_min_pp=omitted[keep].min(), loo_max_pp=omitted[keep].max(),
                    reversed_ties_pp=100*tie_change[d, k, j]))
    return rows


def make_contrasts(pairs, cache, results, table, aliases, history):
    intervals, changes = [], []
    for ref, candidate, span in pairs:
        a, b = results[ref], results[candidate]
        intervals.extend(summarize_delta(ref, candidate, span, b[0]-a[0], b[1]-a[1]))
        label = dict(reference=ref, candidate=candidate, span=span)
        # A nearest attainable operating point can miss 125 TP if a tied score group skips it.
        i = stats.POINTS.index("nearest_125")
        exact = all(int(cache[k]["hits"][i].sum()) == 125 for k in (ref, candidate))
        changes.extend(row for row in stats.paired(label, cache[ref], cache[candidate], table)
                       if row["point"] != "nearest_125" or exact)
    if history:
        for role in c.ROLES:
            for span in ("best", "last"):
                for x, y in ((0, 1), (1, 2), (0, 2)):
                    values = []
                    for triple in (("T02", "T04", "T05"), ("T06", "T07", "T08")):
                        a, b = (results[aliases[triple[j], role, span]] for j in (x, y))
                        values.append((b[0]-a[0], b[1]-a[1]))
                    intervals.extend(summarize_delta(f"J{x}_{role}_avg", f"J{y}_{role}_avg", span,
                        .5*(values[0][0]+values[1][0]), .5*(values[0][1]+values[1][1])))
        for x, y in ((0, 1), (1, 2), (0, 2)):
            values = []
            for triple in (("P5J0", "P5J1", "P5J2"), ("T02", "T04", "T05")):
                a, b = (results[aliases[triple[j], "MASTER", "best"]] for j in (x, y))
                values.append((b[0]-a[0], b[1]-a[1]))
            intervals.extend(summarize_delta(f"P5_J{y}-J{x}", f"P6_J{y}-J{x}", "interaction_seed42",
                                             values[1][0]-values[0][0], values[1][1]-values[0][1]))
    return intervals, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("replay", "samples"):
        parser.add_argument("--"+key, type=Path, action="append", required=True)
    for key in ("gt", "out", "private"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("REFERENCE", "CANDIDATE"))
    args = parser.parse_args()
    c.require(bool(args.pair) != bool(args.history), "Either historical or explicit complete pairs")
    sources, jobs, aliases, aps = read_plan(args.replay, args.samples)
    if args.history:
        c.require(set(sources) == set(run.P6) | set(run.P5), "Historical coverage")
        pairs = historical_pairs(aliases)
    else:
        pairs = [(aliases[a, role, span], aliases[b, role, span], span) for a, b in args.pair
                 for role in c.ROLES for span in ("best", "last")
                 if (a, role, span) in aliases and (b, role, span) in aliases]
        c.require(all(any(j[0].startswith(a+"_MASTER_") and j[1].startswith(b+"_MASTER_") for j in pairs)
                      for a, b in args.pair), "No matched MASTER endpoints")
    table = c.load_gt_rows(args.gt)
    c.require(not args.private.resolve().is_relative_to(c.BASE)
              and not args.out.resolve().is_relative_to(args.private.resolve())
              and not args.private.resolve().is_relative_to(args.out.resolve())
              and not args.out.exists() and not args.private.exists(), "Fresh private/public destinations")
    for root in args.replay+args.samples:
        c.require(not args.out.resolve().is_relative_to(root.resolve())
                  and not args.private.resolve().is_relative_to(root.resolve()), "No writes under existing evidence")
    dest = c.outdir(args.private)
    results, hashes = {}, {}
    used = sorted({key for a, b, _ in pairs for key in (a, b)})
    items = [(*jobs[key], args.gt, dest) for key in used]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, values, reverse, sha in pool.map(run_one, items):
            c.require(np.allclose(aps[key], values[0], rtol=0, atol=1e-12), "Observed AP deviates")
            results[key] = (values, reverse)
            hashes[key] = sha
    samples = {key: read_sample(*jobs[key]) for key in used}
    intervals, changes = make_contrasts(pairs, samples, results, table, aliases, args.history)
    out = c.outdir(args.out)
    c.csv_out(out/"paired.csv", intervals)
    c.csv_out(out/"changes.csv", changes)
    c.save_json(out/"BOOTSTRAP.json", dict(status="PASS", split="VAL", gt=c.GT_SHA, sources=sources,
        numpy=np.__version__, seed=SEED, draws=N, groups=89, paired_arms=len(results), intervals=len(intervals),
        changes=len(changes), samples=hashes, paired_sha256=c.sha256(out/"paired.csv"),
        changes_sha256=c.sha256(out/"changes.csv")))
    print("PASS", len(intervals), len(changes))


if __name__ == "__main__":
    main()
