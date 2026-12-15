"""Summarize all standard endpoints without using them for partial-run screening."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.pcss_phase6b.analysis import common as c, compare as p6
from . import bootstrap, run

FIELDS = ("ap50_95", *(f"ap{k}" for k in range(50, 100, 5)))


def endpoints(replays):
    groups = defaultdict(list)
    for replay in replays:
        bootstrap.verify(replay)
        for r in run.csv_rows(replay/"aps.csv"):
            for flag in ("best", "last", "tail"):
                if r[flag] == "True":
                    groups[r["task"], r["seed"], r["role"], flag, r["domain"], r["label"]].append(r)
    rows = []
    for key, group in groups.items():
        task, seed, role, span, domain, label = key
        epochs = [int(r["epoch"]) for r in group]
        c.require(len(epochs) == (6 if span == "tail" else 1)
                  and epochs == list(range(epochs[0], epochs[-1]+1, 5)), "Endpoint identity")
        values = np.array([[float(r[k]) for k in FIELDS] for r in group])
        c.require(np.allclose(values[:, 0], values[:, 1:].mean(1), rtol=0, atol=1e-12), "AP ten-threshold mean")
        mean = dict(zip(FIELDS, values.mean(0), strict=True))
        rows.append(dict(task=task, seed=seed, role=role, span=span, first=epochs[0], final=epochs[-1],
                         points=len(group), domain=domain, label=label, **mean))
    return rows


def contrasts(rows, pairs):
    index = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ("role", "span", "domain", "label"))
        index[r["task"]][key] = r
    out = []
    for ref, candidate in pairs:
        c.require(ref in index and candidate in index, "Unknown arm")
        for key in sorted(set(index[ref]) & set(index[candidate])):
            a, b = index[ref][key], index[candidate][key]
            role, span, domain, label = key
            out.append(dict(reference=ref, candidate=candidate, seed_a=a["seed"], seed_b=b["seed"],
                role=role, span=span, domain=domain, label=label, epoch_a=a["final"], epoch_b=b["final"],
                **{k+"_pp": 100*(b[k]-a[k]) for k in FIELDS}))
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", type=Path, action="append", required=True)
    cli.add_argument("--bootstrap", type=Path, required=True)
    cli.add_argument("--pair", nargs=2, action="append")
    cli.add_argument("--history", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    c.require(bool(args.pair) != bool(args.history), "Historical or explicit pairs")
    proof = c.read(args.bootstrap/"BOOTSTRAP.json")
    sources = {t: c.sha256(p/"REPLAY.json") for p in args.replay for t in bootstrap.verify(p)["inputs"]}
    c.require(proof["sources"] == sources and proof["status"] == "PASS" and proof["groups"] == 89
              and proof["draws"] == 2000 and proof["changes_sha256"] == c.sha256(args.bootstrap/"changes.csv")
              and proof["paired_sha256"] == c.sha256(args.bootstrap/"paired.csv"), "Unpinned paired results")
    if args.history:
        c.require(set(sources) == set(run.P5) | set(run.P6), "Historical tasks")
        pairs = [("P5J0", "P5J1"), ("P5J1", "P5J2"), ("P5J0", "P5J2"),
                 ("T02", "T04"), ("T04", "T05"), ("T02", "T05"),
                 ("T06", "T07"), ("T07", "T08"), ("T06", "T08"),
                 ("P5J0", "T02"), ("P5J1", "T04"), ("P5J2", "T05")]
    else:
        pairs = args.pair
    rows = endpoints(args.replay)
    diffs = contrasts(rows, pairs)
    out = c.outdir(args.out)
    c.csv_out(out/"endpoints.csv", rows)
    c.csv_out(out/"contrasts.csv", diffs)
    phase5 = None
    if args.history:
        historical = []
        for task, arm in run.P5.items():
            spans, _ = p6.ref_spans(arm)
            historical.extend(dict(task=task, **s) for s in spans)
            for d in ("mask", "box"):
                expected, = [r for r in rows if r["task"] == task and r["role"] == "MASTER" and
                             r["span"] == "best" and r["domain"] == d and r["label"] == "macro7"]
                actual, = [r for r in spans if r["role"] == "MASTER" and r["mode"] == "STANDARD"
                           and r["span"] == "BEST"]
                c.require(actual["epoch"] == expected["final"] and all(
                    abs(actual[d+"_"+k]-expected[k]) <= 1e-12 for k in ("ap50", "ap50_95")),
                    "Historical summary deviates from prediction replay")
        c.csv_out(out/"phase5_summary.csv", historical)
        phase5 = dict(reference=p6.REF_PIN, spans=c.sha256(out/"phase5_summary.csv"))
    c.save_json(out/"AUDIT.json", dict(status="PASS", split="VAL", gt=c.GT_SHA, val=run.val.VAL_FILES_SHA,
        tasks=sources, samples=proof["paired_arms"], bootstrap=c.sha256(args.bootstrap/"BOOTSTRAP.json"), phase5=phase5,
        endpoints=c.sha256(out/"endpoints.csv"), contrasts=c.sha256(out/"contrasts.csv"),
        public_rows=dict(endpoints=len(rows), contrasts=len(diffs), intervals=proof["intervals"],
                         changes=proof["changes"]), historical=bool(args.history)))
    print("PASS", len(rows), len(diffs), c.sha256(out/"AUDIT.json"))


if __name__ == "__main__":
    main()
