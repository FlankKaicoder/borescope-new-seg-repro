"""Validate public seals and optionally replay the saved private grouped contrasts without a model."""

import argparse
from pathlib import Path

import numpy as np

from scripts.pcss_phase6b.analysis import common as c
from . import bootstrap as bs, check, report, run


def same_table(path, data):
    actual = run.csv_rows(path)
    c.require(len(data) == len(actual) and all(
        {k: str(v) if v is not None else "" for k, v in expected.items()} == observed
        for expected, observed in zip(data, actual, strict=True)), "Derived table differs")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--public", type=Path, default=c.BASE/"results/pcss_phase7/a04")
    cli.add_argument("--private", type=Path)
    cli.add_argument("--gt", type=Path)
    args = cli.parse_args()
    c.require(bool(args.private) == bool(args.gt), "Provide both private root and VAL index or neither")
    replay = args.public/"replay01"
    paired = args.public/"paired01"
    audit = args.public/"audit01"
    check.geometry()
    seal, proof, final = bs.verify(replay), c.read(paired/"BOOTSTRAP.json"), c.read(audit/"AUDIT.json")
    c.require(final["status"] == proof["status"] == "PASS" and final["historical"] is True
              and final["split"] == proof["split"] == seal["split"] == "VAL"
              and c.GT_SHA == final["gt"] == proof["gt"] == seal["gt"]
              and final["tasks"] == proof["sources"] == {k: c.sha256(replay/"REPLAY.json") for k in (*run.P5, *run.P6)}
              and seal["done"] == {k: v[1] for k, v in run.P6.items()} and seal["val"] == run.val.VAL_FILES_SHA
              and final["samples"] == proof["paired_arms"] == 28 and proof["draws"] == bs.N == 2000
              and proof["groups"] == 89 and proof["seed"] == bs.SEED
              and seal["sizes"]["identities"] == 483 and seal["sizes"]["native"] == 960,
              "Historical scope")
    c.require(final["bootstrap"] == c.sha256(paired/"BOOTSTRAP.json")
              and proof["paired_sha256"] == c.sha256(paired/"paired.csv")
              and proof["changes_sha256"] == c.sha256(paired/"changes.csv")
              and final["endpoints"] == c.sha256(audit/"endpoints.csv")
              and final["contrasts"] == c.sha256(audit/"contrasts.csv")
              and final["phase5"]["spans"] == c.sha256(audit/"phase5_summary.csv")
              and final["phase5"]["reference"] == report.p6.REF_PIN, "Public result integrity")
    same_table(audit/"endpoints.csv", report.endpoints([replay]))
    points = run.csv_rows(replay/"points.csv")
    c.require(sum(row["point"] == "nearest_125" and row["exact_target"] == "True" for row in points) == 28,
              "Equal TP was not reached")
    print("PASS public historical audit", c.sha256(audit/"AUDIT.json"))
    if args.private:
        table = c.load_gt_rows(args.gt)
        _, jobs, aliases, aps = bs.read_plan([replay], [args.private/"replay01"])
        samples = {k: bs.read_sample(*v) for k, v in jobs.items()}
        pairs = bs.historical_pairs(aliases)
        results = {}
        c.require(set(jobs) == set(proof["samples"]), "Private task set")
        for k, pin in proof["samples"].items():
            path = args.private/"paired01"/(k+".npz")
            c.require(c.sha256(c.safe(path)) == pin, "Private sample identity")
            with np.load(path, allow_pickle=False) as data:
                values, reverse = data["values"], data["reversed_ties"]
            c.require(values.shape == (2090, 2, 9, 3) and reverse.shape == (2, 9, 3)
                      and np.allclose(aps[k], values[0], atol=1e-12, rtol=0), "Resampling baseline")
            results[k] = values, reverse
        intervals, changes = bs.make_contrasts(pairs, samples, results, table, aliases, True)
        same_table(paired/"paired.csv", intervals)
        same_table(paired/"changes.csv", changes)
        print("PASS private samples and reconstructed tables", len(samples), len(intervals), len(changes))


if __name__ == "__main__":
    main()
