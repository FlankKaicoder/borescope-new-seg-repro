"""CPU invariants for grid distances, repeated groups, native tie handling and missing classes."""

import argparse
from pathlib import Path

import numpy as np

from scripts.pcss_phase6b.analysis import common as c
from scripts.pcss_phase6b.analysis import native_order as p6
from . import bootstrap as boot, native_order, stats


def geometry():
    x = np.zeros((5, 7), dtype=bool)
    x[0, 0] = 1
    for i, j, expected in ((0, 0, [1, 1]), (1, 0, [1, 1]), (1, 1, [0, 1]), (2, 0, [0, 1]), (2, 1, [0, 0])):
        y = np.zeros_like(x)
        y[i, j] = 1
        c.require(stats.f1(x, y) == expected, "Pixel tolerance")
    c.require(stats.edge(np.ones_like(x)).sum() == 20, "Border padding")
    c.require(stats.edge(np.ones((3, 3))).sum() == 8, "Interior erosion")
    c.require(native_order.NATIVE == p6.NATIVE, "Native reducer byte identity")


def repeat_identity(data, table):
    ids, counts = boot.sample_plan(table)
    c.require(counts.shape == (2090, 89) and np.all(counts[:2001].sum(1) == 89)
              and np.all(counts[2001:].sum(1) == 88), "Draw denominators")
    samples, nt, prepared = boot.prepare(data, table)
    raw = boot.resample(samples, nt, prepared, limit=6)
    groups = table[1]
    images = data["images"]
    group = np.array([ids[groups[k]] for k in images])
    for i in range(6):
        weights = counts[i, group]
        pred = np.repeat(np.arange(len(data["pred_cls"])), np.repeat(weights, data["n_pred"]))
        target = np.repeat(data["target_cls"], np.repeat(weights, data["n_gt"]))
        if len(np.unique(target)) != 7:
            continue
        ranks = np.argsort(data["order"])
        order = np.argsort(ranks[pred], kind="stable")
        row = {k: data[k][pred] for k in ("conf", "tp_m", "tp", "pred_cls")}
        row["target_cls"] = target
        for j, domain in enumerate(stats.DOMAINS):
            direct = c.ap_matrix([row], domain, order)
            c.require(np.allclose(raw[i, j, 2:, 0], direct.mean(1), rtol=0, atol=1e-12)
                      and np.allclose(raw[i, j, 2:, 1], direct[:, 0], rtol=0, atol=1e-12)
                      and np.allclose(raw[i, j, 2:, 2], direct[:, 5], rtol=0, atol=1e-12),
                      "Repeated-group AP equivalence")
    nt[0, 5] = 0
    raw = boot.resample(samples, nt, prepared, limit=1)
    c.require(np.isnan(raw[0, :, 0]).all() and np.isfinite(raw[0, :, 1]).all()
              and np.isnan(raw[0, :, 7]).all(), "Tip omission propagates through macro7 only")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gt", type=Path, required=True)
    cli.add_argument("--samples", type=Path, required=True)
    cli.add_argument("--replay", type=Path, required=True)
    args = cli.parse_args()
    geometry()
    table = c.load_gt_rows(args.gt)
    _, jobs, _, _ = boot.read_plan([args.replay], [args.samples])
    for key in sorted(jobs):
        repeat_identity(boot.read_sample(*jobs[key]), table)
    print("PASS geometry, pinned sort, group denominators, repeated-draw parity, missing classes", len(jobs))


if __name__ == "__main__":
    main()
