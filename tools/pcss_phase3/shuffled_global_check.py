"""Bound cross-batch C5 feasibility using exactly the frozen donor-image-slot marginals."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

from tools.exp18.common import require, write_json_exclusive
from tools.exp18.native_adapter import _replay_reference

from .shuffled_audit import FROZEN_SUMMARY_SHA256, REFERENCE, REPLAY


def can_assign(histogram):
    """Return the exact largest legal slot assignment before spatial constraints."""
    counts_by_group = Counter()
    group_by_hash = {}
    cross_group_hash = False
    for (group, n_sha), count in histogram.items():
        counts_by_group[group] += count
        cross_group_hash |= group_by_hash.setdefault(n_sha, group) != group
    total = sum(counts_by_group.values())
    if not cross_group_hash:
        # Complete bipartite graph except for same-group components. A left-side
        # subset of two or more groups reaches every right-side group, so only
        # the largest single group can contribute a Hall deficiency.
        return total - max(0, 2 * max(counts_by_group.values()) - total), "hall_group_bound"

    pairs = sorted(histogram)
    n = len(pairs)
    source, sink = 2 * n, 2 * n + 1
    row, col, value = [], [], []

    def edge(i, j, capacity):
        row.append(i)
        col.append(j)
        value.append(capacity)

    for i, (group, n_sha) in enumerate(pairs):
        count = histogram[group, n_sha]
        edge(source, i, count)
        edge(i + n, sink, count)
        for j, (other_group, other_sha) in enumerate(pairs):
            if group != other_group and n_sha != other_sha:
                edge(i, j + n, min(count, histogram[other_group, other_sha]))
    graph = coo_matrix((np.asarray(value, dtype=np.int64), (row, col)), shape=(sink + 1, sink + 1)).tocsr()
    return int(maximum_flow(graph, source, sink).flow_value), "capacitated_exact_flow"


def sample_slots(step):
    matching = step["matching"]
    regions = defaultdict(list)
    for candidate in matching["selected_candidates"]:
        regions[candidate["a_slot"]].append(candidate)
    expected_slots = set(matching["selected_a_slots"])
    replay = {entry["a_slot"]: entry for entry in step["N_replay"]}
    require(set(regions) == expected_slots == set(replay), "C2 source/image/ROI exposure scope changed")
    for slot, group in sorted(regions.items()):
        hashes = {r["n_sha256"] for r in group}
        group_ids = {r["group_id"] for r in group}
        require(hashes == {replay[slot]["n_sha256"]} and len(group_ids) == 1,
                "One frozen image slot has inconsistent source identity")
        class_version = Counter((r["class_id"], r["repair_version"]) for r in group)
        bucket = tuple(sorted((cls, version, count) for (cls, version), count in class_version.items()))
        yield bucket, (next(iter(group_ids)), next(iter(hashes)))


def bucket_results(buckets):
    failed = []
    methods = Counter()
    for bucket, histogram in sorted(buckets.items()):
        matched, method = can_assign(histogram)
        methods[method] += 1
        slots = sum(histogram.values())
        if matched != slots:
            failed.append({"class_repair_multiset": [{"class_id": cls, "repair_family": version, "count": count}
                                                     for cls, version, count in bucket], "slots": slots,
                           "distinct_source_groups": len({group for group, _ in histogram}),
                           "distinct_n_hashes": len({n_sha for _, n_sha in histogram}),
                           "maximum_matched_slots": matched, "slot_shortfall": slots - matched,
                           "roi_exposure_shortfall": (slots - matched) * sum(x[2] for x in bucket), "method": method})
    return failed, dict(methods)


def check():
    global_buckets = defaultdict(Counter)
    cases = []
    slots = exposures = steps = 0
    for epoch in range(200):
        epoch_buckets = defaultdict(Counter)
        for step in _replay_reference(REPLAY, REFERENCE, epoch):
            steps += 1
            for bucket, identity in sample_slots(step):
                epoch_buckets[bucket][identity] += 1
                global_buckets[bucket][identity] += 1
                slots += 1
                exposures += sum(row[2] for row in bucket)
        failed, _ = bucket_results(epoch_buckets)
        cases.append({"epoch": epoch + 1, "buckets": len(epoch_buckets), "impossible_buckets": len(failed),
                      "slot_shortfall": sum(row["slot_shortfall"] for row in failed),
                      "roi_exposure_shortfall": sum(row["roi_exposure_shortfall"] for row in failed)})
    require((slots, exposures, steps) == (20470, 22437, 4200), "Full frozen C2 geometry roster differs")
    failed, methods = bucket_results(global_buckets)
    status = "HOLD_NO_CLOSED_GLOBAL_N_SLOT_MARGINAL" if failed else "NECESSARY_GLOBAL_BOUND_FEASIBLE_ONLY"
    return {"status": status, "n_image_slots": slots, "roi_exposures": exposures, "steps": steps,
            "replay_summary_sha256": FROZEN_SUMMARY_SHA256, "bucket_count": len(global_buckets),
            "assignment_methods": methods, "impossible_bucket_count": len(failed), "impossible_buckets": failed,
            "global_slot_shortfall": sum(row["slot_shortfall"] for row in failed),
            "global_roi_exposure_shortfall": sum(row["roi_exposure_shortfall"] for row in failed),
            "epochs_with_shortfall": sum(row["slot_shortfall"] > 0 for row in cases),
            "within_epoch_slot_shortfall": sum(row["slot_shortfall"] for row in cases),
            "within_epoch_roi_exposure_shortfall": sum(row["roi_exposure_shortfall"] for row in cases),
            "within_epoch": cases, "test_reads": 0, "val_reads": 0, "model_forwards": 0,
            "relaxed_constraints": ["per-step unique donor image and geometry", "Valid footprint", "augmentation identity"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check()
    write_json_exclusive(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key not in ("within_epoch", "impossible_buckets")}),
          flush=True)
