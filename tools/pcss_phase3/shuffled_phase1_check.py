"""Test the archived Phase 1 donor identities against the frozen C2 population."""

import argparse
from collections import Counter
import json
from pathlib import Path

from tools.exp18.common import require, sha256, write_json_exclusive
from tools.exp18.native_adapter import _replay_reference
from tools.pcss_v04.train_packets import _train_index

from .shuffled_audit import REFERENCE, REPLAY


PHASE1 = Path("/root/autodl-tmp/pcss_phase1_20261207/spatial-01")


def check_archived_donors():
    mapping_path = PHASE1 / "spatial_roi_mapping.json"
    phase1_receipt_path = PHASE1 / "results/spatial_receipt.json"
    receipt = json.loads(phase1_receipt_path.read_bytes())
    require(receipt["private_roi_mapping_sha256"] == sha256(mapping_path)
            and receipt["polygons"] == 497 and receipt["matched_control_polygons"] == 496,
            "The original frozen Phase 1 shuffle roster differs")
    data = json.loads(mapping_path.read_bytes())
    donors = {row["polygon_id"]: row["shuffled_polygon_id"] for row in data.values()}
    require(len(donors) == 497 and list(donors.values()).count(None) == 1,
            "Expected the exact 496/497 Phase 1 matching")
    index = _train_index()
    counts = Counter()
    by_class = {str(c): Counter() for c in (0, 1, 2, 3, 4, 6)}
    per_polygon = Counter()
    for key, donor in donors.items():
        a = index.by_polygon[key]
        if donor is None:
            require(a["class_id"] == 1, "The missing Phase 1 donor is no longer the known Crack")
            continue
        n = index.by_polygon[donor]
        require(a["split"] == n["split"] == "train" and a["class_id"] == n["class_id"]
                and a["group_id"] != n["group_id"] and a["n_sha256"] != n["n_sha256"],
                "The archived Phase 1 donor violates the original class/group/byte intent")
    for epoch in range(200):
        for step in _replay_reference(REPLAY, REFERENCE, epoch):
            selected = step["matching"]["selected_candidates"]
            counts["steps"] += 1
            if not selected:
                continue
            counts["active_steps"] += 1
            candidate_ids = {row["polygon_id"] for row in selected}
            available_n = {row["n_sha256"] for row in step["N_replay"]}
            planned_n = set()
            planned_donors = set()
            no_donor = 0
            for a in selected:
                key = a["polygon_id"]
                per_polygon[key] += 1
                donor = donors[key]
                local = by_class[str(a["class_id"])]
                local["exposures"] += 1
                counts["exposures"] += 1
                if donor is None:
                    local["missing_donor_exposures"] += 1
                    counts["missing_donor_exposures"] += 1
                    no_donor += 1
                    continue
                n = index.by_polygon[donor]
                planned_donors.add(donor)
                planned_n.add(n["n_sha256"])
                local["donor_roi_in_current_c2_population"] += int(donor in candidate_ids)
                local["donor_n_image_in_current_c2_batch"] += int(n["n_sha256"] in available_n)
                local["repair_family_matches"] += int(a["repair_version"] == n["repair_version"])
            counts["active_steps_same_n_image_set"] += int(not no_donor and planned_n == available_n)
            counts["active_steps_same_n_image_count"] += int(not no_donor and len(planned_n) == len(available_n))
            counts["active_steps_with_closed_donor_roi_permutation"] += int(not no_donor and planned_donors == candidate_ids)
    require(len(per_polygon) == len(donors) == 497 and counts["exposures"] == 22437 and counts["steps"] == 4200,
            "Historical Phase 1 feasibility audit left the C2 scope")
    return {"status": "NO_COMPLETE_EXACT_C2_DONOR_PERMUTATION", "phase1_mapping_sha256": sha256(mapping_path),
            "phase1_spatial_receipt_sha256": sha256(phase1_receipt_path),
            "missing_unique_phase1_donors": 1, "counts": dict(counts), "by_class": {c: dict(d) for c, d in by_class.items()},
            "test_reads": 0, "val_reads": 0, "model_forwards": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result = check_archived_donors()
    write_json_exclusive(parser.parse_args().output, result)
    print(json.dumps(result), flush=True)
