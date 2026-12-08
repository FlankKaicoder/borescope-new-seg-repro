"""Native TRAIN identity and true-PCSS replay primitives for Phase 4 Seed142."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import random
import sys
from unittest.mock import patch

from tools.exp18 import data
from tools.exp18.common import digest, require
from tools.exp18.protocol import make_protocol


SEED = 142
HORIZON = 200
BATCHES = 21
CLASSES = (0, 1, 2, 3, 4, 6)
NATIVE_ARMS = ("j0", "c0")
AUX_ARMS = ("c1", "c2")
ARMS = NATIVE_ARMS + AUX_ARMS
SCIPY_VERSION = "1.18.0"
MATCHING = {**make_protocol(HORIZON)["matching"], "seed": SEED, "expected_scipy_version": SCIPY_VERSION}
ROW_SCHEMA = "PCSS_PHASE4_SEED142_TRAIN_ROW_V1"
PASS_SCHEMA = "PCSS_PHASE4_SEED142_REPLAY_PASS_V1"
NATIVE_PACKET_SCHEMA = "PCSS_PHASE4_SEED142_TRAIN_PACKET_V1"


def initialize_data(output, *, auxiliary):
    """Use the historic dataset constructor with a locally substituted seed."""
    import cv2
    import numpy as np
    import scipy
    import torch
    import ultralytics.cfg

    require(not torch.cuda.is_initialized() and scipy.__version__ == SCIPY_VERSION,
            "Expected Phase 4 CPU replay and the frozen matching solver")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.random.default_generator.manual_seed(SEED)
    actual_get_cfg = ultralytics.cfg.get_cfg
    seen = []

    def seed_config(*args, **kwargs):
        overrides = kwargs.get("overrides", {})
        if overrides.get("task") == "segment" and overrides.get("workers") == 2 and overrides.get("epochs") == HORIZON:
            require(overrides.get("seed") == 42 and not seen, "Original native dataset seed binding differs")
            seen.append(True)
            kwargs["overrides"] = {**overrides, "seed": SEED}
        return actual_get_cfg(*args, **kwargs)

    config = data.load_runtime_config()
    with patch.object(ultralytics.cfg, "get_cfg", seed_config):
        context = data.build_dataset(config, output, horizon=HORIZON)
    require(seen == [True], "Seed142 native dataset configuration was not applied")
    catalogue = Counter(record["class_id"] for record in context.index.records)
    require(sum(catalogue.values()) == 521 and len(context.index.train) == 668,
            "Frozen expanded native / trusted Phase 4 roster differs")
    if auxiliary:
        # PCSS's fixed six-class decoder omits Tip curl. Removing these only
        # from an in-memory candidate index preserves all native labels.
        context.index.by_polygon = {key: row for key, row in context.index.by_polygon.items()
                                    if row["class_id"] in CLASSES}
    return context, {"frozen_trusted_class_counts": dict(sorted(catalogue.items())),
                     "tip_curl_candidates_excluded_from_pcss": catalogue[5],
                     "pcss_candidate_class_ids": list(CLASSES)}


def forbid_n_image_reads(context):
    """Run inside a native-only packet process before any batch loading."""
    import os

    blocked = {context.index.asset_path(record, "n").resolve() for record in context.index.records}

    def reject(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            require(path not in blocked, "J0/C0 attempted to open a frozen N image")

    sys.addaudithook(reject)


def trace_signatures(trace):
    """Separate geometric operations from effective color transforms."""
    geometry = []
    color = []
    for step in trace["steps"]:
        name = step["operation"]
        params = step["params"]
        if name in ("LetterBox", "RandomPerspective", "RandomFlip"):
            geometry.append((name, params, step["input_hw"], step["output_hw"]))
        elif name == "RandomHSV":
            color.append((name, params.get("applied", False), params.get("luts")))
        elif name == "Format":
            color.append((name, params["reverse_bgr_to_rgb"]))
    require(sum(item[0] == "RandomPerspective" for item in geometry) == 1
            and sum(item[0] == "RandomHSV" for item in color) == 1, "Frozen native augmentation sequence differs")
    return digest({"steps": geometry, "initial_resize": trace["initial_resize"]}), digest(color)


def native_part(context, batch, epoch, batch_index):
    traces = [trace.compact_record() for trace in batch["j2_replay"]]
    fingerprint = data.native_evidence(context, batch, epoch=epoch, batch_index=batch_index)
    require(fingerprint["images"] == (28 if batch_index == BATCHES - 1 else 32)
            and len(traces) == fingerprint["images"], "Seed142 TRAIN batch or tail cardinality differs")
    signatures = [trace_signatures(row) for row in traces]
    proof = {"native": fingerprint, "trace_sha256": digest([row["trace_sha256"] for row in traces]),
             "compact_traces_sha256": digest(traces), "geometry_sha256": digest([key[0] for key in signatures]),
             "hsv_sha256": digest([key[1] for key in signatures])}
    return proof, traces, signatures


def matching_geometry(context):
    from tools.exp18.geometry import native_polygon_area_fraction

    return {label["polygon_id"]: {"source_area_fraction": native_polygon_area_fraction(label["normalized_native_coordinates"])}
            for source in context.index.train.values() for label in source["native_labels"]}


def pair_native(context, batch, epoch, batch_index, assets, geometry):
    from tools.exp18.replay import prepare_exposure
    from tools.pcss_v04.train_packets import adapt_prepared

    frozen = prepare_exposure(batch, context, MATCHING, epoch=epoch, batch_index=batch_index,
                              decode_n=True, asset_cache=assets, native_geometry=geometry, materialize_n=True)
    packet = adapt_prepared(frozen, index=context.index)
    return frozen, packet, auxiliary_part(frozen, packet)


def auxiliary_part(prepared, packet):
    evidence = packet["evidence"]
    candidates = Counter(pair.class_id for pair in prepared.collection.candidates)
    exposures = Counter(pair.class_id for pair in prepared.plan.selected_candidates)
    kept = packet["auxiliary"]["target"].ne(-100).flatten(1).any(dim=1).tolist()
    active = Counter(entry.class_id for entry, valid in zip(prepared.plan.selected_candidates, kept, strict=True) if valid)
    rows = [dict(polygon_id=entry.polygon_id, class_id=entry.class_id, source_group_id=entry.group_id,
                 n_sha256=entry.n_sha256, a_slot=entry.a_slot, native_ordinal=entry.native_post_format_ordinal,
                 has_supervision=kept[i], donor_n_row=prepared.plan.n_rows[i])
            for i, entry in enumerate(prepared.plan.selected_candidates)]
    require(sum(exposures.values()) == len(rows) == evidence["selected_pair_count"]
            and sum(active.values()) == evidence["valid_pair_count"]
            and all(roi["class_id"] in CLASSES for roi in rows)
            and (not rows or (prepared.normal_images is not None and len(prepared.replay_records) > 0)),
            "Seed142 PCSS matching or true N population differs")
    return {"matching_sha256": evidence["matching_sha256"], "n_replay_sha256": evidence["normal_replay_sha256"],
            "roi_target_sha256": evidence["target_bytes_sha256"], "boxes_a_sha256": evidence["boxes_a_bytes_sha256"],
            "boxes_n_sha256": evidence["boxes_n_bytes_sha256"],
            "frozen_exposure_by_class": {str(cls): exposures[cls] for cls in range(7)},
            "active_exposure_by_class": {str(cls): active[cls] for cls in range(7)},
            "candidate_by_class": {str(cls): candidates[cls] for cls in range(7)},
            "matched_roi_count": len(rows), "valid_roi_count": evidence["valid_pair_count"],
            "foreground_roi_count": evidence["foreground_survival_count"], "normal_images": len(prepared.replay_records),
            "true_pairs": rows}


def reference_identity(arm, frozen):
    fields = {key: frozen[key] for key in ("native", "trace_sha256", "compact_traces_sha256", "geometry_sha256", "hsv_sha256")}
    if arm in AUX_ARMS:
        fields["auxiliary"] = deepcopy(frozen["auxiliary"])
    return fields
