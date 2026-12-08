"""PCSS C5 reassigns frozen replayed N ROI readouts at fixed exposure."""

from unittest.mock import patch

import torch

from tools.exp18.common import digest, require
from tools.exp18.data import tensor_summary
from tools.exp18.pairing import legal_pair
from tools.pcss_v04 import train_model


_CANONICAL_FORWARD = train_model.forward_train


def paired_candidates(candidates, permutation, config):
    """Bind a complete donor permutation without changing the N forward population."""
    require(len(permutation) == len(candidates) and set(permutation) == set(range(len(candidates))),
            "C5 must retain every matched ROI in a closed one-to-one permutation")
    pairs = tuple((recipient, candidates[donor]) for recipient, donor in zip(candidates, permutation, strict=True))
    require(all(legal_pair(a, n, config) and a.n_sha256 != n.n_sha256 and a.source_id != n.source_id
                for a, n in pairs), "C5 donor violates source, N bytes, class, repair or geometry identity")
    return pairs


def plan_bindings(evidence):
    return {"native_batch_sha256": evidence["native_batch_sha256"],
            "matching_sha256": evidence["matching_sha256"],
            "trace_sha256": evidence["replay_trace_sha256"],
            "normal_replay_sha256": evidence["normal_replay_sha256"],
            "target_bytes_sha256": evidence["target_bytes_sha256"],
            "boxes_a_bytes_sha256": evidence["boxes_a_bytes_sha256"],
            "true_boxes_n_bytes_sha256": evidence["boxes_n_bytes_sha256"]}


def adapt_shuffled(prepared, packet, *, frozen_step=None, index=None):
    """Keep exactly the already verified C2 N tensor and select donor ROI slots and boxes."""
    del index  # Frozen native and trusted source identities are bound by the original adapter.
    plan = prepared.plan
    permutation = tuple(plan.permutation if frozen_step is None else frozen_step["permutation"])
    pairs = paired_candidates(plan.selected_candidates, permutation, plan.config)
    original = packet["auxiliary"]
    evidence = packet["evidence"]
    bindings = plan_bindings(evidence)
    true_boxes = original["boxes_n"]
    require(packet["native_batch"] is prepared.batch and original["normal_images"] is prepared.normal_images
            and len(pairs) == evidence["selected_pair_count"] == len(true_boxes)
            and len(pairs) == len(original["target"]) == len(original["foreground_class"])
            and plan.sha256 == evidence["matching_sha256"]
            and original["boxes_a"].device.type == "cpu" and true_boxes.device.type == "cpu",
            "C5 can adapt only the original frozen CPU replay packet")
    n_slots = {slot: i for i, slot in enumerate(plan.selected_a_slots)}
    require(true_boxes[:, 0].tolist() == [float(n_slots[a.a_slot]) for a, _ in pairs]
            and (not pairs or len(original["normal_images"]) == len(n_slots)),
            "C5 source ROI order or N image count differs")
    donors = true_boxes[torch.tensor(permutation, dtype=torch.long)]
    require(donors[:, 0].tolist() == [float(n_slots[n.a_slot]) for _, n in pairs],
            "C5 donor ROI slot does not resolve to its sealed N image")
    evidence_hash = tensor_summary(donors)["bytes_sha256"]
    if frozen_step is not None:
        step = plan.epoch * 21 + plan.batch_index + 1
        require(step == frozen_step["step"] and all(frozen_step[key] == value for key, value in bindings.items())
                and frozen_step["shuffled_boxes_n_bytes_sha256"] == evidence_hash,
                "Actual C5 packet differs from the pre-GPU all-step audit")
    shuffled = {**bindings, "shuffled_boxes_n_bytes_sha256": evidence_hash,
                "n_images_identical_to_true": True, "normal_image_count": len(n_slots),
                "paired_regions": len(pairs), "permutation_sha256": digest(list(permutation)),
                "donor_plan_sha256": digest([(a.identity_sha256, n.identity_sha256) for a, n in pairs])}
    return {**packet, "auxiliary": {**original, "boxes_n": donors}, "shuffled": shuffled}


def _donor_roi_decoder(decoder, feature_a, boxes_a, output_size, *, feature_n=None, boxes_n=None):
    from torchvision.ops import roi_align

    require(feature_n is not None and boxes_n is not None and tuple(output_size) == (16, 16)
            and boxes_a.shape == boxes_n.shape and boxes_a.shape[1] == 5 and not feature_n.requires_grad,
            "C5 requires eligible paired ROI geometry, fixed ROIAlign and detached donor N")
    with torch.autocast(feature_a.device.type, enabled=False):
        pooled_a = roi_align(feature_a.float(), boxes_a, output_size, spatial_scale=.25, sampling_ratio=2, aligned=True)
        pooled_n = roi_align(feature_n.detach().float(), boxes_n, output_size, spatial_scale=.25, sampling_ratio=2, aligned=True)
    return decoder(pooled_a - pooled_n)


def forward_shuffled(model, batch, regions, *, auxiliary, class_weights, output_size, arm="pcss"):
    """Run the original single-scale AN training graph with pre-verified donor ROI boxes."""
    require(arm == "pcss", "C5 must use the original AN objective")
    with patch.object(train_model, "_apply_decoder", _donor_roi_decoder):
        return _CANONICAL_FORWARD(model, batch, regions, arm="pcss", auxiliary=auxiliary,
                                  class_weights=class_weights, output_size=output_size)
