"""Select and load a frozen real Batch32 with Burn supervision for the lambda audit."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tools.exp18.amp_gate import ACTIVITY, ACTIVITY_SHA, STEP_INDEX, STEP_SHA, read_bound_json
from tools.exp18.amp_packets import SealedPackets
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.lambda_profile import recovery_packet_profile
from tools.pcss_v04.train_packets import DECODER_CLASS, SEALED_TRAIN, TRAIN_MANIFEST_SHA256, adapt_prepared


HISTORICAL = Path("/root/autodl-tmp/borescope-exp18-formal-41e09fe")
RECOVERED = SEALED_TRAIN.parent / "lambda_prep01"
LAMBDA_MANIFEST_SHA256 = "1669bb403251e6c9c9b0aae6f37d3a7d5e99a1fb5c75d1d4a0ff91154eb729e4"
RECOVERED_MANIFEST_SHA256 = "0cf7e33942f32f7ed91af39151f9f3b0458bd1fdbb75e38efec579be9da0ea13"
LAMBDA_PROFILE_PATH = "results/exp18_cpu/amp_lambda_20261128/PROFILE.json"
LAMBDA_PROFILE_SHA256 = "44e452a4564d79460e961c3a6325eeaf9895b676d668ba1f9b7ca419fd0dea84"


def _frozen_ledger(relative, expected):
    path = HISTORICAL / relative
    require(sha256(path) == expected, "Frozen TRAIN selection ledger changed")
    with path.open(encoding="utf-8", newline="") as stream:
        return {int(row["step"]): row for row in csv.DictReader(stream)}


def _select_burn(smoke_archive, lambda_archive):
    native = _frozen_ledger(STEP_INDEX, STEP_SHA)
    activity = _frozen_ledger(ACTIVITY, ACTIVITY_SHA)
    archived = {row["step"] for manifest in (smoke_archive, lambda_archive) for row in manifest["packets"]}
    rows = []
    for step in sorted(archived):
        batch, pairing = native[step], activity[step]
        require(batch["matching_sha256"] == pairing["matching_sha256"]
                and batch["record_sha256"] == pairing["record_sha256"], "Frozen TRAIN ledgers disagree")
        rows.append({"step": step, "batch_size": int(batch["images"]), "selected_Burn": int(pairing["S_class_0"]),
                     "selected_pairs": int(pairing["S"]), "normal_images": int(pairing["N_replays"]),
                     "exact_archived_J1_R5": batch["historical_status"] == "EXACT_J1_R5_PASS"})
    chosen = next((row for row in rows if row["batch_size"] == 32 and row["exact_archived_J1_R5"]
                   and row["selected_Burn"] > 0), None)
    require(chosen is not None, "No eligible sealed native Batch32 with Burn in the frozen selection")
    step = chosen["step"]
    return chosen, native[step], rows


def load_burn_packet():
    """Reuse the native packet/selection and PCSS target adapter from the frozen inputs."""
    smoke_manifest = SEALED_TRAIN / "train_packets.json"
    recovered_manifest = RECOVERED / "train_packets.json"
    smoke_archive = read_bound_json(smoke_manifest, TRAIN_MANIFEST_SHA256)
    lambda_archive = read_bound_json(RECOVERED / "lambda_packets.json", LAMBDA_MANIFEST_SHA256)
    profile = read_bound_json(HISTORICAL / LAMBDA_PROFILE_PATH, LAMBDA_PROFILE_SHA256)
    profile_id = profile.pop("profile_sha256")
    require(profile_id == digest(profile) == lambda_archive["profile_sha256"]
            and lambda_archive["smoke_train"] == {"path": str(smoke_manifest), "sha256": TRAIN_MANIFEST_SHA256}
            and lambda_archive["recovered_train"]["file"] == recovered_manifest.name
            and lambda_archive["recovered_train"]["sha256"] == RECOVERED_MANIFEST_SHA256,
            "Sealed historical TRAIN sources do not match the lambda-prep envelope")
    selected, native, candidates = _select_burn(smoke_archive, lambda_archive)
    step = selected["step"]
    recovered = next((row for row in lambda_archive["packets"] if row["step"] == step), None)
    require(recovered is not None and recovered["origin"] == "r5_A_recovered_N_prepared",
            "Burn candidate must use the original R5 A / frozen N lambda-prep packet")
    reader = SealedPackets(recovered_manifest, RECOVERED_MANIFEST_SHA256, recovery_packet_profile(profile), steps=[step])
    receipt = reader.receipts[step]
    require({key: value for key, value in recovered.items() if key != "origin"} == receipt
            and receipt["source_record_sha256"] == native["record_sha256"], "Sealed native packet receipt changed")
    frozen = reader.load(step)
    output = adapt_prepared(frozen["prepared"])
    evidence = output["evidence"]
    burn_class = DECODER_CLASS[0]
    burn = [row["foreground_centers"] for row in evidence["geometry"] if row["decoder_class"] == burn_class]
    require(evidence["batch_size"] == selected["batch_size"]
            and evidence["selected_pair_count"] == selected["selected_pairs"]
            and len(burn) == selected["selected_Burn"] and any(burn)
            and evidence["normal_image_count"] == selected["normal_images"]
            and evidence["native_batch_sha256"] == native["augmented_tensors_sha256"]
            and evidence["matching_sha256"] == native["matching_sha256"]
            and evidence["replay_trace_sha256"] == native["traces_sha256"]
            and evidence["normal_replay_sha256"] == native["N_replay_sha256"],
            "Burn foreground missing or original batch/matching/replay changed")
    evidence.update({
        "step": step, "sealed_packet_sha256": receipt["sha256"],
        "sealed_source_record_sha256": receipt["source_record_sha256"],
        "train_packet_manifest_sha256": RECOVERED_MANIFEST_SHA256, "train_profile_sha256": reader.profile_sha256,
        "selection": {"rule": "lowest step among existing sealed TRAIN packets, exact J1/R5, B32, S_class_0 > 0",
                      "candidates": candidates, "burn_foreground_centers": burn, "burn_usable_rois": sum(n > 0 for n in burn),
                      "native_ledger_sha256": STEP_SHA, "activity_ledger_sha256": ACTIVITY_SHA,
                      "combined_archive_manifest_sha256": LAMBDA_MANIFEST_SHA256},
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import torch

    require(not torch.cuda.is_initialized(), "Burn selection must run on CPU")
    evidence = load_burn_packet()["evidence"]
    require(not torch.cuda.is_initialized(), "Burn selection unexpectedly initialized CUDA")
    write_json_exclusive(args.output, {"schema": "PCSS_V04_LAMBDA_BURN_PACKET_V1", "status": "PASS",
                                       "packet": evidence, "guards": {"cuda": 0, "model": 0, "optimizer_updates": 0,
                                                                     "training": 0, "VAL": 0, "TEST": 0}})


if __name__ == "__main__":
    main()
