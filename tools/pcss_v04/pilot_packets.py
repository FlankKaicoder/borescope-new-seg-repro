"""Materialize the first 50 sealed EXP18 TRAIN epochs for the PCSS pilot."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.formal_v2_cache import check_normal_tensors, packet_fingerprint, replay_fingerprint
from tools.exp18.native_adapter import PACKET_SCHEMA, _replay_reference
from tools.exp18.protocol import make_protocol
from tools.exp18.storage_assets import EpochPacketCache
from tools.exp18.storage_v2 import relative_receipt, verify_receipt


FROZEN_ROOT = Path("/root/autodl-tmp/exp18_gpu_engineering_v2/formal_inputs_h200_seed42")
FROZEN_SUMMARY_SHA256 = "205249b6f54fa34b8c20c1f6eac70faf30c01772d71c2edb639977c8fd9f266b"
PILOT_EPOCHS = 50
HISTORICAL_HORIZON = 200
SOURCE_ARM = "a1_true"
BATCHES = 21
MAX_EPOCH_BYTES = 2 * (1 << 30)
MIN_FREE_BYTES = 6 * (1 << 30)


def _reference(epoch):
    require(type(epoch) is int and 0 <= epoch < PILOT_EPOCHS, "Pilot TRAIN epoch outside E1–E50")
    paths = {"replay_summary": FROZEN_ROOT / "summary.json", "replay_summary_sha256": FROZEN_SUMMARY_SHA256,
             "replay_epochs_root": FROZEN_ROOT / "epochs"}
    return _replay_reference(paths, make_protocol(HISTORICAL_HORIZON), epoch)


def _restore_matching(frozen, candidates, config, *, epoch, batch_index):
    """Restore the accepted assignment; the historical solver is never called."""
    from tools.exp18.pairing import MatchingPlan

    require((epoch, batch_index) == (frozen["epoch"], frozen["batch_index"]), "Sealed matching position differs")
    original = tuple(candidates)
    require([row.to_dict() for row in original] == frozen["candidates"], "Replayed candidate identities differ")
    rows = {row.a_row: row for row in original}
    selected = tuple(rows[index] for index in frozen["a_rows"])
    config = replace(config, expected_scipy_version=frozen["config"]["expected_scipy_version"])
    plan = MatchingPlan(original, selected, tuple(frozen["permutation"]), tuple(frozen["weights"]),
                        tuple(frozen["weight_denominators"]), tuple(frozen["n_rows"]), tuple(frozen["exclusions"]),
                        config, epoch, batch_index, frozen["solver"])
    require(plan.to_dict() == frozen, "Restored frozen matching, weights, or sparse N row map differs")
    return plan


def _prepare_worker(spec_path):
    """Write one exclusive, CPU-only cache generation using historical native transformations."""
    from tools.exp18.guards import TrainOnlyGuard, configure_cpu_environment

    spec_path = Path(spec_path).absolute()
    folder = spec_path.parent
    require(spec_path.name == "spec.json" and spec_path.resolve(strict=True) == spec_path
            and folder.parent.name == "epoch_cache" and not folder.is_relative_to(FROZEN_ROOT.parent)
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "Expected a fresh PCSS-owned CPU packet worker")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    epoch = spec["epoch"]
    frozen_epoch = _reference(epoch)
    require(spec["reference_sha256"] == digest(frozen_epoch), "CPU work spec references another TRAIN epoch")
    ipc = folder.parent.parent / f"ipc_{folder.name[-12:]}"
    configure_cpu_environment(folder, ipc=ipc)
    import torch
    from tools.exp18 import data, pairing
    from tools.exp18.checkpoint import _BoundedWriter
    from tools.exp18.replay import DecodedAssets, prepare_exposure

    protocol = make_protocol(HISTORICAL_HORIZON)
    guard = TrainOnlyGuard((folder, ipc), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    entries = []
    identity = []
    used = 0
    with guard:
        config = data.load_runtime_config()
        context = data.build_dataset(config, folder / "dataset", horizon=HISTORICAL_HORIZON)
        references, r5_references = data.load_references(config)
        assets = DecodedAssets(max_bytes=32 * 1024**2)
        write_json_exclusive(folder / "fork_memory.json", data.prepare_fork_memory())
        loader = data.new_epoch_loader(context.dataset, epoch, seed=protocol["seed"], horizon=HISTORICAL_HORIZON)
        for batch_index, transported in enumerate(loader):
            require(batch_index < BATCHES, "Native Pilot epoch delivered excess batches")
            frozen = frozen_epoch[batch_index]
            batch = data.restore_native_batch(transported)
            native = data.native_evidence(context, batch, epoch=epoch, batch_index=batch_index)
            require(native == frozen["native"] and native["images"] == (28 if batch_index == 20 else 32)
                    and data.compare_historical(native, batch["j2_replay"], references, r5_references),
                    "Pilot batch differs from frozen EXP18/J1/R5 ordered TRAIN input")
            with patch.object(pairing, "build_matching", lambda *args, **kwargs: _restore_matching(
                    frozen["matching"], *args, **kwargs)):
                prepared = prepare_exposure(batch, context, protocol["matching"], epoch=epoch, batch_index=batch_index,
                                            decode_n=True, asset_cache=assets, materialize_n=True)
            require(data.native_batch_digest(batch) == native["augmented_tensors_sha256"],
                    "Auxiliary replay changed native TRAIN tensors")
            counts = Counter(row.class_id for row in prepared.plan.selected_candidates)
            exposure = {str(class_id): counts[class_id] for class_id in range(7)}
            packet = {"schema": PACKET_SCHEMA, "bindings": spec["bindings"], "epoch": epoch, "batch_index": batch_index,
                      "native": native, "prepared": prepared, "matching_sha256": prepared.plan.sha256,
                      "frozen_exposure_by_class": exposure}
            fingerprint = packet_fingerprint(packet)
            require(fingerprint == replay_fingerprint(frozen, SOURCE_ARM),
                    "Original matching, A traces, or replayed N differs from the sealed epoch")
            check_normal_tensors(prepared)
            path = folder / f"batch_{batch_index:03d}.packet"
            with path.open("xb") as stream:
                torch.save(packet, _BoundedWriter(stream, MAX_EPOCH_BYTES - used))
                stream.flush()
                os.fsync(stream.fileno())
            receipt = relative_receipt(folder, path)
            used += receipt["bytes"]
            entries.append({**receipt, "content_sha256": fingerprint})
            identity.append({"native": native, "content_sha256": fingerprint, "matching_sha256": prepared.plan.sha256,
                             "trace_sha256": digest(frozen["traces"]), "normal_replay_sha256": digest(frozen["N_replay"]),
                             "frozen_exposure_by_class": exposure, "normal_images": len(prepared.replay_records)})
            packet = prepared = batch = transported = None
            data.release_cpu_memory()
        require(len(entries) == BATCHES, "Native Pilot epoch delivered incomplete batches")
        context.postcheck()
        assets.postcheck()
        write_json_exclusive(folder / "train_identity.json", {
            "schema": "PCSS_V04_PILOT_TRAIN_IDENTITY_V1", "epoch": epoch + 1, "reference_sha256": spec["reference_sha256"],
            "reference_summary_sha256": FROZEN_SUMMARY_SHA256, "batch_count": BATCHES, "packet_bytes": used,
            "batches": identity, "matching_solver_calls": 0, "guard": guard.events,
        })
        write_json_exclusive(folder / "prepared_index.json", entries)


class PilotCursor:
    """Read individual sealed packets from a bounded epoch generation."""

    def __init__(self, directory, manifest, bindings, expected):
        self.directory, self.manifest, self.bindings = directory, manifest, bindings
        self.manifest_sha256 = sha256(directory / "manifest.json")
        self.expected = expected
        self.next_index = 0

    def next_batch(self):
        import torch

        index = self.next_index
        require(index < BATCHES and sha256(self.directory / "manifest.json") == self.manifest_sha256,
                "Pilot cursor is exhausted or its sealed manifest changed")
        receipt = self.manifest["packets"][index]
        path = verify_receipt(self.directory, receipt)
        packet = torch.load(path, map_location="cpu", weights_only=False)
        prepared = packet["prepared"]
        require(packet["schema"] == PACKET_SCHEMA and packet["bindings"] == self.bindings
                and packet["epoch"] == self.manifest["epoch"] and packet["batch_index"] == index
                and packet["matching_sha256"] == prepared.plan.sha256
                and packet_fingerprint(packet) == self.expected[index] == receipt["content_sha256"],
                "Sealed PCSS packet differs from the frozen TRAIN reference")
        self.next_index += 1
        return packet


class PilotPackets:
    """Shared frozen TRAIN source for both Pilot arms, retaining two payload generations."""

    def __init__(self, root, *, bindings):
        self.root = Path(root).absolute()
        require(self.root.resolve(strict=True) == self.root and self.root.is_dir()
                and not self.root.is_relative_to(FROZEN_ROOT.parent), "Pilot cache must use a new run workspace")
        self.bindings = {"pilot": bindings, "arm_id": SOURCE_ARM, "frozen_summary_sha256": FROZEN_SUMMARY_SHA256}
        cache = self.root / "epoch_cache"
        cache.mkdir(exist_ok=True)
        self.cache = EpochPacketCache(cache, self.bindings, maximum_epoch_bytes=MAX_EPOCH_BYTES)

    def open_epoch(self, epoch):
        frozen = _reference(epoch)
        expected = [replay_fingerprint(row, SOURCE_ARM) for row in frozen]

        def stage(folder):
            require(shutil.disk_usage(self.root).free >= MAX_EPOCH_BYTES + MIN_FREE_BYTES,
                    "Pilot workspace free space is below the next bounded generation and reserve")
            spec = folder / "spec.json"
            write_json_exclusive(spec, {"epoch": epoch, "bindings": self.bindings, "reference_sha256": digest(frozen)})
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "42", "PYTHONDONTWRITEBYTECODE": "1"}
            argv = [sys.executable, "-B", "-u", "-m", "tools.pcss_v04.pilot_packets", "--worker", str(spec)]
            with (folder / "worker.log").open("xb") as log:
                result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
                log.flush()
                os.fsync(log.fileno())
            require(result.returncode == 0, f"Pilot CPU packet worker failed. See {folder / 'worker.log'}")
            return json.loads((folder / "prepared_index.json").read_text(encoding="utf-8"))

        directory, manifest = self.cache.open_or_build(epoch, expected, stage=stage)
        return PilotCursor(directory, manifest, self.bindings, expected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", required=True, type=Path)
    _prepare_worker(cli.parse_args().worker)
