"""Native TRAIN packet publication and the V2 bounded cursor."""

import json
import os
import subprocess

from .common import digest, require, sha256, write_json_exclusive
from .protocol import require_operation
from .storage_assets import EpochPacketCache
from .storage_policy import BATCHES
from .storage_v2 import verify_receipt


def replay_fingerprint(row, arm):
    return digest({"native": row["native"], "matching": row["matching"], "traces": row["traces"],
                   "N_replay": [] if arm == "j1" else row["N_replay"]})


def packet_fingerprint(packet):
    prepared = packet["prepared"]
    return replay_fingerprint({"native": packet["native"], "matching": prepared.plan.to_dict(),
                               "traces": [trace.compact_record() for trace in prepared.batch["j2_replay"]],
                               "N_replay": list(prepared.replay_records)}, packet["bindings"]["arm_id"])


def check_normal_tensors(prepared):
    from tools.exp17.engineering.augmentation import array_sha
    from .data import tensor_summary
    records = prepared.replay_records
    if not records:
        require(prepared.normal_images is None and prepared.normal_masks is None, "Inactive N has materialized tensors")
        return
    require(prepared.normal_images is not None and prepared.normal_masks is not None
            and len(prepared.normal_images) == len(prepared.normal_masks) == len(records),
            "V2 N tensor count differs")
    for index, (record, image, mask) in enumerate(zip(records, prepared.normal_images, prepared.normal_masks, strict=True)):
        require(record["n_slot"] == index and tensor_summary(image) == record["N_float32_tensor"]
                and array_sha(mask.detach().cpu().numpy()) == record["mask_sha256"], "V2 N tensor bytes differ")


class V2PreparedCursor:
    def __init__(self, directory, manifest, bindings, *, protocol):
        require_operation("train", protocol)
        self.directory, self.manifest, self.bindings = directory, manifest, bindings
        self.manifest_sha256 = sha256(directory / "manifest.json")
        require(manifest["bindings"] == digest(bindings) and len(manifest["packets"]) == BATCHES,
                "V2 packet manifest identity differs")
        self.next_index = 0

    def next_batch(self):
        from .native_adapter import PACKET_SCHEMA
        require(0 <= self.next_index < BATCHES
                and sha256(self.directory / "manifest.json") == self.manifest_sha256, "V2 packet cursor or manifest differs")
        row = self.manifest["packets"][self.next_index]
        require(row["file"] == f"batch_{self.next_index:03d}.packet", "V2 packet index differs")
        path = verify_receipt(self.directory, row)
        import torch
        packet = torch.load(path, map_location="cpu", weights_only=False)
        require(packet["schema"] == PACKET_SCHEMA and packet["bindings"] == self.bindings
                and packet["epoch"] == self.manifest["epoch"] and packet["batch_index"] == self.next_index
                and packet["prepared"].plan.sha256 == packet["matching_sha256"]
                and packet_fingerprint(packet) == row["content_sha256"], "V2 prepared packet differs from frozen identity")
        check_normal_tensors(packet["prepared"])
        self.next_index += 1
        return packet


class NativePacketProvider:
    def __init__(self, adapter, authority, retirement):
        self.native, self.authority = adapter, authority
        self.root = adapter.output / "epoch_cache"
        self.cache = EpochPacketCache(self.root, adapter.bindings, maximum_epoch_bytes=authority.sizing["epoch_bytes"],
                                      retirement=retirement)

    def __call__(self, epoch):
        from .native_adapter import PACKET_SCHEMA, _replay_reference
        native = self.native
        require(epoch == native.current_epoch, "V2 cache requested outside active native epoch")
        reference = _replay_reference(native.config, native.protocol, epoch)
        expected = [replay_fingerprint(row, native.arm) for row in reference]

        def stage(folder):
            self.authority.check_workspace_headroom(self.authority.sizing["epoch_bytes"])
            payload = {"arm": native.arm, "epoch": epoch, "bindings": native.bindings}
            spec = folder / "spec.json"
            write_json_exclusive(spec, payload)
            command = self.authority.worker_argv(spec)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
            with (folder / "worker.log").open("xb") as log:
                child = subprocess.run(command, cwd=self.authority.repo, env=env, stdout=log, stderr=subprocess.STDOUT)
                log.flush()
                os.fsync(log.fileno())
            require(child.returncode == 0, "Native CPU cache builder failed; preserve its exact generation")
            index = json.loads((folder / "prepared_index.json").read_bytes())
            require(index["schema"] == PACKET_SCHEMA and index["epoch"] == epoch
                    and index["bindings"] == native.bindings and index["cpu_only"] is True,
                    "Native staged packet index differs")
            return index["batches"]

        directory, manifest = self.cache.open_or_build(epoch, expected, stage=stage)
        return V2PreparedCursor(directory, manifest, native.bindings, protocol=native.protocol)
