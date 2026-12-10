"""Bounded Seed42 TRAIN packets, reusing the accepted real H200 sources."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from unittest.mock import patch

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.formal_v2_cache import replay_fingerprint
from tools.exp18.storage_assets import EpochPacketCache
from tools.exp18.storage_journal import fsync_directory
from tools.exp18.storage_v2 import verify_receipt
from tools.pcss_phase2.packets import reference
from tools.pcss_phase3 import packets as early
from tools.pcss_v04 import continuation_packets as continuation, pilot_packets, pilot_run

ARMS = ("j0", "j1", "pcss")
CLASSES = (0, 1, 2, 3, 4, 6)
FIXTURE_STEPS = (13, 21, 355, 2060)
STORED_STEPS = (*FIXTURE_STEPS, 106)


def owned_arm(path, bindings):
    path = Path(path).absolute()
    base = path.parent.parent
    require(base.parent == Path("/root") and re.fullmatch(r"p5h200_[a-z0-9_]+", base.name)
            and path.parent.name in ("smoke", "formal", "fixtures")
            and path.name == bindings["arm_id"] and path.name in ARMS
            and path.resolve(strict=True) == path and path.is_dir(), "Expected an isolated Phase 5 packet cache")
    return path


def packet_bindings(bindings):
    return {"scope": "PCSS_PHASE5_SEED42_REPLAY_V1", "pilot": bindings,
            "arm_id": pilot_packets.SOURCE_ARM, "frozen_summary_sha256": pilot_packets.FROZEN_SUMMARY_SHA256}


def worker(spec):
    spec = spec.absolute()
    folder = spec.parent
    require(spec.name == "spec.json" and spec.resolve(strict=True) == spec and folder.parent.name == "epoch_cache"
            and re.fullmatch(r"[0-9]{6}_[0-9a-f]{32}", folder.name) and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "Expected bounded CPU-only Seed42 replay")
    values = json.loads(spec.read_bytes())
    bindings = values["bindings"]
    owner = owned_arm(folder.parent.parent, bindings["pilot"])
    require(bindings == packet_bindings(bindings["pilot"]), "Package scope changed")
    if owner.name != "pcss":
        frozen = reference(values["epoch"])
        require(digest(frozen) == values["reference_sha256"], "Historical native reference changed")
        early.native_worker(spec, values, frozen)
        return
    with patch.multiple(continuation, START_EPOCH=0, _owned_arm=owned_arm, _packet_bindings=packet_bindings):
        continuation._worker(spec)


class Packets(continuation.ContinuedPackets):
    def __init__(self, path, *, bindings):
        self.root = owned_arm(path, bindings)
        self.bindings = packet_bindings(bindings)
        cache = self.root / "epoch_cache"
        cache.mkdir(exist_ok=True)
        self.cache = EpochPacketCache(cache, self.bindings, maximum_epoch_bytes=pilot_packets.MAX_EPOCH_BYTES)
        self._issued = None

    def open_epoch(self, epoch):
        require(self._issued is None, "Previous Phase 5 packet lease is still active")
        rows = reference(epoch)
        is_native = self.root.name != "pcss"
        expected = ([early.native_fingerprint(row["native"], row["traces"]) for row in rows] if is_native else
                    [replay_fingerprint(row, pilot_packets.SOURCE_ARM) for row in rows])

        def stage(folder):
            reserve = self.bindings["pilot"].get("packet_free_reserve_bytes", pilot_packets.MIN_FREE_BYTES)
            if reserve != pilot_packets.MIN_FREE_BYTES:
                base = self.root.parent.parent
                cfg = pilot_run.json_read(base / "CONFIG.json")
                require(base == Path("/root/p5h200_y26_seed42_20261210_lambda12") and self.root.name == "pcss"
                        and cfg["optional"]["to_weight"] == 12 and reserve == 3 * 2**30,
                        "Reduced packet reserve belongs to the single optional PCSS run only")
            require(shutil.disk_usage(self.root).free >= pilot_packets.MAX_EPOCH_BYTES + reserve,
                    "Insufficient space for bounded Phase 5 replay")
            spec = folder / "spec.json"
            write_json_exclusive(spec, {"epoch": epoch, "bindings": self.bindings, "reference_sha256": digest(rows)})
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "42", "PYTHONDONTWRITEBYTECODE": "1"}
            with (folder / "worker.log").open("xb") as log:
                result = subprocess.run([sys.executable, "-B", "-u", "-m", "tools.pcss_phase5.packets",
                                         "--worker", str(spec)], env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
                log.flush()
                os.fsync(log.fileno())
            require(result.returncode == 0, f"Seed42 TRAIN packet materialization failed: {folder / 'worker.log'}")
            return pilot_run.json_read(folder / "prepared_index.json")

        folder, manifest = self.cache.open_or_build(epoch, expected, stage=stage)
        cursor_type = early.NativeCursor if is_native else pilot_packets.PilotCursor
        self._issued = cursor_type(folder, manifest, self.bindings, expected)
        return self._issued

    def release_fixture(self, cursor, receipt_path):
        require(self.root.parent.name == "fixtures" and cursor is self._issued
                and cursor.next_index == pilot_packets.BATCHES, "Fixture lease is not consumed")
        receipt = pilot_run.json_read(receipt_path)
        generations, live = self.cache._live_catalog
        item = (cursor.directory, cursor.manifest, False)
        require(live == [item] and receipt["epoch"] == cursor.manifest["epoch"]
                and receipt["kind"] == "TRAIN_ONLY_STATIC_DIAGNOSTICS" and receipt["updates"] == 0,
                "Fixture retirement lacks a matching diagnostic receipt")
        key = {"manifest_sha256": digest(cursor.manifest)}
        directory = cursor.directory
        for entry in cursor.manifest["packets"]:
            verify_receipt(directory, entry)
        write_json_exclusive(directory / "retire_begin.json", key)
        fsync_directory(directory)
        for entry in cursor.manifest["packets"]:
            self.cache.retirement(directory, entry)
        write_json_exclusive(directory / "retire_commit.json", key)
        fsync_directory(directory)
        generations[generations.index(item)] = (directory, cursor.manifest, True)
        live.clear()
        self._issued = None


def prepared_packet(raw, arm, index=None):
    from tools.exp18.data import native_batch_digest
    from tools.exp15.regions import inspect_regions
    from tools.pcss_v04.train_packets import adapt_prepared

    selected = [0] * len(CLASSES)
    if arm == "pcss":
        packet = adapt_prepared(raw["prepared"], index=index)
        exposure = raw["frozen_exposure_by_class"]
        require(exposure["5"] == 0, "Tip curl acquired PCSS supervision")
        selected = [exposure[str(cls)] for cls in CLASSES]
    else:
        batch = raw.get("batch") if "batch" in raw else raw["prepared"].batch
        groups = ({str(Path(name).resolve(strict=True)): index.train[index.source_for_image(name)]["group_id"]
                   for name in batch["im_file"]} if arm == "j1" else {})
        packet = {"native_batch": batch, "groups": groups, "regions": inspect_regions(batch, groups) if groups else None,
                  "auxiliary": None, "evidence": {
                      "native_batch_sha256": native_batch_digest(batch), "matching_sha256": None,
                      "target_bytes_sha256": None, "normal_replay_sha256": None,
                      "replay_trace_sha256": digest([tr.sha256 for tr in batch["j2_replay"]]),
                  }}
    require(packet["evidence"]["native_batch_sha256"] == raw["native"]["augmented_tensors_sha256"],
            "Six-tensor TRAIN input changed")
    packet["source_step"] = raw["native"]["step"]
    packet["selected_class_exposures"] = selected
    packet["replay_evidence"] = {"native": raw["native"]}
    return packet, selected


def build_fixtures(base, marker):
    """Store four exact CPU packets for diagnostics; commit and retire their transient epoch copies."""
    import torch

    owned = base / "fixtures" / "pcss"
    owned.mkdir(parents=True, exist_ok=False)
    bindings = {"arm_id": "pcss", "scope": "TRAIN_ONLY_STATIC_DIAGNOSTICS", "source_sha256": marker["source_sha256"]}
    if marker["optional"]:
        bindings["packet_free_reserve_bytes"] = 3 * 2**30
    packets = Packets(owned, bindings=bindings)
    table = {}
    for epoch in sorted({(step - 1) // 21 for step in STORED_STEPS}):
        cursor = packets.open_epoch(epoch)
        staged = []
        for i in range(21):
            step = epoch * 21 + i + 1
            payload = cursor.next_batch()
            if step in STORED_STEPS:
                require(payload["native"]["step"] == step, "Diagnostic batch has the wrong training identity")
                source_record = cursor.manifest["packets"][i]
                source = verify_receipt(cursor.directory, source_record)
                destination = owned / f"U{step:04d}.packet"
                with source.open("rb") as inp, destination.open("xb") as stream:
                    shutil.copyfileobj(inp, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                require(sha256(destination) == source_record["sha256"], "Fixture transfer SHA changed")
                table[str(step)] = {"file": destination.name, "bytes": destination.stat().st_size,
                                    "sha256": sha256(destination),
                                    "native_batch_sha256": payload["native"]["augmented_tensors_sha256"]}
                staged.append(step)
            del payload
        receipt = owned / f"epoch_{epoch:03d}_fixture.json"
        write_json_exclusive(receipt, {"kind": "TRAIN_ONLY_STATIC_DIAGNOSTICS", "epoch": epoch,
                                      "steps": staged, "updates": 0})
        packets.release_fixture(cursor, receipt)
    require(set(map(int, table)) == set(STORED_STEPS) and not torch.cuda.is_initialized(),
            "CPU fixture construction did not remain isolated")
    write_json_exclusive(base / "FIXTURES.json", {"status": "PASS", "steps": table, "TEST": 0, "updates": 0})


def load_fixture(base, step):
    import torch

    document = pilot_run.json_read(base / "FIXTURES.json")
    row = document["steps"][str(step)]
    path = base / "fixtures" / "pcss" / f"U{step:04d}.packet"
    require(path.name == row["file"] and path.resolve(strict=True) == path and path.stat().st_size == row["bytes"]
            and sha256(path) == row["sha256"], "Frozen diagnostic input was replaced")
    return torch.load(path, map_location="cpu", weights_only=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    worker(parser.parse_args().worker)
