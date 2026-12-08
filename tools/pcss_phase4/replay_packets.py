"""Materialize one bounded Seed142 TRAIN epoch and consume its sealed identity."""

import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.storage_assets import EpochPacketCache
from tools.exp18.storage_v2 import relative_receipt, verify_receipt
from tools.pcss_v04.continuation_packets import ContinuedPackets
from tools.pcss_v04.pilot_packets import MAX_EPOCH_BYTES, MIN_FREE_BYTES

from .replay_common import (ARMS, AUX_ARMS, BATCHES, HORIZON, NATIVE_PACKET_SCHEMA, PASS_SCHEMA, ROW_SCHEMA, SEED,
                            auxiliary_part, forbid_n_image_reads, initialize_data, matching_geometry, native_part,
                            pair_native, reference_identity)


def exact_file(path, expected_sha, expected_bytes=None):
    require(path.resolve(strict=True) == path and stat.S_ISREG(path.lstat().st_mode)
            and (expected_bytes is None or path.stat().st_size == expected_bytes) and sha256(path) == expected_sha,
            f"Sealed Phase 4 replay file identity differs: {path}")
    return path


def read_marker(replay_root, expected_sha256):
    root = Path(replay_root).resolve(strict=True)
    marker = exact_file(root / "REPLAY_PASS.json", expected_sha256)
    summary = json.loads(marker.read_bytes())
    comparison = summary["seed42_comparison"]
    require(summary["schema"] == PASS_SCHEMA and summary["status"] == "PASS" and summary["seed"] == SEED
            and summary["matching_seed"] == SEED and summary["epochs"] == HORIZON and summary["steps"] == HORIZON * BATCHES
            and len(summary["commits"]) == HORIZON and summary["test_reads"] == summary["val_reads"] == summary["updates"] == 0
            and summary["gpu_initializations"] == 0
            and all(comparison[key] == HORIZON * BATCHES for key in ("steps_compared", "positional_order_changed",
                   "positional_geometry_changed", "positional_hsv_changed", "positional_native_tensor_changed"))
            and comparison["same_epoch_source_comparisons"] == HORIZON * 668
            and min(comparison["source_matched_geometry_changed"], comparison["source_matched_hsv_changed"]) > 0
            and summary["class_exposures"]["5"] == 0, "Seed142 full replay evidence does not permit real Smoke")
    exact_file(root / "SOURCE_BINDINGS.json", summary["source_bindings_sha256"])
    return root, summary


def epoch_file(root, summary, epoch):
    require(type(epoch) is int and 0 <= epoch < HORIZON, "Phase 4 replay is bound to E1–E200")
    row = summary["commits"][epoch]
    name = f"epoch_{epoch:03d}.jsonl.gz"
    require(row["epoch"] == epoch and row["file"] == name, "Phase 4 sealed epoch member order differs")
    return exact_file(root / "epochs" / name, row["sha256"], row["bytes"]), row


def verify_replay(replay_root, expected_sha256):
    """Audit all frozen compressed epoch files before the real GPU Gate."""
    from collections import Counter
    from tools.exp18.replay import replay_source_manifest

    root, summary = read_marker(replay_root, expected_sha256)
    source = json.loads((root / "SOURCE_BINDINGS.json").read_bytes())
    own_files = Path(__file__).resolve().parent
    require(source["historical_dependency_hashes"] == replay_source_manifest()
            and all(sha256(own_files / name) == source["source_sha256"][name]
                    for name in ("replay_common.py", "replay_producer.py")),
            "Current native or replay construction source differs from the Seed142 seal")
    selected, active, polygons = Counter(), Counter(), set()
    steps, active_steps, empty_steps = 0, 0, 0
    for epoch in range(HORIZON):
        rows = load_epoch(root, summary, epoch)
        require([row["native"]["images"] for row in rows] == [32] * 20 + [28]
                and sum(row["native"]["raw_targets"] for row in rows) == 1266, "Seed142 TRAIN epoch coverage differs")
        for row in rows:
            auxiliary = row["auxiliary"]
            selected.update(auxiliary["frozen_exposure_by_class"])
            active.update(auxiliary["active_exposure_by_class"])
            polygons.update(item["polygon_id"] for item in auxiliary["true_pairs"])
            steps += 1
            active_steps += int(auxiliary["valid_roi_count"] > 0)
            empty_steps += int(auxiliary["valid_roi_count"] == 0)
    require(dict(selected) == summary["class_exposures"] and dict(active) == summary["active_class_exposures"]
            and len(polygons) == summary["matched_polygons"] and steps == summary["steps"]
            and active_steps == summary["active_steps"] and empty_steps == summary["empty_steps"],
            "Seed142 full replay coverage differs from its signed-off aggregate")
    return summary


def load_epoch(root, summary, epoch):
    path, commit = epoch_file(root, summary, epoch)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    require(len(rows) == BATCHES and all(row["schema"] == ROW_SCHEMA and row["native"]["step"] == epoch * BATCHES + i
                                          for i, row in enumerate(rows, 1)) and digest(rows) == commit["rows_sha256"],
            "Seed142 epoch JSONL does not match sealed rows")
    return rows


def own_arm(path, bindings):
    path = Path(path).absolute()
    base = path.parent.parent
    require(base.parent == Path("/root") and re.fullmatch(r"p4h200_[a-z0-9_]+", base.name)
            and path.parent.name in ("smoke", "formal") and path.name in ARMS and path.name == bindings["arm_id"]
            and path.resolve(strict=True) == path and path.is_dir(), "Expected isolated Seed142 Phase 4 arm directory")
    return path


def cached_bindings(bindings):
    return {"scope": "PCSS_PHASE4_SEED142_EPOCH_CACHE_V1", "pilot": bindings,
            "seed": SEED, "replay_summary_sha256": bindings["replay_summary_sha256"]}


def write_packet(torch, folder, number, packet, bytes_left):
    from tools.exp18.checkpoint import _BoundedWriter

    path = folder / f"batch_{number:03d}.packet"
    with path.open("xb") as stream:
        torch.save(packet, _BoundedWriter(stream, bytes_left))
        stream.flush()
        os.fsync(stream.fileno())
    receipt = relative_receipt(folder, path)
    return {**receipt, "content_sha256": digest(packet["evidence"])}


def worker(spec):
    from tools.exp18.guards import TrainOnlyGuard, configure_cpu_environment

    spec = Path(spec).absolute()
    folder = spec.parent
    require(spec.name == "spec.json" and spec.resolve(strict=True) == spec and folder.parent.name == "epoch_cache"
            and re.fullmatch(r"[0-9]{6}_[0-9a-f]{32}", folder.name) and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "Expected a bounded Phase 4 CPU epoch worker")
    values = json.loads(spec.read_bytes())
    bindings = values["bindings"]
    original = bindings["pilot"]
    own_arm(folder.parent.parent, original)
    require(bindings == cached_bindings(original), "Seed142 packet binding differs")
    root, marker = read_marker(values["replay_root"], bindings["replay_summary_sha256"])
    epoch = values["epoch"]
    planned = load_epoch(root, marker, epoch)
    require(digest(planned) == values["reference_sha256"], "Seed142 packet worker requested a different replay epoch")
    ipc = folder.parent.parent / f"ipc_{folder.name[-12:]}"
    configure_cpu_environment(folder, ipc=ipc)
    import torch
    from tools.exp18 import data
    from tools.exp18.replay import DecodedAssets

    guard = TrainOnlyGuard((folder, ipc), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    arm = original["arm_id"]
    auxiliary = arm in AUX_ARMS
    entries, identity, slots_seen = [], [], set()
    with guard:
        context, _ = initialize_data(folder / "dataset", auxiliary=auxiliary)
        if not auxiliary:
            forbid_n_image_reads(context)
        assets = DecodedAssets(max_bytes=32 * 1024 ** 2)
        geometry = matching_geometry(context) if auxiliary else None
        write_json_exclusive(folder / "fork_memory.json", data.prepare_fork_memory())
        loader = data.new_epoch_loader(context.dataset, epoch, seed=SEED, horizon=HORIZON, numpy_transport=True)
        used = 0
        for i, transported in enumerate(loader):
            require(i < BATCHES, "Seed142 packet worker emitted excess batches")
            batch = data.restore_native_batch(transported)
            native, traces, _ = native_part(context, batch, epoch, i)
            current = {row["im_file"] for row in traces}
            require(not slots_seen.intersection(current), "Seed142 packet worker repeated a TRAIN image")
            slots_seen.update(current)
            evidence = reference_identity(arm, planned[i])
            require(all(evidence[key] == value for key, value in native.items()), "Seed142 native or trace identity differs")
            packet = {"schema": NATIVE_PACKET_SCHEMA, "bindings": bindings, "arm_id": arm, "epoch": epoch,
                      "batch_index": i, "native": native["native"], "evidence": evidence}
            if auxiliary:
                prepared, geometry_packet, observed = pair_native(context, batch, epoch, i, assets, geometry)
                require(observed == evidence["auxiliary"] and geometry_packet["evidence"]["native_batch_sha256"] == native["native"]["augmented_tensors_sha256"],
                        "Seed142 current true donors or PCSS ROI targets differ from sealed replay")
                packet.update(prepared=prepared, matching_sha256=observed["matching_sha256"],
                              frozen_exposure_by_class=observed["frozen_exposure_by_class"])
                del prepared, geometry_packet
            else:
                packet["batch"] = batch
                packet["frozen_exposure_by_class"] = {str(cls): 0 for cls in range(7)}
            result = write_packet(torch, folder, i, packet, MAX_EPOCH_BYTES - used)
            used += result["bytes"]
            entries.append(result)
            identity.append({"native": packet["native"], "content_sha256": result["content_sha256"],
                             "trace_sha256": native["trace_sha256"], "n_images": evidence.get("auxiliary", {}).get("normal_images", 0)})
            del packet, batch, transported
            data.release_cpu_memory()
        require(len(entries) == BATCHES and len(slots_seen) == 668
                and guard.events["blocked_TEST"] == guard.events["blocked_CUDA"] == 0,
                "Seed142 cache native TRAIN membership or I/O scope differs")
        context.postcheck()
        assets.postcheck()
        write_json_exclusive(folder / "train_identity.json", {"epoch": epoch + 1, "seed": SEED,
                                                                   "normal_images": sum(row["n_images"] for row in identity),
                                                                   "packet_bytes": used, "batches": identity,
                                                                   "replay_summary_sha256": bindings["replay_summary_sha256"],
                                                                   "guard": dict(guard.events)})
        write_json_exclusive(folder / "prepared_index.json", entries)


class ReplayCursor:
    def __init__(self, directory, manifest, bindings, expected):
        self.directory, self.manifest, self.bindings, self.expected = directory, manifest, bindings, expected
        self.manifest_sha256 = sha256(directory / "manifest.json")
        self.next_index = 0

    def next_batch(self):
        import torch
        from tools.exp18.data import native_batch_digest

        i = self.next_index
        require(i < BATCHES and sha256(self.directory / "manifest.json") == self.manifest_sha256,
                "Seed142 cursor exhausted or its seal changed")
        receipt = self.manifest["packets"][i]
        packet = torch.load(verify_receipt(self.directory, receipt), map_location="cpu", weights_only=False)
        arm = self.bindings["pilot"]["arm_id"]
        batch = packet["prepared"].batch if arm in AUX_ARMS else packet["batch"]
        require(packet["schema"] == NATIVE_PACKET_SCHEMA and packet["bindings"] == self.bindings and packet["arm_id"] == arm
                and packet["epoch"] == self.manifest["epoch"] and packet["batch_index"] == i
                and digest(packet["evidence"]) == self.expected[i] == receipt["content_sha256"]
                and packet["native"] == packet["evidence"]["native"]
                and native_batch_digest(batch) == packet["native"]["augmented_tensors_sha256"]
                and digest([trace.sha256 for trace in batch["j2_replay"]]) == packet["evidence"]["trace_sha256"],
                "One materialized Seed142 cache packet differs from its native and replay receipt")
        self.next_index += 1
        return packet


def prepare_packet(raw, index=None):
    """Recover the canonical Phase 2 training packet shape before GPU transfer."""
    from tools.exp15.regions import inspect_regions
    from tools.pcss_v04.train_packets import _train_index, adapt_prepared

    arm = raw["arm_id"]
    frozen = raw["evidence"]
    if arm in AUX_ARMS:
        prepared = raw["prepared"]
        packet = adapt_prepared(prepared, index=index)
        require(auxiliary_part(prepared, packet) == frozen["auxiliary"], "Actual C1/C2 PCSS targets or true donors differ")
    else:
        batch = raw["batch"]
        groups = {}
        if arm == "c0":
            index = index if index is not None else _train_index()
            groups = {str(Path(name).resolve(strict=True)): index.train[index.source_for_image(name)]["group_id"]
                      for name in batch["im_file"]}
        packet = {"native_batch": batch, "regions": inspect_regions(batch, groups) if arm == "c0" else None,
                  "groups": groups, "auxiliary": None, "evidence": {"native_batch_sha256": frozen["native"]["augmented_tensors_sha256"],
                                                                      "replay_trace_sha256": frozen["trace_sha256"],
                                                                      "matching_sha256": None,
                                                                      "target_bytes_sha256": None,
                                                                      "normal_replay_sha256": None}}
    packet["replay_evidence"] = frozen
    return packet


class ReplayPackets(ContinuedPackets):
    """Own a one-epoch working cache; inherit verified ephemeral retirement."""

    def __init__(self, owned, *, bindings, replay_root):
        self.root = own_arm(owned, bindings)
        self.bindings = cached_bindings(bindings)
        self.replay_root = Path(replay_root).resolve(strict=True)
        self.summary = verify_replay(self.replay_root, bindings["replay_summary_sha256"])
        cache = self.root / "epoch_cache"
        cache.mkdir(exist_ok=False)
        self.cache = EpochPacketCache(cache, self.bindings, maximum_epoch_bytes=MAX_EPOCH_BYTES)
        self._issued = None

    def open_epoch(self, epoch):
        require(self._issued is None, "The previous Seed142 epoch cache is still active")
        rows = load_epoch(self.replay_root, self.summary, epoch)
        expected = [digest(reference_identity(self.root.name, row)) for row in rows]

        def stage(folder):
            require(shutil.disk_usage(self.root).free >= MAX_EPOCH_BYTES + MIN_FREE_BYTES,
                    "Seed142 replay needs space for one bounded epoch plus reserve")
            spec = folder / "spec.json"
            write_json_exclusive(spec, {"epoch": epoch, "bindings": self.bindings, "replay_root": str(self.replay_root),
                                        "reference_sha256": digest(rows)})
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": str(SEED), "PYTHONDONTWRITEBYTECODE": "1"}
            with (folder / "worker.log").open("xb") as log:
                child = subprocess.run([sys.executable, "-B", "-u", "-m", "tools.pcss_phase4.replay_packets", "--worker", str(spec)],
                                       env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
                log.flush()
                os.fsync(log.fileno())
            require(child.returncode == 0, f"Seed142 replay worker failed: {folder / 'worker.log'}")
            return json.loads((folder / "prepared_index.json").read_bytes())

        directory, manifest = self.cache.open_or_build(epoch, expected, stage=stage)
        self._issued = ReplayCursor(directory, manifest, self.bindings, expected)
        return self._issued


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    worker(parser.parse_args().worker)
