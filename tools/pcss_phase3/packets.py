"""Bounded Phase 3 TRAIN replay. J0 only reads native A and Polygon labels."""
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
from tools.exp18.storage_v2 import relative_receipt, verify_receipt
from tools.pcss_phase2.packets import reference
from tools.pcss_v04 import continuation_packets as continuation, pilot_packets, pilot_run

ARMS = ("j0", "c5")
NATIVE_SCHEMA = "PCSS_PHASE3_J0_NATIVE_TRAIN_PACKET_V1"


def owned_arm(path, bindings):
    path = Path(path).absolute()
    base = path.parent.parent
    require(base.parent == Path("/root") and re.fullmatch(r"p3h200_[a-z0-9_]+", base.name)
            and path.parent.name in ("smoke", "formal") and path.name in ARMS
            and path.name == bindings["arm_id"] and path.resolve(strict=True) == path and path.is_dir(),
            "Expected isolated Phase 3 arm")
    return path


def packet_bindings(bindings):
    return {"scope": "PCSS_PHASE3_H200_REPLAY_V1", "pilot": bindings,
            "arm_id": pilot_packets.SOURCE_ARM, "frozen_summary_sha256": pilot_packets.FROZEN_SUMMARY_SHA256}


def native_fingerprint(native, traces):
    return digest({"native": native, "traces": traces})


class NativeCursor(pilot_packets.PilotCursor):
    def next_batch(self):
        import torch
        from tools.exp18.data import native_batch_digest

        index = self.next_index
        require(index < pilot_packets.BATCHES
                and sha256(self.directory / "manifest.json") == self.manifest_sha256, "Native cursor changed")
        receipt = self.manifest["packets"][index]
        packet = torch.load(verify_receipt(self.directory, receipt), map_location="cpu", weights_only=False)
        batch = packet["batch"]
        traces = [trace.compact_record() for trace in batch["j2_replay"]]
        require(packet["schema"] == NATIVE_SCHEMA and packet["bindings"] == self.bindings
                and packet["epoch"] == self.manifest["epoch"] and packet["batch_index"] == index
                and native_fingerprint(packet["native"], traces) == self.expected[index] == receipt["content_sha256"]
                and native_batch_digest(batch) == packet["native"]["augmented_tensors_sha256"],
                "J0 native replay packet changed")
        self.next_index += 1
        return packet


def native_worker(spec, values, frozen):
    from tools.exp18.guards import TrainOnlyGuard, configure_cpu_environment

    folder = spec.parent
    epoch = values["epoch"]
    ipc = folder.parent.parent / f"ipc_{folder.name[-12:]}"
    configure_cpu_environment(folder, ipc=ipc)
    import torch
    from tools.exp18 import data
    from tools.exp18.checkpoint import _BoundedWriter

    guard = TrainOnlyGuard((folder, ipc), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    entries, identity = [], []
    used = 0
    with guard:
        context = data.build_dataset(data.load_runtime_config(), folder / "dataset", horizon=200)
        blocked_normals = {context.index.asset_path(record, "n").resolve()
                           for record in context.index.by_polygon.values()}

        def deny_normal(event, args):
            if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(args[0])).resolve()
                require(path not in blocked_normals, "J0 attempted to open an N image")

        sys.addaudithook(deny_normal)
        write_json_exclusive(folder / "fork_memory.json", data.prepare_fork_memory())
        loader = data.new_epoch_loader(context.dataset, epoch, seed=42, horizon=200)
        for index, transported in enumerate(loader):
            require(index < pilot_packets.BATCHES, "Native TRAIN delivered excess batches")
            batch = data.restore_native_batch(transported)
            native = data.native_evidence(context, batch, epoch=epoch, batch_index=index)
            traces = [trace.compact_record() for trace in batch["j2_replay"]]
            expected = frozen[index]
            require(native == expected["native"] and traces == expected["traces"]
                    and native["images"] == (28 if index == 20 else 32), "J0 frozen native TRAIN differs")
            fingerprint = native_fingerprint(native, traces)
            packet = {"schema": NATIVE_SCHEMA, "bindings": values["bindings"], "epoch": epoch,
                      "batch_index": index, "native": native, "batch": batch}
            path = folder / f"batch_{index:03d}.packet"
            with path.open("xb") as stream:
                torch.save(packet, _BoundedWriter(stream, pilot_packets.MAX_EPOCH_BYTES - used))
                stream.flush()
                os.fsync(stream.fileno())
            row = relative_receipt(folder, path)
            used += row["bytes"]
            entries.append({**row, "content_sha256": fingerprint})
            identity.append({"native": native, "content_sha256": fingerprint, "trace_sha256": digest(traces)})
            del packet, batch, transported
            data.release_cpu_memory()
        require(len(entries) == pilot_packets.BATCHES, "J0 native TRAIN epoch incomplete")
        context.postcheck()
        require(not guard.events["blocked_TEST"], "J0 attempted TEST access")
        write_json_exclusive(folder / "train_identity.json", {
            "schema": NATIVE_SCHEMA, "epoch": epoch + 1, "reference_sha256": values["reference_sha256"],
            "reference_summary_sha256": pilot_packets.FROZEN_SUMMARY_SHA256, "batch_count": len(entries),
            "normal_images": 0, "packet_bytes": used, "batches": identity, "guard": guard.events,
        })
        write_json_exclusive(folder / "prepared_index.json", entries)


def worker(spec):
    spec = spec.absolute()
    folder = spec.parent
    require(spec.name == "spec.json" and spec.resolve(strict=True) == spec
            and folder.parent.name == "epoch_cache" and re.fullmatch(r"[0-9]{6}_[0-9a-f]{32}", folder.name)
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Expected bounded Phase 3 CPU replay")
    values = json.loads(spec.read_bytes())
    bindings = values["bindings"]
    owned_arm(folder.parent.parent, bindings["pilot"])
    require(bindings == packet_bindings(bindings["pilot"]), "Phase 3 packet binding differs")
    if bindings["pilot"]["arm_id"] == "j0":
        frozen = reference(values["epoch"])
        require(digest(frozen) == values["reference_sha256"], "J0 TRAIN reference changed")
        native_worker(spec, values, frozen)
    else:
        with patch.multiple(continuation, START_EPOCH=0, _owned_arm=owned_arm, _packet_bindings=packet_bindings):
            continuation._worker(spec)


class Phase3Packets(continuation.ContinuedPackets):
    def __init__(self, path, *, bindings):
        self.root = owned_arm(path, bindings)
        self.bindings = packet_bindings(bindings)
        cache = self.root / "epoch_cache"
        cache.mkdir(exist_ok=False)
        self.cache = EpochPacketCache(cache, self.bindings, maximum_epoch_bytes=pilot_packets.MAX_EPOCH_BYTES)
        self._issued = None

    def open_epoch(self, epoch):
        require(self._issued is None, "Previous Phase 3 packet epoch still active")
        rows = reference(epoch)
        native = self.root.name == "j0"
        expected = ([native_fingerprint(row["native"], row["traces"]) for row in rows] if native else
                    [replay_fingerprint(row, pilot_packets.SOURCE_ARM) for row in rows])

        def stage(folder):
            require(shutil.disk_usage(self.root).free >= pilot_packets.MAX_EPOCH_BYTES + pilot_packets.MIN_FREE_BYTES,
                    "Insufficient space for bounded Phase 3 replay")
            spec = folder / "spec.json"
            write_json_exclusive(spec, {"epoch": epoch, "bindings": self.bindings, "reference_sha256": digest(rows)})
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "42", "PYTHONDONTWRITEBYTECODE": "1"}
            with (folder / "worker.log").open("xb") as log:
                process = subprocess.run([sys.executable, "-B", "-u", "-m", "tools.pcss_phase3.packets",
                                          "--worker", str(spec)], env=env, stdout=log,
                                         stderr=subprocess.STDOUT, check=False)
                log.flush()
                os.fsync(log.fileno())
            require(process.returncode == 0, f"Phase 3 TRAIN packet builder failed: {folder / 'worker.log'}")
            return pilot_run.json_read(folder / "prepared_index.json")

        folder, manifest = self.cache.open_or_build(epoch, expected, stage=stage)
        cursor = NativeCursor if native else pilot_packets.PilotCursor
        self._issued = cursor(folder, manifest, self.bindings, expected)
        return self._issued


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=Path, required=True)
    worker(cli.parse_args().worker)
