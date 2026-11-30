"""Open the sealed E51–E200 H200 TRAIN packets without changing the Pilot producer."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from unittest.mock import patch

from tools.exp18.common import digest, require, write_json_exclusive
from tools.exp18.formal_v2_cache import replay_fingerprint
from tools.exp18.native_adapter import _replay_reference
from tools.exp18.protocol import make_protocol
from tools.exp18.storage_assets import EpochPacketCache
from tools.exp18.storage_journal import fsync_directory
from tools.exp18.storage_v2 import verify_receipt
from tools.pcss_v04 import pilot_packets


START_EPOCH = 50
HORIZON = 200
HISTORICAL_LAST_STEP = 2100
PACKET_SCOPE = "PCSS_V04_CONTINUATION_H200_INPUT_V1"
PILOT_ROOT = Path("/root/autodl-tmp/pcss_v04_pilot_seed42_20261130")
ARMS = {"pilot_a", "pilot_an"}


def reference(epoch):
    """Exact accepted 21-step ledger for a zero-based continuation epoch."""
    require(type(epoch) is int and START_EPOCH <= epoch < HORIZON, "TRAIN continuation is scoped to E51–E200")
    root = pilot_packets.FROZEN_ROOT
    config = {"replay_summary": root / "summary.json", "replay_summary_sha256": pilot_packets.FROZEN_SUMMARY_SHA256,
              "replay_epochs_root": root / "epochs"}
    return _replay_reference(config, make_protocol(HORIZON), epoch)


def _owned_arm(arm_root, bindings):
    arm = Path(arm_root).absolute()
    require(arm.resolve(strict=True) == arm and arm.is_dir() and arm.name in ARMS
            and not arm.is_relative_to(PILOT_ROOT) and not arm.is_relative_to(pilot_packets.FROZEN_ROOT.parent)
            and bindings.get("arm_id") == arm.name, "Continuation cache requires its own arm workspace")
    return arm


def _packet_bindings(bindings):
    return {"scope": PACKET_SCOPE, "pilot": bindings, "arm_id": pilot_packets.SOURCE_ARM,
            "frozen_summary_sha256": pilot_packets.FROZEN_SUMMARY_SHA256}


def _compare_historical_or_h200(original, frozen_rows, native, traces, j1, r5):
    step = native["step"]
    frozen = frozen_rows.get(step)
    require(frozen is not None and native == frozen["native"]
            and [trace.compact_record() for trace in traces] == frozen["traces"],
            "Continuation native tensors, source order, or ReplayTrace differ from sealed H200")
    if step <= HISTORICAL_LAST_STEP:
        require(frozen["historical_J1_R5_data_equal"] is True, "Expected archived J1/R5 parity through E100")
        return original(native, traces, j1, r5)
    require(frozen["historical_J1_R5_data_equal"] is False and original(native, traces, j1, r5) is False,
            "Unexpected J1/R5 comparison outside its original TRAIN horizon")
    # This branch has checked full frozen native and trace identity above. The
    # original packet worker still verifies MatchingPlan and replayed N bytes.
    return True


def _worker(spec):
    from tools.exp18 import data

    spec = Path(spec).absolute()
    folder = spec.parent
    require(spec.name == "spec.json" and spec.resolve(strict=True) == spec
            and folder.parent.name == "epoch_cache" and re.fullmatch(r"[0-9]{6}_[0-9a-f]{32}", folder.name)
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Expected bounded continuation CPU worker spec")
    values = json.loads(spec.read_bytes())
    bindings = values["bindings"]
    _owned_arm(folder.parent.parent, bindings["pilot"])
    require(bindings == _packet_bindings(bindings["pilot"]), "Continuation worker identity differs")
    epoch = values["epoch"]
    frozen = reference(epoch)
    require(values["reference_sha256"] == digest(frozen), "Continuation worker references another TRAIN epoch")
    indexed = {row["native"]["step"]: row for row in frozen}
    original = data.compare_historical

    def sealed_reference(requested):
        require(requested == epoch, "Worker left its frozen epoch")
        return frozen

    def compare(native, traces, j1, r5):
        return _compare_historical_or_h200(original, indexed, native, traces, j1, r5)

    with patch.object(pilot_packets, "_reference", sealed_reference), patch.object(data, "compare_historical", compare):
        pilot_packets._prepare_worker(spec)


class ContinuedPackets:
    """One active epoch of unchanged TRAIN data per continuation arm."""

    def __init__(self, arm_root, *, bindings):
        self.root = _owned_arm(arm_root, bindings)
        self.bindings = _packet_bindings(bindings)
        cache = self.root / "epoch_cache"
        cache.mkdir(exist_ok=True)
        self.cache = EpochPacketCache(cache, self.bindings, maximum_epoch_bytes=pilot_packets.MAX_EPOCH_BYTES)
        self._issued = None

    def open_epoch(self, epoch):
        require(self._issued is None, "Previous continuation epoch is still open")
        frozen = reference(epoch)
        expected = [replay_fingerprint(row, pilot_packets.SOURCE_ARM) for row in frozen]

        def stage(folder):
            require(shutil.disk_usage(self.root).free >= pilot_packets.MAX_EPOCH_BYTES + pilot_packets.MIN_FREE_BYTES,
                    "Continuation workspace lacks one bounded TRAIN epoch plus reserve")
            spec = folder / "spec.json"
            write_json_exclusive(spec, {"epoch": epoch, "bindings": self.bindings, "reference_sha256": digest(frozen)})
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "42", "PYTHONDONTWRITEBYTECODE": "1"}
            argv = [sys.executable, "-B", "-u", "-m", "tools.pcss_v04.continuation_packets", "--worker", str(spec)]
            with (folder / "worker.log").open("xb") as log:
                result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
                log.flush()
                os.fsync(log.fileno())
            require(result.returncode == 0, f"Continuation CPU packet worker failed. See {folder / 'worker.log'}")
            return json.loads((folder / "prepared_index.json").read_bytes())

        directory, manifest = self.cache.open_or_build(epoch, expected, stage=stage)
        self._issued = pilot_packets.PilotCursor(directory, manifest, self.bindings, expected)
        return self._issued

    def release_committed(self, cursor, epoch_receipt):
        """Retire only the consumed epoch payload after its own journal is committed."""
        require(cursor is self._issued and cursor is not None and cursor.next_index == pilot_packets.BATCHES,
                "Cannot retire an unconsumed continuation cursor")
        epoch = cursor.manifest["epoch"] + 1
        require(epoch_receipt["epoch"] == epoch and epoch_receipt["step"] == epoch * pilot_packets.BATCHES,
                "Epoch receipt differs from its continuation cursor")
        journal = self.root / "epochs.jsonl"
        require(journal.resolve(strict=True) == journal and journal.is_file(), "Expected owned continuation epoch journal")
        line = b""
        with journal.open("rb") as stream:
            for line in stream:
                pass
        require(line.endswith(b"\n") and json.loads(line) == epoch_receipt,
                "Current epoch receipt has not been committed to the continuation journal")
        checkpoint = epoch_receipt.get("checkpoint")
        if epoch % 5 == 0 or checkpoint is not None:
            require(isinstance(checkpoint, dict), "Scheduled epoch lacks a committed checkpoint")
            name = PurePosixPath(checkpoint["file"])
            require(name.parts == ("checkpoints", f"E{epoch:03d}.pt") and checkpoint["epoch"] == epoch
                    and checkpoint["step"] == epoch_receipt["step"], "Epoch receipt has another checkpoint identity")
            verify_receipt(self.root / "checkpoints", {**checkpoint, "file": name.name})

        generations, live = self.cache._live_catalog
        row = (cursor.directory, cursor.manifest, False)
        require(live == [row] and cursor.directory.parent == self.cache.root, "Unexpected continuation cache generation")
        folder, manifest, _ = row
        for packet in manifest["packets"]:
            verify_receipt(folder, packet)
        ticket = {"manifest_sha256": digest(manifest)}
        write_json_exclusive(folder / "retire_begin.json", ticket)
        fsync_directory(folder)
        for packet in manifest["packets"]:
            self.cache.retirement(folder, packet)
        write_json_exclusive(folder / "retire_commit.json", ticket)
        fsync_directory(folder)
        generations[generations.index(row)] = (folder, manifest, True)
        live.clear()
        self._issued = None


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", required=True, type=Path)
    _worker(cli.parse_args().worker)
