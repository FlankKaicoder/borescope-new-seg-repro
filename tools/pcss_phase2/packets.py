"""Reuse the PCSS packet materializer against the complete frozen H200 replay."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from unittest.mock import patch

from tools.exp18.common import digest, require, write_json_exclusive
from tools.exp18.formal_v2_cache import replay_fingerprint
from tools.exp18.storage_assets import EpochPacketCache
from tools.pcss_v04 import continuation_packets as legacy, pilot_packets, pilot_run

ARMS = ("c0", "c1", "c2", "c3", "c4")
SYSTEM_ROOT = Path("/root")


def owned_arm(path, bindings):
    path = Path(path).absolute()
    base = path.parent.parent
    require(base.parent == SYSTEM_ROOT and re.fullmatch(r"p2h200_[a-z0-9_]+", base.name)
            and path.parent.name in ("smoke", "formal")
            and path.name in ARMS and bindings.get("arm_id") == path.name
            and path.resolve(strict=True) == path and path.is_dir(),
            "Phase 2 packet cache escaped its short, owned arm path")
    return path


def bindings_for(bindings):
    return {"scope": "PCSS_V04_PHASE2_H200_REPLAY_V1", "pilot": bindings,
            "arm_id": pilot_packets.SOURCE_ARM, "frozen_summary_sha256": pilot_packets.FROZEN_SUMMARY_SHA256}


def reference(epoch):
    with patch.object(legacy, "START_EPOCH", 0):
        return legacy.reference(epoch)


def worker(spec):
    with patch.multiple(legacy, START_EPOCH=0, _owned_arm=owned_arm, _packet_bindings=bindings_for):
        legacy._worker(spec)


class Phase2Packets(legacy.ContinuedPackets):
    """Keep the compact audit trail when retiring only reproducible temporary payloads."""

    def __init__(self, path, *, bindings):
        self.root = owned_arm(path, bindings)
        self.bindings = bindings_for(bindings)
        cache = self.root / "epoch_cache"
        cache.mkdir(exist_ok=False)
        self.cache = EpochPacketCache(cache, self.bindings, maximum_epoch_bytes=pilot_packets.MAX_EPOCH_BYTES)
        self._issued = None

    def open_epoch(self, epoch):
        require(self._issued is None, "Previous Phase 2 epoch packet lease is still active")
        rows = reference(epoch)
        expected = [replay_fingerprint(row, pilot_packets.SOURCE_ARM) for row in rows]

        def stage(folder):
            require(shutil.disk_usage(self.root).free >= pilot_packets.MAX_EPOCH_BYTES + pilot_packets.MIN_FREE_BYTES,
                    "Phase 2 lacks one bounded TRAIN epoch plus storage reserve")
            spec = folder / "spec.json"
            write_json_exclusive(spec, {"epoch": epoch, "bindings": self.bindings,
                                        "reference_sha256": digest(rows)})
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "42", "PYTHONDONTWRITEBYTECODE": "1"}
            with (folder / "worker.log").open("xb") as log:
                process = subprocess.run([sys.executable, "-B", "-u", "-m", "tools.pcss_phase2.packets",
                                          "--worker", str(spec)], env=env, stdout=log,
                                         stderr=subprocess.STDOUT, check=False)
                log.flush()
                os.fsync(log.fileno())
            require(process.returncode == 0, f"Frozen TRAIN packet worker failed: {folder / 'worker.log'}")
            return pilot_run.json_read(folder / "prepared_index.json")

        folder, manifest = self.cache.open_or_build(epoch, expected, stage=stage)
        self._issued = pilot_packets.PilotCursor(folder, manifest, self.bindings, expected)
        return self._issued


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    worker(parser.parse_args().worker)
