"""Seal genuine Seed142 native and true-PCSS TRAIN input identities before GPU work."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.exp18 import data
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from tools.exp18.native_adapter import _replay_reference
from tools.exp18.protocol import make_protocol
from tools.exp18.replay import DecodedAssets, replay_source_manifest
from tools.exp18.storage_journal import fsync_directory
from tools.pcss_v04.pilot_packets import FROZEN_ROOT, FROZEN_SUMMARY_SHA256

from .replay_common import (BATCHES, HORIZON, MATCHING, PASS_SCHEMA, ROW_SCHEMA, SEED,
                            initialize_data, matching_geometry, native_part, pair_native, trace_signatures)


OLD_REPLAY = {"replay_summary": FROZEN_ROOT / "summary.json", "replay_summary_sha256": FROZEN_SUMMARY_SHA256,
              "replay_epochs_root": FROZEN_ROOT / "epochs"}
BASELINE = make_protocol(HORIZON)


def old_epoch(epoch):
    rows = _replay_reference(OLD_REPLAY, BASELINE, epoch)
    by_source, signatures = {}, []
    require(all(row["matching"]["config"]["matching_seed"] == 42
                and row["matching"]["config"]["expected_scipy_version"] == MATCHING["expected_scipy_version"]
                for row in rows), "Original Seed42 solver or seed binding differs")
    for step, row in enumerate(rows):
        collected = []
        for slot, trace in enumerate(row["traces"]):
            name = trace["im_file"]
            require(name not in by_source, "Frozen Seed42 epoch contains a repeated TRAIN image")
            geometry, hsv = trace_signatures(trace)
            by_source[name] = (step, slot, geometry, hsv)
            collected.append((geometry, hsv))
        signatures.append((digest([x[0] for x in collected]), digest([x[1] for x in collected])))
    require(len(by_source) == 668, "Frozen Seed42 source population differs")
    return rows, by_source, signatures


def replay_one(context, epoch, root, bind, assets, geometry):
    filename = f"epoch_{epoch:03d}.jsonl.gz"
    output = root / "epochs" / filename
    old, old_sources, old_signatures = old_epoch(epoch)
    counts, comparison, slots_seen = Counter(), Counter(), set()
    selected_classes, active_classes, candidate_classes, selected_polygons = Counter(), Counter(), Counter(), set()
    rows = []
    assets.items.clear()
    assets.bytes = 0
    loader = data.new_epoch_loader(context.dataset, epoch, seed=SEED, horizon=HORIZON, numpy_transport=True)
    for batch_index, transported in enumerate(loader):
        require(batch_index < BATCHES, "Seed142 emitted too many batches")
        batch = data.restore_native_batch(transported)
        proof, traces, signatures = native_part(context, batch, epoch, batch_index)
        original = old[batch_index]["native"]
        old_geometry, old_hsv = old_signatures[batch_index]
        comparison.update(steps_compared=1,
                          positional_order_changed=int(proof["native"]["ordered_sources_sha256"] != original["ordered_sources_sha256"]),
                          positional_native_tensor_changed=int(proof["native"]["augmented_tensors_sha256"] != original["augmented_tensors_sha256"]),
                          positional_geometry_changed=int(proof["geometry_sha256"] != old_geometry),
                          positional_hsv_changed=int(proof["hsv_sha256"] != old_hsv))
        for slot, (trace, (geo, hsv)) in enumerate(zip(traces, signatures, strict=True)):
            name = trace["im_file"]
            require(name in old_sources and name not in slots_seen, "Fresh epoch TRAIN identity differs")
            slots_seen.add(name)
            old_step, old_slot, source_geo, source_hsv = old_sources[name]
            comparison.update(same_epoch_source_comparisons=1,
                              source_step_or_slot_changed=int((batch_index, slot) != (old_step, old_slot)),
                              source_matched_geometry_changed=int(geo != source_geo),
                              source_matched_hsv_changed=int(hsv != source_hsv))
        prepared, packet, auxiliary = pair_native(context, batch, epoch, batch_index, assets, geometry)
        require(packet["evidence"]["native_batch_sha256"] == proof["native"]["augmented_tensors_sha256"],
                "True auxiliary replay changed native A bytes")
        rows.append({"schema": ROW_SCHEMA, **proof, "auxiliary": auxiliary})
        counts.update(steps=1, images=proof["native"]["images"], raw_targets=proof["native"]["raw_targets"],
                      native_augmented_targets=proof["native"]["augmented_targets"],
                      full_batches=int(proof["native"]["images"] == 32), tail_batches=int(proof["native"]["images"] == 28),
                      matched_rois=auxiliary["matched_roi_count"], foreground_rois=auxiliary["foreground_roi_count"],
                      valid_rois=auxiliary["valid_roi_count"], normal_images=auxiliary["normal_images"],
                      active_steps=int(auxiliary["valid_roi_count"] > 0), empty_steps=int(auxiliary["valid_roi_count"] == 0),
                      empty_matched_pair_steps=int(auxiliary["matched_roi_count"] == 0))
        selected_classes.update(auxiliary["frozen_exposure_by_class"])
        active_classes.update(auxiliary["active_exposure_by_class"])
        candidate_classes.update(auxiliary["candidate_by_class"])
        selected_polygons.update(row["polygon_id"] for row in auxiliary["true_pairs"])
        del prepared, packet, batch, transported
        data.release_cpu_memory()
    require(len(rows) == BATCHES and counts["images"] == len(slots_seen) == 668 and counts["raw_targets"] == 1266
            and counts["full_batches"] == 20 and counts["tail_batches"] == 1 and selected_classes["5"] == 0
            and counts["steps"] == counts["active_steps"] + counts["empty_steps"] and slots_seen == set(old_sources),
            "Fresh Seed142 epoch count or frozen seven-/six-class boundary differs")
    with output.open("xb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=1, mtime=0) as packed:
            for row in rows:
                packed.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    commit = {"epoch": epoch, "file": filename, "bytes": output.stat().st_size, "sha256": sha256(output),
              "rows_sha256": digest(rows), "source_bindings_sha256": bind, "counts": dict(counts),
              "class_exposures": dict(selected_classes), "active_class_exposures": dict(active_classes),
              "candidate_by_class": dict(candidate_classes),
              "selected_polygons": sorted(selected_polygons), "seed42_comparison": dict(comparison)}
    write_json_exclusive(root / "epochs" / f"epoch_{epoch:03d}.commit.json", commit)
    fsync_directory(root / "epochs")
    return commit


def shard(root, shard_id, shards, epoch_count):
    from tools.exp18.guards import TrainOnlyGuard, configure_cpu_environment

    local = root / f"cpu-{shard_id}"
    local.mkdir(exist_ok=False)
    ipc = root / f"ipc-{shard_id}"
    configure_cpu_environment(local, ipc=ipc)
    config = json.loads((root / "SOURCE_BINDINGS.json").read_bytes())
    bind = digest(config)
    guard = TrainOnlyGuard((local, ipc, root / "epochs"), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    planned = list(range(shard_id, epoch_count, shards))
    with guard:
        context, input_receipt = initialize_data(local / "dataset", auxiliary=True)
        geometry = matching_geometry(context)
        assets = DecodedAssets(max_bytes=32 * 1024 ** 2)
        write_json_exclusive(local / "FORK_MEMORY.json", data.prepare_fork_memory())
        for epoch in planned:
            start = time.monotonic()
            commit = replay_one(context, epoch, root, bind, assets, geometry)
            print(json.dumps({"epoch": epoch + 1, "seconds": time.monotonic() - start,
                              "counts": commit["counts"], "class_exposures": commit["class_exposures"]}), flush=True)
        context.postcheck()
        assets.postcheck()
        require(guard.events["blocked_TEST"] == 0 and guard.events["blocked_CUDA"] == 0,
                "Unexpected TRAIN scope or CUDA access in Seed142 replay")
        write_json_exclusive(local / "SHARD_COMPLETE.json", {**input_receipt, "epochs": planned,
                                                                  "bound": bind, "guard": dict(guard.events)})


def producer_bindings():
    files = Path(__file__).resolve().parent
    return {"schema": "PCSS_PHASE4_SEED142_BINDINGS_V1", "seed": SEED, "matching_seed": SEED, "matching": MATCHING,
            "old_replay_summary_sha256": FROZEN_SUMMARY_SHA256,
            "runtime_config_sha256": data.RUNTIME_CONFIG_SHA256, "trusted_manifest_sha256": data.MANIFEST_SHA256,
            "native_train_identity_sha256": data.NATIVE_IDENTITY_SHA256,
            "source_sha256": {name: sha256(files / name) for name in ("replay_common.py", "replay_producer.py")},
            "historical_dependency_hashes": replay_source_manifest()}


def build(root, epoch_count, shards):
    root.mkdir(exist_ok=False)
    (root / "epochs").mkdir()
    bind = producer_bindings()
    write_json_exclusive(root / "SOURCE_BINDINGS.json", bind)
    start = time.monotonic()

    def worker(id_):
        log = root / f"CPU_{id_}.log"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": str(SEED), "PYTHONDONTWRITEBYTECODE": "1",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        with log.open("xb") as stream:
            proc = subprocess.run([sys.executable, "-B", "-u", "-m", "tools.pcss_phase4.replay_producer", "shard",
                                   str(root), "--epoch-count", str(epoch_count), "--shards", str(shards), "--shard-id", str(id_)],
                                  env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
            stream.flush()
            os.fsync(stream.fileno())
        return id_, proc.returncode

    with ThreadPoolExecutor(max_workers=shards) as pool:
        outcomes = dict(pool.map(worker, range(shards)))
    require(set(outcomes) == set(range(shards)) and all(code == 0 for code in outcomes.values()),
            f"Seed142 replay workers failed: {outcomes}")
    totals, comparison, class_exposures, active_exposures, candidate_by_class = (Counter() for _ in range(5))
    commits, polys = [], set()
    catalogues = [json.loads((root / f"cpu-{i}/SHARD_COMPLETE.json").read_bytes()) for i in range(shards)]
    guards = [row.pop("guard") for row in catalogues]
    finished = sorted(epoch for row in catalogues for epoch in row.pop("epochs"))
    require(finished == list(range(epoch_count)) and all(row == catalogues[0] for row in catalogues),
            "Seed142 replay shard coverage or bindings differ")
    full_by_class = {str(cls): set() for cls in range(7)}
    for epoch in range(epoch_count):
        row = json.loads((root / "epochs" / f"epoch_{epoch:03d}.commit.json").read_bytes())
        path = root / "epochs" / row["file"]
        require(row["epoch"] == epoch and path.name == f"epoch_{epoch:03d}.jsonl.gz" and row["source_bindings_sha256"] == digest(bind)
                and path.stat().st_size == row["bytes"] and sha256(path) == row["sha256"], "Seed142 epoch changed during merge")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            decoded = [json.loads(line) for line in stream]
        require(len(decoded) == BATCHES and digest(decoded) == row["rows_sha256"], "Seed142 stored epoch content differs")
        for sample in decoded:
            for pair in sample["auxiliary"]["true_pairs"]:
                full_by_class[str(pair["class_id"])].add(pair["polygon_id"])
        totals.update(row["counts"])
        comparison.update(row["seed42_comparison"])
        class_exposures.update(row["class_exposures"])
        active_exposures.update(row["active_class_exposures"])
        candidate_by_class.update(row["candidate_by_class"])
        polys.update(row["selected_polygons"])
        commits.append({key: row[key] for key in ("epoch", "file", "bytes", "sha256", "rows_sha256", "counts")})
    require(comparison["steps_compared"] == totals["steps"] == epoch_count * BATCHES
            and comparison["same_epoch_source_comparisons"] == totals["images"] == epoch_count * 668
            and class_exposures["5"] == 0 and comparison["positional_order_changed"] == totals["steps"]
            and comparison["source_matched_geometry_changed"] > 0 and comparison["source_matched_hsv_changed"] > 0,
            "The Seed142-native replay and direct independent geometry/HSV distinction did not pass")
    full = epoch_count == HORIZON
    report = {"schema": PASS_SCHEMA, "status": "PASS" if full else "SAMPLE_PASS", "seed": SEED, "matching_seed": SEED,
              "epochs": epoch_count, "steps": totals["steps"], "totals": dict(totals), "commits": commits,
              "native_counts": {"images": 668, "instances": 1266, "full_batches_each_epoch": 20, "tail_images": 28},
              "seed42_comparison": dict(comparison), "matched_polygons": len(polys),
              "matched_polygons_by_class": {key: len(values) for key, values in full_by_class.items()},
              "class_exposures": dict(class_exposures), "active_class_exposures": dict(active_exposures),
              "candidate_by_class": dict(candidate_by_class),
              "active_steps": totals["active_steps"], "empty_steps": totals["empty_steps"],
              "catalogue": catalogues[0], "source_bindings_sha256": sha256(root / "SOURCE_BINDINGS.json"),
              "cpu_worker_guard": guards, "elapsed_seconds": time.monotonic() - start,
              "test_reads": 0, "val_reads": 0, "gpu_initializations": 0, "updates": 0}
    marker = root / ("REPLAY_PASS.json" if full else "REPLAY_SAMPLE.json")
    write_json_exclusive(marker, report)
    print(json.dumps({key: value for key, value in report.items() if key != "commits"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "shard"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--epoch-count", type=int, default=HORIZON)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int)
    args = parser.parse_args()
    require(0 < args.shards <= min(args.epoch_count, 3) and 1 <= args.epoch_count <= HORIZON,
            "Seed142 CPU replay scheduling exceeds its fixed limits")
    if args.mode == "build":
        build(args.root.resolve(), args.epoch_count, args.shards)
    else:
        require(args.shard_id is not None and 0 <= args.shard_id < args.shards, "Expected an assigned replay shard")
        shard(args.root.resolve(strict=True), args.shard_id, args.shards, args.epoch_count)
