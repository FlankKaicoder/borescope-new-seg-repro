"""Prepare the seven TRAIN inputs in an isolated, independently approved CPU phase."""
import gzip
import json
import os
from pathlib import Path
import tarfile

from .amp_gate import (ARCHIVE_SHA, CACHED, PACKET_LIMIT, PACKET_SCHEMA, PREFIX, ROOT,
                       read_bound_json)
from .common import digest, require, sha256, write_json_exclusive
from .storage_journal import fsync_directory
from .storage_v2 import relative_receipt, verify_receipt

REPLAY_ROOT = Path("/root/autodl-tmp/exp18_cpu/20261125T131451Z/full_a10/replay")
REPLAY_SUMMARY = REPLAY_ROOT / "attempt_51ce065d6b3f4258af9ed55bf0f8f584/summary.json"
REPLAY_SHA = "205249b6f54fa34b8c20c1f6eac70faf30c01772d71c2edb639977c8fd9f266b"
RAW = "/root/autodl-tmp/损伤训练数据集"


def export_cached_members(archive, output):
    """Copy three opaque packet files by exact archived identity, without Torch."""
    require(sha256(archive) == ARCHIVE_SHA, "R5 archive changed")
    output = Path(output).resolve()
    output.mkdir(parents=False)
    required = {PREFIX + name: (step, size, sha) for step, (name, size, sha) in CACHED.items()}
    seen = set()
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name not in required:
                continue
            step, size, expected = required[member.name]
            require(member.name not in seen and member.isfile() and member.size == size,
                    "R5 archive member type, length or uniqueness changed")
            seen.add(member.name)
            target = output / f"r5_step_{step:04d}.pt"
            with stream.extractfile(member) as source, target.open("xb") as destination:
                for block in iter(lambda: source.read(1024**2), b""):
                    destination.write(block)
                destination.flush()
                os.fsync(destination.fileno())
            require(sha256(target) == expected, "R5 member SHA changed")
    require(seen == set(required), "R5 archive is missing a requested member")
    fsync_directory(output)


def frozen_rows(epoch, summary):
    row = summary["commits"][epoch]
    require(row["epoch"] == epoch and Path(row["chunk"]).name == row["chunk"], "Frozen epoch path differs")
    path = REPLAY_ROOT / "epochs" / row["chunk"]
    require(not path.is_symlink() and sha256(path) == row["chunk_sha256"], "Frozen epoch SHA changed")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    require(len(rows) == 21 and [r["native"]["step"] for r in rows] == list(range(epoch*21+1, epoch*21+22)),
            "Unexpected sealed epoch domain")
    return rows


def compare_case(case, frozen, native, traces, matching, n_replay):
    """Keep identity checks usable with synthetic fixtures and no Torch import."""
    require(digest(frozen) == case["record_sha256"] and digest(frozen["native"]) == case["native_sha256"]
            and digest([trace["trace_sha256"] for trace in frozen["traces"]]) == case["traces_sha256"]
            and digest(frozen["N_replay"]) == case["N_replay_sha256"],
            "Sealed case record differs from the accepted step index")
    require(native == frozen["native"] and traces == frozen["traces"]
            and matching == frozen["matching"] and list(n_replay) == frozen["N_replay"],
            "Live TRAIN packet differs from the sealed data")
    require(matching["sha256"] == case["matching_sha256"] and len(matching["a_rows"]) == case["S"]
            and len(n_replay) == case["N_images"], "TRAIN case N/S identity changed")


def _save(root, case, frozen, batch, context, refs, assets, protocol, profile):
    import torch
    from .data import compare_historical, native_evidence
    from .replay import prepare_exposure
    epoch, idx = case["epoch"], case["batch_index"]
    native = native_evidence(context, batch, epoch=epoch, batch_index=idx)
    compare_historical(native, batch["j2_replay"], *refs)
    prepared = prepare_exposure(batch, context, protocol["matching"], epoch=epoch, batch_index=idx,
                                decode_n=True, asset_cache=assets, materialize_n=True)
    require(native_evidence(context, prepared.batch, epoch=epoch, batch_index=idx) == native,
            "N preparation changed the A batch")
    traces = [trace.compact_record() for trace in prepared.batch["j2_replay"]]
    compare_case(case, frozen, native, traces, prepared.plan.to_dict(), prepared.replay_records)
    packet = {"schema": PACKET_SCHEMA, "profile_sha256": digest(profile), "step": case["step"], "native": native,
              "source_record_sha256": case["record_sha256"], "prepared": prepared}
    path = root / f"step_{case['step']:04d}.pt"
    with path.open("xb") as stream:
        torch.save(packet, stream)
        stream.flush()
        os.fsync(stream.fileno())
    receipt = relative_receipt(root, path)
    require(receipt["bytes"] <= PACKET_LIMIT, "Prepared packet exceeds the sealed per-packet limit")
    return {**receipt, "step": case["step"], "source_record_sha256": case["record_sha256"]}


def prepare_train(permit, profile, protocol, historical_dir):
    from .amp_gate import Permit
    require(isinstance(permit, Permit) and permit.stage == "prepare_train"
            and permit.document["profile_sha256"] == digest(profile), "TRAIN preparation is not authorized")
    from .protocol import validate_protocol
    validate_protocol(protocol)
    require(os.name == "posix", "Native CPU replay requires the frozen Linux worker runtime")
    from .guards import TrainOnlyGuard, configure_cpu_environment
    root = permit.output
    root.mkdir()
    configure_cpu_environment(root)
    import torch
    from .data import (build_dataset, load_references, load_runtime_config, new_epoch_loader,
                       prepare_fork_memory, release_cpu_memory, restore_native_batch)
    from .replay import DecodedAssets
    require(not torch.cuda.is_initialized(), "TRAIN preparation inherited CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    summary = read_bound_json(REPLAY_SUMMARY, REPLAY_SHA)
    require(summary["completed_epochs"] == 200 and summary["horizon"] == 200, "Wrong sealed replay horizon")
    seen, counts = [], {"historical_A_packet_load": 0, "epoch_rebuild": 0, "prepared_packet_save": 0}
    limits = permit.document["limits"]

    def take(name):
        require(counts[name] < limits[name], f"TRAIN preparation budget exhausted: {name}")
        counts[name] += 1

    guard = TrainOnlyGuard((root,), raw_roots=(RAW,))
    try:
        with guard:
            config = load_runtime_config()
            context = build_dataset(config, root / "dataset", horizon=200)
            refs = load_references(config)
            assets = DecodedAssets(max_bytes=32*1024**2)
            write_json_exclusive(root / "fork_memory.json", prepare_fork_memory())
            for case in profile["cases"]:
                epoch, idx, step = case["epoch"], case["batch_index"], case["step"]
                frozen = frozen_rows(epoch, summary)[idx]
                if case["source"]["kind"] == "R5_CACHE":
                    path = Path(historical_dir).resolve() / f"r5_step_{step:04d}.pt"
                    spec = case["source"]
                    require(not path.is_symlink() and path.stat().st_size == spec["bytes"],
                            "R5 packet path or size differs")
                    guard.allow_cpu_load(path, spec["sha256"], kind="fixed_TRAIN_CPU_batch")
                    take("historical_A_packet_load")
                    batch = torch.load(path, map_location="cpu", weights_only=False)
                    take("prepared_packet_save")
                    seen.append(_save(root, case, frozen, batch, context, refs, assets, protocol, profile))
                    del batch
                else:
                    take("epoch_rebuild")
                    count = 0
                    # Consume the entire isolated epoch so workers shut down normally.
                    for pos, transported in enumerate(new_epoch_loader(context.dataset, epoch, seed=42, horizon=200,
                                                                         numpy_transport=True)):
                        count += 1
                        require(count <= 21, "Rebuild has an extra batch")
                        if pos == idx:
                            batch = restore_native_batch(transported)
                            take("prepared_packet_save")
                            seen.append(_save(root, case, frozen, batch, context, refs, assets, protocol, profile))
                            del batch
                        del transported
                        release_cpu_memory()
                    require(count == 21, "Rebuild ended before the frozen epoch boundary")
            context.postcheck()
            assets.postcheck()
            require(counts == {name: limits[name] for name in counts} and len(seen) == 7, "TRAIN scope did not finish")
            out = {"schema": PACKET_SCHEMA, "status": "PREPARED_TRAIN_PASS", "profile_sha256": digest(profile),
                   "approval_sha256": permit.sha256, "packets": seen, "counts": counts, "guard": guard.receipt()}
            write_json_exclusive(root / "train_packets.json", out)
            fsync_directory(root)
        return out
    except BaseException as exc:
        write_json_exclusive(root / "hold.json", {"status": "HOLD", "reason": str(exc), "counts": counts})
        raise


class SealedPackets:
    def __init__(self, manifest, expected, profile, *, steps=None):
        manifest = Path(manifest)
        self.root = manifest.resolve(strict=True).parent
        require(not manifest.is_symlink() and self.root.is_relative_to(ROOT), "Unowned TRAIN manifest")
        value = read_bound_json(manifest, expected)
        require(value.get("schema") == PACKET_SCHEMA and value.get("status") == "PREPARED_TRAIN_PASS"
                and value.get("profile_sha256") == digest(profile), "TRAIN manifest identity changed")
        self.cases = {c["step"]: c for c in profile["cases"]}
        receipts = {r["step"]: r for r in value["packets"]}
        require(len(value["packets"]) == len(receipts) == len(self.cases)
                and set(receipts) == set(self.cases), "TRAIN manifest population changed")
        selected = set(receipts) if steps is None else set(steps)
        require(selected and selected <= receipts.keys(), "Unknown scoped TRAIN packet")
        self.receipts = {step: item for step, item in receipts.items() if step in selected}
        for step, item in self.receipts.items():
            require(item["file"] == f"step_{step:04d}.pt" and item["bytes"] <= PACKET_LIMIT
                    and item["source_record_sha256"] == self.cases[step]["record_sha256"], "Packet binding changed")
            verify_receipt(self.root, item)
        self.profile_sha256 = digest(profile)

    def load(self, step):
        import torch
        item = self.receipts[step]
        path = verify_receipt(self.root, item)
        packet = torch.load(path, map_location="cpu", weights_only=False)
        case = self.cases[step]
        prepared = packet["prepared"]
        require(packet["schema"] == PACKET_SCHEMA and packet["profile_sha256"] == self.profile_sha256
                and packet["step"] == step and packet["source_record_sha256"] == case["record_sha256"]
                and digest(packet["native"]) == case["native_sha256"] and prepared.plan.sha256 == case["matching_sha256"]
                and len(prepared.plan.a_rows) == case["S"]
                and (0 if prepared.normal_images is None else len(prepared.normal_images)) == case["N_images"],
                "Deserialized packet identity changed")
        from .data import native_batch_digest
        require(native_batch_digest(prepared.batch) == case["augmented_tensors_sha256"]
                and digest([trace.sha256 for trace in prepared.batch["j2_replay"]]) == case["traces_sha256"]
                and digest(list(prepared.replay_records)) == case["N_replay_sha256"], "Packet content differs from frozen case")
        return packet
