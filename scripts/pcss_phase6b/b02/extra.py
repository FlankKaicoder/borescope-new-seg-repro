"""Construct three authenticated TRAIN-only CPU diagnostics outside all experiment roots."""
import argparse
from collections import Counter
import os
from pathlib import Path
import random

from tools.exp18 import data
from tools.exp18.common import require, sha256
from .history import json_out

# Recovered directly from the authenticated Seed42 H200 replay, zero-based loader index.
PINS = {
    9: ("134702000a327b429ee4ac655c59e55cde89eae4d8fa7925adcf81b4409fb635",
        "190ef1f033305cc2cb645c9cb6652a7903b35fbc3897836edfc7aadf1def95f1", 4, 4),
    15: ("077b4f20aaaea46236c9df9d02ece7d95d9675478f246812bc3151c2ae0dd561",
         "128be3ac3b900d60e6b57c8d04db10ac3a5c5be510072f9fc6cf3b08731dfd6e", 4, 4),
    2129: ("f1ad53d18d930a182f89b09083e740d5a4bd3630eab522c04d812445e875aa71",
           "f8d0c1b24ca5592310e25f09e8312a8d31f2db119fe91162cc09cc781c565f6e", 25, 14),
}


def build(context, assets, epoch, step, batch, out):
    import torch
    from tools.exp18.protocol import make_protocol
    from tools.exp18.replay import prepare_exposure
    from tools.pcss_v04.train_packets import adapt_prepared

    idx = (step - 1) % 21
    base = data.native_evidence(context, batch, epoch=epoch, batch_index=idx)
    native, key, roi, n = PINS[step]
    require(base["step"] == step and base["augmented_tensors_sha256"] == native, "Native pin")
    protocol = {**make_protocol(200)["matching"], "expected_scipy_version": "1.18.0"}
    prepared = prepare_exposure(batch, context, protocol, epoch=epoch, batch_index=idx, asset_cache=assets)
    evidence = adapt_prepared(prepared, index=context.index)["evidence"]
    require(evidence["native_batch_sha256"] == native and evidence["matching_sha256"] == key
            and evidence["selected_pair_count"] == roi and evidence["normal_image_count"] == n,
            "TRAIN-only extra diagnostic mismatch")
    counts = Counter(x.class_id for x in prepared.plan.selected_candidates)
    packet = {"schema": "PHASE6B_L1_ONLY", "native": base, "prepared": prepared, "matching_sha256": key,
              "epoch": epoch, "batch_index": idx, "frozen_exposure_by_class": {str(i): counts[i] for i in range(7)}}
    path = out / f"U{step:04d}.packet"
    with path.open("xb") as stream:
        torch.save(packet, stream)
        stream.flush()
        os.fsync(stream.fileno())
    result = dict(file=path.name, bytes=path.stat().st_size, sha256=sha256(path), native=native, matching=key,
                  selected=roi, n=n, foreground=evidence["foreground_survival_count"],
                  valid=evidence["valid_pair_count"], target_sha256=evidence["target_bytes_sha256"],
                  normal_sha256=evidence["normal_replay_sha256"])
    print(step, result, flush=True)
    return result


def main():
    from tools.exp18.guards import configure_cpu_environment
    from .observer import ObservedGuard, prepare_font_cache
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("PYTHONHASHSEED") == "42"
            and out.parent == Path("/root/p6final_20261214") and out.name.startswith("b02_"), "Scope")
    out.mkdir(exist_ok=False)
    local = out / "scratch"
    configure_cpu_environment(local, ipc=out / "ipc")
    prepare_font_cache(local)
    guard = ObservedGuard((local, out / "ipc", out), raw_roots=("/root/autodl-tmp/损伤训练数据集",))
    with guard:
        import cv2
        import numpy as np
        import torch
        from tools.exp18.replay import DecodedAssets
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        random.seed(42)
        np.random.seed(42)
        torch.random.default_generator.manual_seed(42)
        context = data.build_dataset(data.load_runtime_config(), local / "dataset", horizon=200)
        assets = DecodedAssets(max_bytes=32 * 1024**2)
        data.prepare_fork_memory()
        files = {}
        for epoch in sorted({(s - 1)//21 for s in PINS}):
            assets.items.clear()
            assets.bytes = 0
            data.release_cpu_memory()
            loader = data.new_epoch_loader(context.dataset, epoch, seed=42, horizon=200, numpy_transport=True)
            for i, transported in enumerate(loader):
                step = epoch * 21 + i + 1
                if step in PINS:
                    files[step] = build(context, assets, epoch, step, data.restore_native_batch(transported), out)
                del transported
                data.release_cpu_memory()
        context.postcheck()
        assets.postcheck()
        guard.report()
        print("EXTRA_KEYS", sorted(files), "expected", sorted(PINS), flush=True)
        require(files.keys() == PINS.keys() and not any(guard.events.values()), "Incomplete")
        json_out(out / "EXTRA.json", dict(files=files, source_sha256=sha256(__file__), seed=42, split="train",
                                        scope=dict(guard.events)))
        print("EXTRA.json", sha256(out / "EXTRA.json"), flush=True)


if __name__ == "__main__":
    main()
