"""Confirm Phase 1 input identities and actual frozen feature routes."""

import argparse
import json

import torch

from tools.exp18.checkpoint import state_hash
from tools.exp18.common import require, sha256
from .features import FRAME, FrozenFeatures, load_samples, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    config = read_json(parser.parse_args().config)
    result = {"checkpoints": [], "expected_test_reads": 0}
    hashes = {}
    for split in ("train", "val"):
        samples = load_samples(config, split)
        hashes[split] = {x["image_sha256"] for x in samples}
        result[split] = {"images": len(samples), "polygons": sum(len(x["polygons"]) for x in samples)}
    require(not hashes["train"].intersection(hashes["val"]), "Exact TRAIN/VAL image SHA256 collision")
    for row in config["checkpoints"]:
        if row["status"] == "missing":
            result["checkpoints"].append(row)
            continue
        require(sha256(row["path"]) == row["sha256"], "Historical checkpoint file identity differs")
        payload = torch.load(row["path"], map_location="cpu", weights_only=True)
        require(state_hash(payload["state"]) == row["master_state_sha256"] and
                payload.get("step", payload.get("position", {}).get("global_update")) == row["epoch"] * 21,
                f"Historical MASTER identity differs: {row['model']} E{row['epoch']}")
        del payload
        receipt = dict(row)
        if row["epoch"] == 200:
            capture = FrozenFeatures(row)
            capture(torch.zeros(1, 3, FRAME, FRAME, device=capture.device))
            receipt["feature_layers"] = capture.layers
            receipt["unchanged"] = capture.assert_unchanged()
        result["checkpoints"].append(receipt)
    result["runtime"] = {"torch": torch.__version__, "device": torch.cuda.get_device_name(),
                         "cuda": torch.version.cuda}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
