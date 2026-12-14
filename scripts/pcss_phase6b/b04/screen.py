"""Repeat the approved TRAIN-only A/N diagnostic on exactly 49 flagged and 24 previously unscreened pairs."""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.pcss_phase6.coverage_pairs import CATALOGUE, CONFIG, TRAIN, local_diagnostic, read, require

KEYS = "03d1fea477dd06df01c769dab414f88f86193eb2a62c6407e25401e659cae15c"
FOCUS = "25bfa11ea59385b1fc111593bfedb6aa5167dcb89e708dac0dc23ced1726014d"


def selected(keys, bits):
    def pin(items):
        return sha256("\n".join(sorted(items)).encode()).hexdigest()

    require(len(keys) == 521 and pin(keys) == KEYS, "Wrong TRAIN catalogue keys")
    mask = format(int(bits, 16), "0521b")
    scope = {k for k, keep in zip(sorted(keys), mask, strict=True) if keep == "1"}
    require(len(scope) == 73 and pin(scope) == FOCUS, "Wrong audit subset")
    return scope


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--selection", required=True, help="Private bitset in sorted TRAIN catalogue order")
    args = cli.parse_args()
    cfg = json.loads(read(args.config, CONFIG))
    native = json.loads(read(cfg["native_identity"], TRAIN))
    manifest = json.loads(read(cfg["manifest"], CATALOGUE))
    sources = {s["source_id"]: s for s in native["sources"]}
    records = {r["polygon_id"]: r for r in manifest["records"]}
    require(len(sources) == len(native["sources"]) == 668 and len(records) == len(manifest["records"])
            and all(s["split"] == "train" for s in [*sources.values(), *records.values()])
            and manifest["native_train_identity_sha256"] == TRAIN, "TRAIN bindings differ")
    focus = selected(records, args.selection)
    root = Path(cfg["release"]) / "dataset"
    data = []
    for key in sorted(focus):
        r = records[key]
        src = sources[r["source_id"]]
        lab = src["native_labels"][r["native_label_ordinal"]]
        require(key == lab["polygon_id"] and r["group_id"] == src["group_id"] and lab["class_id"] == r["class_id"]
                and lab["native_label_line"] == r["native_label_line"]
                and r["source_coordinates"] == lab["coordinates"] == r["n_coordinates"]
                and r["asset_type"] == "ALIGNED" and r["mapping_verified"] and r["support_complete"]
                and r["source_to_n"] == np.eye(3).tolist() and r["a_sha256"] == src["a_sha256"]
                and r["annotation_sha256"] == src["annotation_sha256"]
                and r["source_size"] == r["n_size"] == src["source_size"], "Invalid pair")
        rel = Path(src["native_image_relative"])
        require(len(rel.parts) == 3 and rel.parts[:2] == ("images", "base"), "Unexpected TRAIN path")
        images = {}
        for name in ("a", "n", "source_valid_mask", "n_valid_mask"):
            expected = r[name + "_sha256"]
            path = root / rel if name == "a" else Path(cfg["runtime_assets"][expected])
            require(not any("损伤训练数据集" in part for part in path.parts), "Raw access prohibited")
            im = Image.open(io.BytesIO(read(path, expected)))
            require(list(im.size) == src["source_size"], "Unexpected size")
            images[name] = im
        neighbors = [v["coordinates"] for v in src["native_labels"] if v["polygon_id"] != key]
        metrics, panel = local_diagnostic(images, np.asarray(lab["coordinates"], dtype=float), neighbors)
        data.append(dict(polygon_id=key, image_id=src["source_id"], group=src["group_id"],
                         n_sha256=r["n_sha256"], class_id=r["class_id"], ordinal=r["native_label_ordinal"],
                         repair=r["repair_version"], panel=panel, panel_sha256=sha256(base64.b64decode(panel)).hexdigest(),
                         **metrics))
    require(args.out.is_absolute() and args.out.parent.resolve(strict=True) == args.out.parent
            and not args.out.exists() and not args.out.is_symlink(), "New private output required")
    raw = json.dumps(dict(catalogue=CATALOGUE, train=TRAIN, focus=FOCUS, rows=data),
                     sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    with args.out.open("xb") as f:
        f.write(raw)
    print(json.dumps(dict(status="PASS", pairs=len(data), sha256=sha256(raw).hexdigest(), bytes=len(raw))))


if __name__ == "__main__":
    main()
