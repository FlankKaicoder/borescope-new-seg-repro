"""Check an apparent support discrepancy with both rasterizations on the same TRAIN masks."""
import argparse
from pathlib import Path
import shlex
import subprocess


def compare(config_path, anchor_bytes):
    import numpy as np
    from PIL import Image, ImageDraw

    require(hashlib.sha256(anchor_bytes).hexdigest() == ANCHOR, "Anchor identity differs")
    keys = {row["polygon_id"] for row in csv.DictReader(io.StringIO(anchor_bytes.decode("utf-8-sig")))
            if int(row["aux_exposures"]) > 0}
    cfg = json.loads(read(config_path, CONFIG))
    train = json.loads(read(cfg["native_identity"], TRAIN))
    catalog = json.loads(read(cfg["manifest"], CATALOGUE))
    sources = {s["source_id"]: s for s in train["sources"]}
    rows = [r for r in catalog["records"] if r["polygon_id"] in keys]
    require(len(rows) == len(keys) == 497 and catalog["native_train_identity_sha256"] == TRAIN, "Cohort")
    print("class_id,original_pixels,original_outside,rounded_pixels,rounded_outside")
    for r in rows:
        s = sources[r["source_id"]]
        require(r["split"] == s["split"] == "train" and r["source_size"] == s["source_size"]
                and r["source_coordinates"] == s["native_labels"][r["native_label_ordinal"]]["coordinates"]
                and r["mapping_verified"] and r["support_complete"], "Pair identity")
        width, height = r["source_size"]
        valid = np.ones((height, width), bool)
        for key in ("source_valid_mask_sha256", "n_valid_mask_sha256"):
            digest = r[key]
            data = read(cfg["runtime_assets"][digest], digest)
            mask = np.asarray(Image.open(io.BytesIO(data)))
            require(mask.shape == valid.shape and np.isin(mask, [0, 1, 255]).all(), "Mask geometry")
            valid &= mask > 0
        pts = np.array(r["source_coordinates"], dtype=float)
        output = [r["class_id"]]
        for p in (pts, np.rint(pts).astype(int)):
            target = Image.new("1", (width, height))
            ImageDraw.Draw(target).polygon([tuple(xy) for xy in p], fill=1)
            fg = np.asarray(target, bool)
            output.extend([int(fg.sum()), int((fg & ~valid).sum())])
        print(*output, sep=",")


def main():
    import csv
    from coverage_steps import check
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "python", "config", "private"):
        cli.add_argument(key)
    cli.add_argument("--host-key-alias")
    args = cli.parse_args()
    script = Path(__file__).resolve()
    out = Path(args.private)
    check(not out.resolve().is_relative_to(script.parents[2]), "Private outputs must be outside Git")
    anchors = script.parents[2] / "results/exp18_cpu/storage_v2/coverage/partner_diversity_by_anchor.csv"
    code = script.with_name("coverage_pairs.py").read_text(encoding="utf-8").split("def local_diagnostic")[0]
    code += script.read_text(encoding="utf-8").split("def main()")[0]
    code += f"compare({args.config!r}, {anchors.read_bytes()!r})"
    command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
    if args.host_key_alias:
        command += ["-o", "HostKeyAlias=" + args.host_key_alias]
    command += [args.host, shlex.join([args.python, "-B", "-"])]
    raw = subprocess.run(command, input=code.encode(), stdout=subprocess.PIPE, check=True).stdout
    rows = list(csv.DictReader(raw.decode().splitlines()))
    check(len(rows) == 497, "Incomplete raster check")
    with out.open("xb") as f:
        f.write(raw)
    for field in ("original_outside", "rounded_outside"):
        print(field, sum(int(r[field]) > 0 for r in rows), "instances", sum(int(r[field]) for r in rows), "pixels")
        for r in rows:
            if int(r[field]) > 0:
                print(r)


if __name__ == "__main__":
    main()
