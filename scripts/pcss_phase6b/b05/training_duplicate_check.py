"""Cross-source visual duplicate check. Only AeBAD training good, and authenticated V1 TRAIN and VAL."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import io
import json
import sys

import numpy as np
from PIL import Image

from audit_external import AE, check, external_files, verify_root

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[1] / "pcss_phase6"))
from collect import members  # noqa: E402
from tools.dataset.audit_dataset import (CORRELATION_MIN, DHASH_DISTANCE, PHASH_DISTANCE,
                                         UnionFind, image_fingerprints)  # noqa: E402


def append(bank, key, path, expected=None):
    raw = verify_root(path).read_bytes()
    h = sha256(raw).hexdigest()
    check(expected is None or h == expected, "Frozen image identity mismatch")
    with Image.open(io.BytesIO(raw)) as im:
        # JPEG draft scaling would change the pinned hashes, so decode at native resolution.
        ph, dh, vec = image_fingerprints(im)
        identity = im.size, sha256(im.convert("RGB").tobytes()).hexdigest()
    bank.append((key, h, identity, ph, dh, vec))


def compare(rows, a, b):
    hashes, pixels = [{x[column] for x in a} for column in (1, 2)]
    corr = np.stack([x[-1] for x in a]) @ np.stack([x[-1] for x in b]).T
    pairs = [(int(i), int(j)) for i, j in zip(*np.where(corr >= CORRELATION_MIN)) if a is not b or i < j]
    matched = [(i, j) for i, j in pairs if ((a[i][3] ^ b[j][3]).bit_count() <= PHASH_DISTANCE
                                           and (a[i][4] ^ b[j][4]).bit_count() <= DHASH_DISTANCE)]
    key = a[0][0] + "_vs_" + b[0][0]
    data = dict(n1=len(a), n2=len(b), high_correlations=len(pairs), strict_pairs_including_exact=len(matched))
    if a is b:
        components = UnionFind(range(len(a)))
        for i, j in matched:
            components.union(i, j)
        sizes = Counter(components.find(i) for i in range(len(a)))
        data.update(unique_bytes=len(hashes), unique_rgb=len(pixels), groups=len(sizes),
                    largest=max(sizes.values()), images_in_multi=sum(n for n in sizes.values() if n > 1))
    else:
        data.update(sha_match=len(hashes & {x[1] for x in b}), rgb_match=len(pixels & {x[2] for x in b}),
                    max_gray_corr=round(float(corr.max()), 6))
    rows[key] = data


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("releases", "audit", "phase6a", "out", "public"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    source = verify_root(args.releases)
    archive = verify_root(args.phase6a)
    check(source.name == "opensource_scopedata" and archive.name == "pcss-phase6a-audit-20261213", "Separate inputs")
    seal = json.loads(verify_root(args.audit).read_text(encoding="utf8"))
    check(seal["admission"] == "HOLD" and seal[AE]["mask_image_pairs"] == 1149, "Expected release audit")
    index = verify_root(archive / "inputs04")
    all_banks = {"train": [], "val": [], "AeBAD_S": [], "AeBAD_V": []}
    for split, image_id, _, digest, *_, ext in members([verify_root(index / f"{s}.json").read_bytes()
                                                         for s in ("train", "val")]):
        append(all_banks[split], split, index / split / (image_id + ext), digest)
    for subset, ext, n in (("AeBAD_S", ".png", 521), ("AeBAD_V", ".jpg", 707)):
        root = verify_root(source / AE / "data" / "AeBAD" / subset / "train" / "good")
        for p in sorted(external_files(root)):
            if p.name.startswith("._"):
                continue
            check(p.suffix == ext, "Training extension")
            append(all_banks[subset], subset, p)
        check(len(all_banks[subset]) == n == seal[AE]["images_and_masks"][subset + "/training_good"],
              "Changed external training population")
        print(subset, n, "training fingerprints", flush=True)
    stats = {}
    for subset in ("AeBAD_S", "AeBAD_V"):
        for b in (subset, "train", "val"):
            compare(stats, all_banks[subset], all_banks[b])
    compare(stats, all_banks["AeBAD_S"], all_banks["AeBAD_V"])
    summary = dict(boundary="AeBAD training good and frozen V1 TRAIN/VAL copies only",
                   hash_thresholds=[PHASH_DISTANCE, DHASH_DISTANCE, CORRELATION_MIN],
                   analysis=stats, provenance_confirmed=False, admitted=0)
    for folder in (args.out, args.public):
        check(not any(folder.resolve().is_relative_to(p) for p in (source, archive)), "Outputs separate")
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "training_duplicate_check.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(summary, stream, sort_keys=True, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    run()
