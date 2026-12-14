"""TRAIN geometry stress tests with one fixed crop and one balanced four-image layout."""
import argparse
import json
from pathlib import Path
from statistics import median
from collections import defaultdict

import cv2
import numpy as np

from tools.exp18.common import require, sha256
from tools.exp18.data import NATIVE_IDENTITY_SHA256
from .history import roster, table
from .geometry import area
from .continuous import coverage


def sources(root):
    train = root / "pcss-phase6a-audit-20261213/inputs04/train"
    require(sha256(train.with_suffix(".json")) == NATIVE_IDENTITY_SHA256, "TRAIN pin")
    items = json.loads(train.with_suffix(".json").read_bytes())["sources"]
    lookup = roster(items, train)
    by_source = {}
    for src in sorted(items, key=lambda r: int(r["source_id"])):
        sid = str(src["source_id"])
        labels = lookup[sid]
        count = sum(label == "corrosion" for _, label, _ in labels)
        size = np.asarray(src["source_size"], dtype=np.float64)
        canvas = size * (640. / max(size))
        records = []
        for row, (pid, label, band) in zip(src["native_labels"], labels, strict=True):
            vertices = np.asarray(row["normalized_native_coordinates"], dtype=np.float64).reshape(-1, 2)
            xy = vertices * canvas + .5 * (640. - canvas)
            geom = area(xy)
            length = cv2.arcLength(xy.astype(np.float32), True)
            thin = label == "Crack" and (geom < .15 * np.prod(np.ptp(xy, axis=0)) or 2 * geom < 4 * length)
            tags = ["all", label, label + "_" + band]
            if label == "corrosion" and count >= 5:
                tags.append("dense_corrosion")
            if thin:
                tags.append("thin_Crack")
            records.append(dict(pid=pid, sid=sid, label=label, band=band, tags=tags, xy=xy, unit=src["group_id"]))
        by_source[sid] = records
    return by_source


def inspect(poly):
    full = area(poly)
    weight = coverage(poly)
    visible = weight.sum()
    eff = float(visible**2 / np.square(weight).sum()) if visible else 0.
    return dict(visible=float(visible), ratio=float(visible / full) if full else 0., effective=eff)


def summarize(key, entries):
    return dict(layout=key[0], stratum=key[1], instances=len(entries),
                groups=len({e["unit"] for e, _ in entries}), images=len({e["sid"] for e, _ in entries}),
                fully_missing=sum(v["ratio"] < 1.e-8 for _, v in entries),
                partial=sum(1.e-8 <= v["ratio"] < .999999 for _, v in entries),
                fraction_lt_half=sum(v["ratio"] < .5 for _, v in entries),
                visible_px_median=median(v["visible"] for _, v in entries),
                effective_median=median(v["effective"] for _, v in entries),
                effective_lt2=sum(v["effective"] < 2 for _, v in entries),
                equivalent_lt1cell=sum(v["visible"] < 64 for _, v in entries))


def audit(root):
    groups = defaultdict(list)
    by_source = sources(root)
    for idx, items in enumerate(by_source.values()):
        # 668 sources sorted numerically into 167 fixed groups of four. Padding scaled with the image.
        tile = np.array([idx % 2, idx // 2 % 2]) * 320.
        for entry in items:
            xy = entry["xy"]
            for key, target in (("fit640", xy), ("mosaic_fixed_four", .5*xy + tile)):
                result = inspect(target)
                for tag in entry["tags"]:
                    groups[(key, tag)].append((entry, result))
        for anchor in items:
            if anchor["band"] != "tiny" or anchor["label"] != "Burn":
                continue
            width = 640 / 1.5
            anchor_xy = anchor["xy"]
            center = (anchor_xy.min(0) + anchor_xy.max(0)) / 2
            origin = np.clip(center - width / 2, 0, 640 - width)
            for entry in items:
                role = "anchor" if entry is anchor else "others"
                groups[("crop_fixed_1.5", role)].append((entry, inspect((entry["xy"] - origin)*1.5)))
                groups[("crop_reference", role)].append((entry, inspect(entry["xy"])))
    require(len(groups[("crop_fixed_1.5", "anchor")]) == 31 and len(groups[("fit640", "all")]) == 1266,
            "Coverage count")
    return [summarize(k, v) for k, v in sorted(groups.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table(args.output, audit(args.source.resolve()))
