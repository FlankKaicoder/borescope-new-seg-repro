"""Bind the isolated manifests to raw JSON, frozen labels and historical proxy groups."""
import csv
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from collect import ROOT, TRAIN, VAL, archive_path, members, require

sys.path.insert(0, str(ROOT))
from tools.dataset.audit_dataset import (UnionFind, image_fingerprints, PHASH_DISTANCE,
                                         DHASH_DISTANCE, CORRELATION_MIN)
from tools.dataset.build_dataset_v1 import CLASSES, clean_points, polygon_area

GT_PIN = "3e69096ebfbd1383621480037d1ce2ed059d5db801525e5b9465f1ce8292abf1"


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verified_index(data, identity):
    """Recheck split-only membership before reading any archived sample."""
    rows = load(identity / "images.csv")
    pins = members([(data / (s + ".json")).read_bytes() for s in ("train", "val")])
    for r, (s, i, _, ih, lh, ah, g, ext) in zip(rows, pins, strict=True):
        require((r["split"], r["image_id"], r["ext"], r["image_sha256"], r["label_sha256"])
                == (s, i, ext, ih, lh) and (not g or g == r["group"])
                and (not ah or ah == r["json_sha256"]), "Private table identity")
        for suffix in (ext, ".json", ".txt"):
            path = data / s / (i + suffix)
            require(path.resolve(strict=True) == path, "Non-canonical member")
    return rows


def run(data, gt, out, public):
    require((data / "verified").read_text() == "822\n", "Collection incomplete")
    rows = members([(data / (s + ".json")).read_bytes() for s in ("train", "val")])
    require(sha256(gt.read_bytes()).hexdigest() == GT_PIN, "Exp02.2 identity")
    reference = {(r["stem"], int(r["gt_index"])): r for r in load(gt)}
    require(len(reference) == 296, "VAL references")
    geometry, verified, fingerprints, groups, labels = [], [], {}, {}, defaultdict(list)
    removed = 0
    for s, i, (w, h), ih, lh, ah, g, ext in rows:
        path = data / s / i
        for suffix in (ext, ".json", ".txt"):
            member = path.with_suffix(suffix)
            require(member.resolve(strict=True) == member, "Unexpected archive link")
        body = path.with_suffix(".json").read_bytes()
        ann_hash = sha256(body).hexdigest()
        label = path.with_suffix(".txt").read_bytes()
        require((not ah or ann_hash == ah) and sha256(label).hexdigest() == lh
                and sha256(path.with_suffix(ext).read_bytes()).hexdigest() == ih, "Input hash")
        doc = json.loads(body.decode("utf-8-sig"))
        with Image.open(path.with_suffix(ext)) as image:
            require(image.size == (w, h) == (doc["imageWidth"], doc["imageHeight"]), "Dimensions")
            fingerprints[i] = image_fingerprints(image)
        lines = label.decode().splitlines()
        require(len(lines) == len(doc["shapes"]) > 0, "Instance count")
        for j, (line, shape) in enumerate(zip(lines, doc["shapes"])):
            c = CLASSES.index(shape["label"])
            pts, dropped = clean_points(shape["points"])
            removed += dropped
            require(shape["shape_type"] == "polygon" and len(pts) >= 3, "Shape")
            expected = " ".join(f"{v:.10f}" for x, y in pts for v in (x / w, y / h))
            require(line == f"{c} {expected}", f"JSON conversion {s} {i} {j}")
            xy = np.array(line.split()[1:], dtype=np.float64).reshape(-1, 2)
            pixels = xy * [w, h]
            b = np.ptp(pixels, axis=0)
            z = np.rint(xy.astype(np.float32) * np.asarray([w-1, h-1])).astype(np.int32)
            n = int(cv2.fillPoly(np.zeros((h, w), np.uint8), [z], 1).sum())
            if s == "val":
                ref = reference[i, j]
                require(c == int(ref["class_id"]) and abs(float(ref["relative_mask_area"]) - n/(w*h)) < 1e-12,
                        "Historical VAL raster")
                g = ref["near_duplicate_group_id"] or "singleton_" + i
            labels[i].append(c)
            require(groups.setdefault(i, g) == g, "Group identity")
            geometry.append(dict(image_id=i, split=s, polygon_ordinal=j, class_id=c, width=w, height=h,
                                 area=polygon_area(pixels.tolist()), bbox_width=b[0], bbox_height=b[1],
                                 group=g, mask_pixels=n))
        verified.append(dict(split=s, image_id=i, ext=ext, group=g, image_sha256=ih, label_sha256=lh,
                             json_sha256=ann_hash, version=doc.get("version", ""), instances=len(lines)))
    uf, edges = UnionFind(groups), []
    ids = list(groups)
    for k, a in enumerate(ids):
        p, d, f = fingerprints[a]
        for b in ids[:k]:
            u, v, z = fingerprints[b]
            dp, dd = (p ^ u).bit_count(), (d ^ v).bit_count()
            if dp <= PHASH_DISTANCE and dd <= DHASH_DISTANCE and float(f @ z) >= CORRELATION_MIN:
                uf.union(a, b)
                edges.append(dict(image_a=a, image_b=b, phash=dp, dhash=dd, corr=float(f @ z)))
    hist = defaultdict(list)
    for i, g in groups.items():
        hist[g].append(i)
    require({tuple(sorted(x)) for x in hist.values()} == {tuple(x) for x in uf.groups(1)}, "Group replay")
    report = dict(train_manifest=TRAIN, val_manifest=VAL, exp02_2_val=GT_PIN, removed_points=removed,
                  near_edges=len(edges), reconstructed_groups_equal=True, cross_split_groups=0,
                  duplicate_image_hashes=0, json_to_label_mismatches=0)
    seen = set()
    for s, counts in (("train", [287, 95, 128, 184, 45, 27, 500]), ("val", [81, 24, 37, 32, 10, 3, 109])):
        items = [r for r in verified if r["split"] == s]
        pop = {r["group"] for r in items}
        require(not seen & pop, "Group leakage")
        seen.update(pop)
        require([sum(labels[r["image_id"]].count(c) for r in items) for c in range(7)] == counts, s)
        near = [hist[g] for g in pop if len(hist[g]) > 1]
        diff = [x for x in near if len({tuple(sorted(set(labels[i]))) for i in x}) > 1]
        sig = [x for x in near if len({tuple(sorted(labels[i])) for i in x}) > 1]
        report[s] = dict(images=len(items), instances=sum(counts), group_count=len(pop),
                         near_groups=len(near), near_images=sum(map(len, near)), different_classes=len(diff),
                         different_classes_images=sum(map(len, diff)), count_only=len(sig)-len(diff),
                         versions=dict(Counter(r["version"] for r in items)))
    print(json.dumps(report, indent=2))
    out.mkdir(parents=True, exist_ok=False)
    public.mkdir(parents=True, exist_ok=True)
    save(out / "images.csv", verified)
    save(out / "edges.csv", edges)
    save(out / "geometry.csv", geometry)
    with (public / "identity.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    data, gt, out, public = sys.argv[1:]
    run(archive_path(data), Path(gt), archive_path(out), Path(public))
