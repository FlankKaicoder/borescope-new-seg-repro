"""Offline Phase 6B B03 review station. Read pinned Phase 6A training/validation copies only."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import sys

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "pcss_phase6"))
from collect import members, require  # noqa: E402

SEAL = "d27e0757efa64d2448e82509228c699665c6b3e29a4e405330d1b2f804fe82f5"
CLASSES = ["Burn", "Crack", "Dent", "Material missing", "Tears", "Tip curl", "corrosion"]
SEED = "6B-B03-20261214"


def rank(value):
    return sha256((SEED + "/" + value).encode()).hexdigest()


class Archive:
    def __init__(self, source):
        self.root = Path(source).absolute()
        require(self.root == self.root.resolve(strict=True), "Use the canonical archive")
        inventory = (self.root / "SHA256SUMS").read_bytes()
        require(sha256(inventory).hexdigest() == SEAL, "Phase 6A archive identity mismatch")
        self.hashes = {s[66:]: s[:64] for s in inventory.decode("utf-8-sig").splitlines()}
        self.verified = set()

    def get(self, name, expected=None):
        p = self.root / name
        require(name in self.hashes and p.is_relative_to(self.root)
                and p.resolve(strict=True) == p and p.is_file(), "Unknown source")
        body = p.read_bytes()
        require(sha256(body).hexdigest() == self.hashes[name]
                and (expected is None or self.hashes[name] == expected), "Input hash mismatch")
        self.verified.add(name)
        return body

    def image(self, name, expected=None, dimensions=None):
        with Image.open(io.BytesIO(self.get(name, expected))) as im:
            im.load()
            require(dimensions is None or tuple(dimensions) == im.size, "Image dimensions differ")
        return (self.root / name).as_uri()

    def rows(self, name):
        return list(csv.DictReader(io.StringIO(self.get(name).decode("utf-8-sig"))))


def assemble(a):
    manifest = members([a.get("inputs04/" + s + ".json") for s in ("train", "val")])
    meta = {(r["split"], r["image_id"]): r for r in a.rows("quality/images.csv")}
    queue = {r["case"]: r for r in a.rows("review/expert_queue.csv")}
    pairs = {r["polygon_id"]: r for r in a.rows("coverage/analysis-r3/train_geometry_exposures.csv")}
    reasons = {r["polygon"]: r for r in a.rows("coverage/review/review.csv") if r["page"].startswith("flags_")}
    require((len(meta), len(queue), len(pairs), len(reasons)) == (822, 1562, 1266, 49), "Queue size")
    near = {r["group"]: r["flag"] for r in a.rows("review/group_review.csv")}
    boards = {g: a.image(f"review/groups/{g}.jpg") for g, v in near.items() if v != "same"}
    frames = {}
    for split, i, dim, h, lh, _, group, ext in manifest:
        m = meta[split, i]
        group = group or m["group"]
        require(group == m["group"] and list(map(int, dim)) == [int(m["width"]), int(m["height"])], "Frame")
        key = split + "_" + i
        stem = "inputs04/" + split + "/" + i
        photo = a.image(stem + ext, h, dim)
        labels = a.get(stem + ".txt", lh).decode().splitlines()
        require(len(labels) == int(m["n"]) > 0, "GT support")
        rois = []
        for ordinal, line in enumerate(labels):
            k = f"{key}_{ordinal}"
            q = queue[k]
            cls, *points = line.split()
            require(q["split"] == split and q["image_id"] == i and q["ordinal"] == str(ordinal)
                    and q["group"] == group and q["cls"] == CLASSES[int(cls)]
                    and not q["verdict"] and len(points) >= 6 and len(points) % 2 == 0
                    and all(math.isfinite(float(t)) and 0 <= float(t) <= 1 for t in points), "ROI binding")
            panel = ""
            if q["panel"]:
                require(q["panel"] == f"cases/{k}.jpg", "Panel")
                panel = a.image("review/" + q["panel"])
            pair, reason, pair_state = "", "", ""
            if split == "train":
                pid = f"{i}_{ordinal:03d}"
                r = pairs[pid]
                require(r["class_name"] == q["cls"] and r["group"] == group
                        and int(r["ordinal"]) == ordinal and r["image_id"] == i, "Pair binding")
                if r["trusted"] == "True":
                    pair_state = "shown" if r["view"] else "unused"
                if r["view"]:
                    require(re.fullmatch(r"P[0-9]{4}\.jpg", r["view"]) and int(r["exposure42"]) > 0, "Pair")
                    risk = reasons.get(pid)
                    if risk:
                        require(risk["view"] == r["view"], "Risk key")
                        reason = risk["reason"]
                    pair = a.image("coverage/pairs-r2/" + r["view"], risk["panel_sha256"] if risk else None)
            rois.append(dict(id=k, label=q["cls"], size=q["size"], tags=q["tags"].split("|") if q["tags"] else [],
                             level=q["status"], points=" ".join(points), panel=panel, pair=pair,
                             risk=reason, pairState=pair_state))
        frames[key] = dict(id=key, split=split, group=group, photo=photo, width=dim[0], height=dim[1],
                           board=boards.get(group, ""), rois=rois, cross=[], queues=[])
    for r in a.rows("context/cross_context.csv"):
        if float(r["corr"]) >= .98:
            x, y = "train_" + r["train"], "val_" + r["val"]
            require(frames[x]["group"] == r["train_group"] and frames[y]["group"] == r["val_group"], "Cross pair")
            frames[x]["cross"].append(y)
            frames[y]["cross"].append(x)
    all_rois = [r for f in frames.values() for r in f["rois"]]
    counts = (len(all_rois), len(near), len(boards), sum(bool(r["panel"]) for r in all_rois),
              sum(bool(r["pair"]) for r in all_rois), sum(bool(r["risk"]) for r in all_rois),
              sum(len(f["cross"]) for f in frames.values()))
    require(counts == (1562, 54, 22, 1147, 497, 49, 14), "History totals")
    return frames


def stratify(frames):
    """Cover each available class before cycling, never reuse a proxy group for controls."""
    flagged_groups = set()
    for f in frames.values():
        qs, rois = f["queues"], f["rois"]
        if any(r["level"] == "review" for r in rois):
            qs.append("priority")
        if f["board"]:
            qs.append("dispute")
        if f["cross"]:
            qs.append("source")
        if any(r["risk"] for r in rois):
            qs.append("pair")
        if any(r["pairState"] == "unused" for r in rois):
            qs.append("unused")
        if qs or any(r["level"] != "context" for r in rois):
            flagged_groups.add(f["group"])
    for split, quota in (("train", 20), ("val", 10)):
        pool = [f for f in frames.values() if f["group"] not in flagged_groups and f["split"] == split]
        reserved = set()
        order = sorted(CLASSES, key=lambda c: sum(any(r["label"] == c for r in f["rois"]) for f in pool))
        while len(reserved) < quota:
            before = len(reserved)
            for c in order:
                eligible = [f for f in pool if f["group"] not in reserved and any(r["label"] == c for r in f["rois"])]
                if eligible and len(reserved) < quota:
                    f = min(eligible, key=lambda x: rank(c + "/" + x["id"]))
                    f["queues"].append("control")
                    reserved.add(f["group"])
            if len(reserved) == before:
                break
        for f in frames.values():
            if f["split"] != split:
                continue
            if any(k in f["queues"] for k in ("dispute", "control", "source")) or any(
                    "micro_burn" in r["tags"] for r in f["rois"]):
                f["queues"].append("first")
        for tag in ("dense", "diffuse_screen", "thin_crack"):
            candidates = sorted((f for f in frames.values() if f["split"] == split and any(
                tag in r["tags"] and (tag == "thin_crack" or r["label"] == "corrosion") for r in f["rois"])),
                                key=lambda f: rank(tag + f["id"]))
            seen = set()
            for f in candidates:
                if f["group"] not in seen and len(seen) < 4:
                    seen.add(f["group"])
                    if "first" not in f["queues"]:
                        f["queues"].append("first")
    return sorted(frames.values(), key=lambda f: rank(f["id"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    a = Archive(args.archive)
    rows = stratify(assemble(a))
    root = args.out.resolve()
    require(not root.is_relative_to(a.root) and not root.is_relative_to(HERE.parents[2]), "Separate private output")
    root.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (HERE / "station.html").read_text(encoding="utf-8").replace("/*CASES*/[]", raw).replace("/*PIN*/", SEAL)
    require(raw in html and SEAL in html, "Template")
    with (root / "index.html").open("x", encoding="utf8", newline="\n") as output:
        output.write(html)
    print("Read-only inputs verified:", len(a.verified), "images:", len(rows))
    for s in ("train", "val"):
        print(s, Counter(q for f in rows if f["split"] == s for q in f["queues"]))
    print("Offline HTML bytes:", len(html.encode()))


if __name__ == "__main__":
    main()
