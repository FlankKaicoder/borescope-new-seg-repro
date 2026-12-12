"""Private visual review pack, deterministic and independent of prediction quality."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from html import escape
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collect import archive_path, require
from identity import CLASSES, load, save, verified_index
from quality import read_sample, resize

COLORS = ["#ff8e4f", "#fee045", "#12edf0", "#7cf683", "#ff71bb", "#e3a1ff", "#41c6ff"]
BG = "#101821"
LIGHT = "#e8eff4"


def fit(im, size, zoom=False):
    r = min(a/b for a, b in zip(size, im.size))
    return im.resize(tuple(round(a*r) for a in im.size),
                     Image.Resampling.NEAREST if zoom and r > 1 else Image.Resampling.LANCZOS)


def place(canvas, im, left, top, w, h, zoom=False):
    img = fit(im, (w, h), zoom)
    canvas.paste(img, (left+(w-img.width)//2, top+(h-img.height)//2))


def mark(im, polys, classes, chosen=None):
    layer = im.copy()
    d = ImageDraw.Draw(layer)
    for k, (pts, c) in enumerate(zip(polys, classes)):
        trace = [tuple(p) for p in pts]
        color = COLORS[c] if k == chosen or chosen is None else "#d2d6da"
        d.line(trace + trace[:1], fill=color, width=2 if chosen == k else 1)
        xy = (max(12, min(im.width-20, min(p[0] for p in trace))),
              max(12, min(im.height-20, min(p[1] for p in trace)-10)))
        d.text(xy, str(k), fill=color, font=FONT, stroke_width=2, stroke_fill=BG, anchor="mm")
    return layer


def roi(im, pts):
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    center = (hi+lo)/2
    rad = np.maximum((hi-lo)*.75, 20.)
    rad = np.maximum(rad, max(rad)/2)
    box = [*np.maximum(center-rad, 0), *np.minimum(center+rad, im.size)]
    return im.crop(tuple(round(n) for n in box))


def run(data, identity, quality, out, public):
    out.mkdir(parents=True, exist_ok=False)
    (out / "groups").mkdir()
    (out / "cases").mkdir()
    meta = {r["image_id"]: r for r in verified_index(data, identity)}
    frames = {r["image_id"]: r for r in load(quality / "images.csv")}
    objects = load(quality / "objects.csv")
    populations, labels = defaultdict(list), defaultdict(list)
    for i, x in meta.items():
        populations[x["group"]].append(i)
    for x in objects:
        labels[x["image_id"]].append(x["cls"])
    require(len(objects) == 1562 and len(frames) == len(meta) == 822, "Missing data")

    @lru_cache(maxsize=24)
    def sample(i):
        rgb, pts, classes = read_sample(data, meta[i])
        scaled, ratio = resize(rgb)
        return Image.fromarray(rgb), pts, classes, Image.fromarray(scaled), ratio

    groups, issues = {}, []
    for g, ids in populations.items():
        if len(ids) == 1:
            continue
        flag = ("class_set" if len({tuple(sorted(set(labels[i]))) for i in ids}) > 1 else
                "count" if len({tuple(sorted(labels[i])) for i in ids}) > 1 else "same")
        groups[g] = flag
        for i in ids:
            issues.append(dict(group=g, split=meta[i]["split"], image_id=i, version=meta[i]["version"],
                               flag=flag, signature=" + ".join(labels[i]), same_site="", category_rule="",
                               missing_instance="", boundary="", evidence="", adjudicator=""))
        if flag == "same":
            continue
        board = Image.new("RGB", (984, 342*len(ids)), BG)
        draw = ImageDraw.Draw(board)
        for j, i in enumerate(ids):
            im, pts, cls, _, _ = sample(i)
            y = j*342
            caption = f"{g}    {meta[i]['split']}  #{i}    v{meta[i]['version']}    {flag}    "
            caption += "   ".join(f"{k} {CLASSES[c]}" for k,c in enumerate(cls))
            draw.text((9, y+4), caption, fill=LIGHT, font=FONT)
            place(board, im, 4, y+28, 482, 304)
            place(board, mark(im, pts, cls), 496, y+28, 482, 304)
        board.save(out / "groups" / (g + ".jpg"), quality=94, subsampling=0)
    save(out / "group_review.csv", issues)
    train = [r for r in objects if r["split"] == "train" and r["cls"] == "Burn"]
    p10 = float(np.quantile([float(r["area640"]) for r in train], .1))
    queue, cards = [], []
    choice = defaultdict(list)
    for x in objects:
        i, g, c, k = x["image_id"], x["group"], x["cls"], int(x["ordinal"])
        level = groups.get(g, "single")
        tags = []
        if level in ("class_set", "count"):
            tags.append(level)
        if c == "Burn" and (float(x["area640"]) < p10 or x["size"] == "tiny"):
            tags.append("micro_burn")
        if c == "corrosion" and int(x["class_density"]) >= 5:
            tags.append("dense")
        if c == "corrosion" and x["size"] == "large":
            tags.append("diffuse_screen")
        if c == "Crack" and (float(x["fill"]) < .15 or float(x["effective_width640"]) < 4):
            tags.append("thin_crack")
        if c == "Tip curl" and x["split"] == "val":
            tags.append("rare")
        if float(x["overlap"]) >= .1 or float(x["off_field"]) >= .1:
            tags.append("overlap_or_dark_margin")
        if float(x["border640"]) <= 2:
            tags.append("border")
        if float(x["bright_640"]) >= .1 or float(x["dark_640"]) >= .1 or float(x["glint_640"]) >= .01:
            tags.append("exposure")
        if not x["cnr_640"] or float(x["cnr_640"]) < .25:
            tags.append("contrast")
        primary = bool(set(tags) & {"class_set", "count", "micro_burn", "dense", "thin_crack",
                                    "rare", "diffuse_screen", "overlap_or_dark_margin"})
        case = f"{x['split']}_{i}_{k}"
        path = "cases/" + case + ".jpg"
        # All flagged cases get full evidence. Keep an unfiltered index for context.
        queue.append(dict(case=case, split=x["split"], image_id=i, ordinal=k, group=g, cls=c,
                          size=x["size"], status="review" if primary else ("screen" if tags else "context"),
                          tags="|".join(tags), panel=path if tags else "", same_site="", class_rule="",
                          split_or_merge="", missed_region="", boundary="", verdict="", reviewer="", note=""))
        if not tags:
            continue
        for tag in tags:
            choice[tag].append(case)
        im, pts, cls, small, ratio = sample(i)
        board = Image.new("RGB", (1220, 826), BG)
        draw = ImageDraw.Draw(board)
        text = f"{case}     {g}     {c}     {x['size']}     {float(x['area640']):.1f} px2 @640     " + " / ".join(tags)
        draw.text((12, 9), text, fill=LIGHT, font=FONT)
        place(board, im, 6, 40, 600, 400)
        place(board, mark(im, pts, cls, k), 614, 40, 600, 400)
        views = [(im, pts[k]), (mark(im, pts, cls, k), pts[k]), (small, pts[k]*ratio)]
        for j, ((src, poly), name) in enumerate(zip(views, ("Source crop", "Source + polygon", "640 input crop"))):
            crop = roi(src, poly)
            draw.text((10+j*406, 451), f"{name}    {crop.width} x {crop.height}", fill=LIGHT, font=FONT)
            place(board, crop, 6+j*406, 480, 398, 336, True)
        board.save(out / path, quality=94, subsampling=0)
        cards.append(case)
        if len(cards) % 100 == 0:
            print(f"{len(cards)} panels", flush=True)

    save(out / "expert_queue.csv", queue)
    summary = []
    for split in ("train", "val"):
        for tag in ["any", "review", "screen", "context", *sorted(choice)]:
            selected = [q for q in queue if q["split"] == split and
                        (tag == q["status"] or (tag == "any" and q["tags"]) or tag in q["tags"].split("|"))]
            summary.append(dict(split=split, tag=tag, instances=len(selected),
                                images=len({r["image_id"] for r in selected}), groups=len({r["group"] for r in selected})))
    save(public / "review_counts.csv", summary)
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    table = []
    for q in sorted(queue, key=lambda r: ({"review": 0, "screen": 1, "context": 2}[r["status"]],
                                           r["group"], int(r["image_id"]), r["ordinal"])):
        case, g, i = q["case"], q["group"], q["image_id"]
        link = os.path.relpath(data / q["split"] / (i + meta[i]["ext"]), out).replace("\\", "/")
        anchor = lambda path, name: f'<a target="_blank" href="{escape(path)}">{escape(name)}</a>'
        cells = [anchor(q["panel"], case) if q["panel"] else case, q["cls"], q["size"],
                 anchor("groups/" + g + ".jpg", g) if groups.get(g) in ("class_set", "count") else g,
                 q["tags"].replace("|", " · "), anchor(link, "原图")]
        table.append(f'<tr data-level="{q["status"]}"><td>' + "</td><td>".join(cells) + "</td></tr>")
    (out / "index.html").write_text(template.replace("<!--DATA-->", "\n".join(table)), encoding="utf8")
    print(f"{len(cards)} cases, {len(groups)} near groups, {Counter(groups.values())}, Burn P10 {p10}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "identity", "quality", "out"):
        p.add_argument(key, type=archive_path)
    p.add_argument("public", type=Path)
    args = p.parse_args()
    FONT = ImageFont.truetype("arial.ttf", 16)
    run(**vars(args))
