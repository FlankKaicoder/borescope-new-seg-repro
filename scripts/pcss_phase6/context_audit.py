"""Optional context checks. Never derive a new split, tune a threshold or infer AP."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collect import archive_path, require
from identity import CLASSES, GT_PIN, image_fingerprints, load, save, verified_index
from review import place, BG, LIGHT


def check_neighbors(data, identity, out, public):
    index = verified_index(data, identity)
    items = {}
    for r in index:
        key = r["image_id"]
        path = data / r["split"] / (key + r["ext"])
        require(sha256(path.read_bytes()).hexdigest() == r["image_sha256"], "Image hash")
        with Image.open(path) as im:
            items[key] = image_fingerprints(im), path, r["group"]
    train, val = [[r["image_id"] for r in index if r["split"] == s] for s in ("train", "val")]
    # Standardized 32 x 32 gray correlation is just one of the three Exp00 criteria.
    feat = lambda keys: np.stack([items[i][0][2] for i in keys])
    cor = feat(val) @ feat(train).T
    order = np.argsort(-cor, axis=1, kind="stable")
    rows = []
    for j, i in enumerate(val):
        a, b, _ = items[i][0]
        for pos in order[j]:
            t = train[pos]
            u, v, _ = items[t][0]
            dp, dd = (a ^ u).bit_count(), (b ^ v).bit_count()
            if pos == order[j, 0] or cor[j, pos] >= .98:
                rows.append(dict(val=i, train=t, val_group=items[i][2], train_group=items[t][2],
                                 corr=float(cor[j, pos]), phash=dp, dhash=dd, nearest=int(pos == order[j, 0])))
    high = [r for r in rows if r["corr"] >= .98]
    require(not any(r["phash"] <= 6 and r["dhash"] <= 8 for r in high), "Historical leakage criteria")
    rows.sort(key=lambda r: -r["corr"])
    save(out / "cross_context.csv", rows)
    tally = dict(comparisons=int(cor.size), corr_ge_098=len(high), highest=float(cor.max()),
                 images=len({r["val"] for r in high}), groups=len({r["val_group"] for r in high}),
                 phash_and_corr=sum(r["phash"] <= 6 for r in high),
                 dhash_and_corr=sum(r["dhash"] <= 8 for r in high), all_three=0)
    print(tally)
    with (public / "context.json").open("x", encoding="utf8") as f:
        json.dump(tally, f, indent=2)
        f.write("\n")
    chosen = {}
    for r in rows:
        chosen.setdefault(r["val_group"], r)
    font = ImageFont.truetype("arial.ttf", 15)
    for n in range(0, len(chosen), 6):
        page = list(chosen.values())[n:n+6]
        board = Image.new("RGB", (840, 300 * len(page)), BG)
        draw = ImageDraw.Draw(board)
        for j, r in enumerate(page):
            y = j * 300
            caption = f"VAL {r['val']}   |   TRAIN {r['train']}      corr={r['corr']:.4f}   pH={r['phash']}   dH={r['dhash']}"
            draw.text((8, y+3), caption, fill=LIGHT, font=font)
            for k, s in enumerate(("val", "train")):
                with Image.open(items[r[s]][1]) as im:
                    place(board, im, 420*k, y+25, 416, 270)
        board.save(out / f"neighbors_{n//6+1:02d}.jpg", quality=94)


def baseline(gt, quality, out, public):
    require(sha256(gt.read_bytes()).hexdigest() == GT_PIN, "VAL audit identity")
    old = {(r["stem"], r["gt_index"]): r for r in load(gt)}
    rows = [r for r in load(quality / "objects.csv") if r["split"] == "val"]
    for r in rows:
        z = old[r["image_id"], r["ordinal"]]
        require(z["class_name"] == r["cls"] and z["size_bin"] == r["size"], "Baseline join")
        r["error"] = z["error_type"]
        r["zero_at_chosen"] = int(r["error"] == "low_box_iou" and float(z["best_box_iou"]) == 0.)
        r["hit"] = int(z["error_type"] == "TP")
        r["context"] = z["duplicate_context"]
    require(len(old) == len(rows) == 296 and sum(x["hit"] for x in rows) == 123, "Baseline TP")
    summary, effects = [], []
    for label in ("all", *CLASSES, "Burn tiny", "Dent tiny", "corrosion large", "corrosion dense"):
        selected = [r for r in rows if label in ("all", r["cls"], r["cls"]+" "+r["size"])
                    or (label == "corrosion dense" and r["cls"] == "corrosion" and int(r["class_density"]) >= 5)]
        n, tp = len(selected), sum(x["hit"] for x in selected)
        for field in ("image_id", "group"):
            units = defaultdict(list)
            for r in selected:
                units[r[field]].append(r["hit"])
            loo = []
            for key, hits in units.items():
                if n > len(hits):
                    recall = (tp-sum(hits))/(n-len(hits))
                    loo.append(recall)
                    effects.append(dict(population=label, field=field, unit=key, n=len(hits), tp=sum(hits),
                                        remaining_recall=recall, change_pp=100*(recall-tp/n)))
            summary.append(dict(population=label, unit=field, units=len(units), n=n, tp=tp, recall=tp/n,
                                unit_mean=np.mean([np.mean(v) for v in units.values()]),
                                loo_min=min(loo), loo_max=max(loo)))
    save(public / "exp02_recall.csv", summary)
    save(out / "exp02_leave_one_out.csv", effects)
    tables = []
    for label in ("all", *CLASSES, "Burn tiny", "Dent tiny", "corrosion large"):
        pop = [r for r in rows if label in ("all", r["cls"], r["cls"]+" "+r["size"])]
        for feature, fun in (("all", lambda r: "all"), ("historical_context", lambda r: r["context"]),
                             ("cnr_below_025", lambda r: int(float(r["cnr_640"]) < .25)),
                             ("border_within_2", lambda r: int(float(r["border640"]) <= 2))):
            for value in sorted({fun(r) for r in pop}):
                sub = [r for r in pop if fun(r) == value]
                counts = Counter(r["error"] for r in sub)
                tables.append(dict(population=label, feature=feature, value=value, n=len(sub),
                                   groups=len({r["group"] for r in sub}), tp=counts["TP"],
                                   no_same_class=counts["FN_no_same_class_candidate"], wrong_class=counts["wrong_class"],
                                   low_box=counts["low_box_iou"], low_mask=counts["low_mask_iou"],
                                   low_box_with_zero_at_best_mask=sum(x["zero_at_chosen"] for x in sub)))
    save(public / "exp02_errors.csv", tables)
    print("Replayed fixed confidence Exp02.2 VAL recall only, n=296")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("data", "identity", "quality", "gt", "out"):
        p.add_argument(arg, type=archive_path)
    p.add_argument("public", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    baseline(args.gt, args.quality, args.out, args.public)
    check_neighbors(args.data, args.identity, args.out, args.public)
