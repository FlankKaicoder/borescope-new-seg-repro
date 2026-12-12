"""Descriptive image and polygon diagnostics. No predictions are read."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from collect import archive_path, require
from identity import CLASSES, clean_points, load, save, verified_index

cv.setNumThreads(1)
SIZE = (0.0020196759259259256, 0.007364969135802469, 0.029209280303030303)


def read_sample(data, row):
    p = data / row["split"] / row["image_id"]
    im = p.with_suffix(row["ext"]).read_bytes()
    ann = p.with_suffix(".json").read_bytes()
    require(sha256(im).hexdigest() == row["image_sha256"]
            and sha256(ann).hexdigest() == row["json_sha256"], "Input changed")
    rgb = cv.cvtColor(cv.imdecode(np.frombuffer(im, np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
    shapes = json.loads(ann.decode("utf-8-sig"))["shapes"]
    pts = [np.array(clean_points(x["points"])[0]) for x in shapes]
    return rgb, pts, [CLASSES.index(x["label"]) for x in shapes]


def resize(rgb):
    h, w = rgb.shape[:2]
    r = 640 / max(h, w)
    size = (round(w * r), round(h * r))
    return cv.resize(rgb, size, interpolation=cv.INTER_LINEAR), np.array(size) / [w, h]


def field(im):
    # Remove low-luminance components connected to the outer rectangle.
    _, comp = cv.connectedComponents((im <= 12).astype(np.uint8), connectivity=8)
    ids = np.unique(np.r_[comp[0], comp[-1], comp[:, 0], comp[:, -1]])
    return ~np.isin(comp, ids[ids != 0])


def maps(rgb):
    y = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    gradient = cv.magnitude(cv.Sobel(y, cv.CV_32F, 1, 0), cv.Sobel(y, cv.CV_32F, 0, 1)) / 8
    lo = rgb.min(axis=2)
    glint = (lo >= 230) & (rgb.max(axis=2) - lo <= 25) & (y.astype(float) - cv.GaussianBlur(y, (0, 0), 7) >= 12)
    return y, gradient, glint


def masks(frame, contours):
    count = np.zeros(frame.shape[:2], np.uint16)
    results = []
    for pts in contours:
        mask = cv.fillPoly(np.zeros(count.shape, np.uint8), [np.rint(pts).astype(np.int32)], 1)
        count += mask
        results.append(mask)
    return results, count


def dilate(mask, r):
    return cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE, (r*2+1, r*2+1)))


def local(mask, count, maps_, r):
    y, grad, glint = maps_
    a = mask > 0
    ring = (dilate(mask, r) > 0) & (count == 0)
    edge = (dilate(mask, 1) > 0) & (cv.erode(mask, np.ones((3, 3), np.uint8)) == 0)
    x, b = y[a], y[ring]
    require(x.size > 0, "Empty mask")
    mu = abs(float(x.mean() - b.mean())) if b.size else None
    ans = dict(pixels=int(x.size), ring_n=int(b.size), overlap=float((count[a] > 1).mean()),
               dark=float((x <= 12).mean()), bright=float((x >= 245).mean()), glint=float(glint[a].mean()),
               delta_y=mu, cnr=mu / max(1., float(np.sqrt(x.var() + b.var()))) if b.size else None,
               edge_grad=float(grad[edge].mean()) if edge.any() else None,
               ring_grad=float(grad[ring].mean()) if b.size else None)
    # IoU with a 1 px horizontal or vertical translation on an unbounded canvas.
    inter = min(int((mask[1:] & mask[:-1]).sum()), int((mask[:, 1:] & mask[:, :-1]).sum()))
    ans["shift_iou"] = inter / (2*x.size-inter)
    return ans


def score(data, meta, geo):
    rgb, polygons, classes = read_sample(data, meta)
    h, w = rgb.shape[:2]
    scaled, ratios = resize(rgb)
    native, smaller = maps(rgb), maps(scaled)
    y, grad, glint = native
    valid = field(y)
    keep = cv.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    key = dict(split=meta["split"], image_id=meta["image_id"], group=meta["group"], version=meta["version"])
    record = dict(**key, width=w, height=h, n=len(classes), valid_fraction=float(valid.mean()),
                  dark=float((y <= 12).mean()), bright=float((y >= 245).mean()), glint=float(glint.mean()),
                  lap_var=float(cv.Laplacian(y, cv.CV_32F)[keep].var()),
                  focus=float((grad[keep] ** 2).mean()), lap640=float(cv.Laplacian(smaller[0], cv.CV_32F).var()))
    a, counts = masks(rgb, polygons)
    b, sc = masks(scaled, [x * ratios for x in polygons])
    record["union"] = float((counts > 0).mean())
    sub = []
    for j, (pts, c) in enumerate(zip(polygons, classes)):
        item = geo[key["image_id"], j]
        require(int(item["class_id"]) == c, "Class binding")
        q = pts * ratios
        lo, hi = np.min(q, axis=0), np.max(q, axis=0)
        dx, dy = hi - lo
        raw = local(a[j], counts, native, max(1, round(5/ratios[0])))
        resize_q = local(b[j], sc, smaller, 5)
        x = cv.arcLength(q.astype(np.float32), True)
        area = float(item["area"]) * np.prod(ratios)
        size = ("tiny", "small", "medium", "large")[np.searchsorted(SIZE, int(item["mask_pixels"])/(h*w), side="left")]
        row = dict(**key, ordinal=j, cls=CLASSES[c], size=size, class_density=classes.count(c),
                   vertices=len(pts), area640=area, short640=min(dx, dy), aspect=max(dx, dy)/min(dx, dy),
                   fill=area/(dx*dy), avg_segment640=x/len(pts), effective_width640=2*area/x,
                   border640=min(lo[0], lo[1], scaled.shape[1]-hi[0], scaled.shape[0]-hi[1]),
                   off_field=float((~valid[a[j] > 0]).mean()), **raw,
                   **{k + "_640": v for k, v in resize_q.items()})
        sub.append(row)
    return record, sub


def quantile(values, p=.5):
    return float(np.quantile([x for x in values if x is not None], p))


def stats(public, images, objects):
    img, obj, details = [], [], []
    for s in ["train", "val"]:
        rows = [r for r in images if r["split"] == s]
        for name in ("valid_fraction", "dark", "bright", "glint", "lap_var", "focus", "lap640", "union"):
            img.append(dict(split=s, metric=name, n=len(rows),
                            **{f"p{p}": quantile([r[name] for r in rows], p/100) for p in (10, 25, 50, 75, 90)}))
        for cls in ["all", *CLASSES, "Burn tiny", "Dent tiny", "corrosion tiny", "corrosion large", "corrosion dense"]:
            section = [r for r in objects if r["split"] == s and (cls in ("all", r["cls"], r["cls"]+" "+r["size"])
                       or (cls == "corrosion dense" and r["cls"] == "corrosion" and r["class_density"] >= 5))]
            if not section:
                continue
            val = lambda k: [x[k] for x in section]
            key = dict(split=s, population=cls, n=len(section), images=len(set(val("image_id"))),
                       groups=len(set(val("group"))))
            obj.append(dict(**key, border2=sum(int(x <= 2) for x in val("border640")),
                            clipped_dark=sum(int(x >= .1) for x in val("dark_640")),
                            clipped_bright=sum(int(x >= .1) for x in val("bright_640")),
                            glint1=sum(int(x >= .01) for x in val("glint_640")),
                            off_field10=sum(int(x >= .1) for x in val("off_field")),
                            missing_ring640=sum(int(x == 0) for x in val("ring_n_640")), overlap10=sum(int(x >= .1) for x in val("overlap")),
                            shift_lt50=sum(int(x < .5) for x in val("shift_iou_640")),
                            cnr_lt025=sum(int(x is not None and x < .25) for x in val("cnr_640")),
                            weak_edge=sum(int(x["edge_grad_640"] < x["ring_grad_640"]) for x in section
                                          if x["ring_grad_640"] is not None)))
            for k in ("vertices", "avg_segment640", "effective_width640", "short640", "fill", "delta_y", "delta_y_640",
                      "cnr", "cnr_640", "edge_grad", "edge_grad_640", "ring_grad_640", "shift_iou", "shift_iou_640"):
                v = [x for x in val(k) if x is not None]
                if v:
                    details.append(dict(**key, metric=k, valid_n=len(v), p10=quantile(v, .1), median=quantile(v),
                                        p90=quantile(v, .9)))
    save(public / "frames.csv", img)
    save(public / "screening.csv", obj)
    save(public / "polygon_summary.csv", details)


def run(data, identity, out, public):
    images, objects = [], []
    geo = {(r["image_id"], int(r["polygon_ordinal"])): r for r in load(identity / "geometry.csv")}
    for j, meta in enumerate(verified_index(data, identity), 1):
        image, sub = score(data, meta, geo)
        images.append(image)
        objects.extend(sub)
        if j % 100 == 0:
            print(f"Processed {j} frames", flush=True)
    require(len(images) == 822 and len(objects) == len(geo) == 1562, "Population")
    print("No uncontaminated ring at one or both resolutions", sum(not (x["ring_n"] and x["ring_n_640"]) for x in objects))
    out.mkdir(parents=True, exist_ok=False)
    public.mkdir(parents=True, exist_ok=True)
    save(out / "images.csv", images)
    save(out / "objects.csv", objects)
    stats(public, images, objects)
    print(f"Verified {len(images)} frames and {len(objects)} polygons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=archive_path)
    parser.add_argument("identity", type=archive_path)
    parser.add_argument("out", type=archive_path)
    parser.add_argument("public", type=Path)
    run(**vars(parser.parse_args()))
