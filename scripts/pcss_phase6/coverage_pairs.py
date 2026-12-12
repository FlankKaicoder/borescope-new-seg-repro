"""Stream TRAIN-only geometry and private A/N diagnostics via read-only SSH.

Run locally with a pinned host configured in OpenSSH. No server-side files are
created. A lossless source is never replaced by the private review thumbnails.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

CONFIG = "1d90672b5ae86d2d2c6a64bf7326bdfefe35ae473b86c6ef579ee66f67b9b763"
TRAIN = "289848daad87bbb8601251a88305d58dd48f41963f7d6adff0c4777603b14c4e"
CATALOGUE = "fe6a36601c6c8d90cfddfc19ab58335552c18653b66f3535e84c97b4c222dc22"
ANCHOR = "fe8abca2add95db5280dec677c23f9dda0fa267f4ebbf1b3a62479bff1e72d66"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path, expected):
    p = Path(path)
    require(p.is_absolute() and not {"test", "val", ".."}.intersection(s.lower() for s in p.parts)
            and p.resolve(strict=True) == p and p.is_file(), "Unexpected path in pinned TRAIN inputs")
    data = p.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "TRAIN input hash differs")
    return data


def local_diagnostic(images, points, neighbors):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    w, h = images["a"].size
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2
    half = max(48, int(np.ceil(np.max(hi - lo) * 1.3)))
    bounds = tuple(np.r_[np.maximum(0, center.astype(int) - half),
                         np.minimum([w, h], center.astype(int) + half)].tolist())
    tiles = {k: v.crop(bounds) for k, v in images.items()}
    a, n = tiles["a"].convert("RGB"), tiles["n"].convert("RGB")

    def mask(polys):
        out = Image.new("L", a.size)
        for p in polys:
            xy = np.rint(np.asarray(p) - bounds[:2]).astype(int)
            ImageDraw.Draw(out).polygon(list(map(tuple, xy.tolist())), fill=255)
        return out

    gt = mask([points])
    other = mask(neighbors)
    valid = np.ones((a.height, a.width), bool)
    for key in ("source_valid_mask", "n_valid_mask"):
        v = np.asarray(tiles[key])
        require(v.ndim == 2 and np.isin(v, [0, 1, 255]).all(), "Invalid support map")
        valid &= v > 0
    fg = (np.asarray(gt) > 0) & valid & (np.asarray(other) == 0)
    outer = mask([points] + neighbors).filter(ImageFilter.MaxFilter(7))
    bg = valid & (np.asarray(outer) == 0)
    diff = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(n, dtype=np.int16)).mean(axis=2)
    stats = dict(fg_n=int(fg.sum()), bg_n=int(bg.sum()),
                 fg_mae=float(diff[fg].mean()) if fg.any() else None,
                 bg_mae=float(diff[bg].mean()) if bg.any() else None,
                 valid_gt=float(valid[np.asarray(gt) > 0].mean()))
    # Translation screen only. Fixed central comparison pixels must be valid
    # under every tested offset, outside the GT and its guard band.
    safe = np.asarray(Image.fromarray(bg.astype(np.uint8)).filter(ImageFilter.MinFilter(5))) > 0
    safe[:2, :] = safe[-2:, :] = safe[:, :2] = safe[:, -2:] = False
    y, x = np.where(safe)
    stride = max(1, (len(y) + 29999) // 30000)
    y, x = y[::stride], x[::stride]
    stats.update(n_shift=int(len(y)), dx=None, dy=None, bg_sd=None, mae_zero=None, mae_best=None)
    if len(y) >= 1024:
        va = np.asarray(a.convert("L"), dtype=np.int16)[y, x]
        vn = np.asarray(n.convert("L"), dtype=np.int16)
        zero = np.abs(va - vn[y, x]).mean()
        cost, _, dx, dy = min((np.abs(va - vn[y + j, x + i]).mean(), i*i + j*j, i, j)
                              for i in range(-2, 3) for j in range(-2, 3))
        stats.update(dx=dx, dy=dy, bg_sd=float(va.std()), mae_zero=float(zero), mae_best=float(cost))

    overlay = a.copy()
    path = [tuple(row) for row in (points - bounds[:2]).tolist()]
    ImageDraw.Draw(overlay).line(path + path[:1], fill=(62, 255, 212), width=max(1, a.width // 200))
    delta = Image.fromarray(np.clip(diff * 4, 0, 255).astype(np.uint8))
    panel = Image.new("RGB", (4 * 208, 208), (28, 34, 40))
    for i, view in enumerate([a, overlay, n, delta]):
        gain = 204 / max(view.size)
        resized = view.resize(tuple(max(1, round(d * gain)) for d in view.size), Image.Resampling.LANCZOS)
        panel.paste(resized, (i*208 + (208 - resized.width)//2, (208 - resized.height)//2))
    raw = io.BytesIO()
    panel.save(raw, "JPEG", quality=92, subsampling=0)
    return stats, base64.b64encode(raw.getvalue()).decode("ascii")


def worker(config_path, anchor_bytes):
    import numpy as np
    from PIL import Image

    require(hashlib.sha256(anchor_bytes).hexdigest() == ANCHOR, "Anchor identity differs")
    anchors = {row["polygon_id"]: row for row in csv.DictReader(io.StringIO(anchor_bytes.decode("utf-8-sig")))}
    cfg = json.loads(read(config_path, CONFIG))
    native = json.loads(read(cfg["native_identity"], TRAIN))
    catalog = json.loads(read(cfg["manifest"], CATALOGUE))
    sources = native["sources"]
    pairs = {r["polygon_id"]: r for r in catalog["records"]}
    require(len(sources) == 668 and len(pairs) == 521 and set(pairs) == set(anchors)
            and catalog["native_train_identity_sha256"] == TRAIN
            and all(r["split"] == "train" for r in sources + list(pairs.values())), "Unexpected TRAIN scope")
    root = Path(cfg["release"]) / "dataset"
    for src in sources:
        for ordinal, lab in enumerate(src["native_labels"]):
            key = lab["polygon_id"]
            pts = np.array(lab["coordinates"], dtype=float)
            xy = pts.max(0) - pts.min(0)
            area = abs(np.linalg.det(np.stack([pts, np.roll(pts, 1, axis=0)], axis=1)).sum()) / 2
            require(area > 0 and xy.min() > 0, "Degenerate polygon")
            result = dict(polygon_id=key, image_id=src["source_id"], group=src["group_id"],
                          ordinal=ordinal, class_id=lab["class_id"], aspect=float(xy.max()/xy.min()),
                          fill=float(area/xy.prod()), vertices=len(pts), image_density=len(src["native_labels"]),
                          area_src=float(area), trusted=key in pairs)
            if key in pairs:
                r, entry = pairs[key], anchors[key]
                require(r["source_id"] == src["source_id"] == entry["source_id"]
                        and r["group_id"] == src["group_id"] == entry["group_id"]
                        and r["native_label_ordinal"] == ordinal and lab["class_id"] == r["class_id"] == int(entry["class_id"])
                        and lab["native_label_line"] == r["native_label_line"]
                        and r["source_coordinates"] == lab["coordinates"] == r["n_coordinates"]
                        and r["asset_type"] == "ALIGNED" and r["mapping_verified"] and r["support_complete"]
                        and r["source_to_n"] == np.eye(3).tolist() and r["a_sha256"] == src["a_sha256"]
                        and r["annotation_sha256"] == src["annotation_sha256"]
                        and r["source_size"] == r["n_size"] == src["source_size"], "Pair linkage differs")
                result.update(repair=r["repair_version"], evidence=r["evidence_tier"], n_sha256=r["n_sha256"])
                if int(entry["aux_exposures"]) > 0:
                    rel = Path(src["native_image_relative"])
                    require(len(rel.parts) == 3 and rel.parts[:2] == ("images", "base"), "Unlisted TRAIN path")
                    images = {}
                    for name in ("a", "n", "source_valid_mask", "n_valid_mask"):
                        expected = r[name + "_sha256"]
                        path = root / rel if name == "a" else Path(cfg["runtime_assets"][expected])
                        image = Image.open(io.BytesIO(read(path, expected)))
                        require(list(image.size) == src["source_size"], "Size mismatch")
                        images[name] = image
                    neighbors = [v["coordinates"] for v in src["native_labels"] if v["polygon_id"] != key]
                    metrics, panel = local_diagnostic(images, pts, neighbors)
                    result.update(**metrics, panel=panel)
            print(json.dumps(result, allow_nan=False), flush=True)


def main():
    import shlex
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "python", "config", "private"):
        cli.add_argument(key)
    cli.add_argument("--host-key-alias")
    args = cli.parse_args()
    out = Path(args.private)
    require(not out.resolve().is_relative_to(Path(__file__).resolve().parents[2]), "Outside Git only")
    out.mkdir(exist_ok=False)
    script = Path(__file__)
    anchors = script.resolve().parents[2] / "results/exp18_cpu/storage_v2/coverage/partner_diversity_by_anchor.csv"
    program = script.read_text(encoding="utf-8").rsplit('if __name__ == "__main__":', 1)[0]
    program += f"worker({args.config!r}, {anchors.read_bytes()!r})"
    command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes"]
    if args.host_key_alias:
        command += ["-o", "HostKeyAlias=" + args.host_key_alias]
    command += [args.host, shlex.join([args.python, "-B", "-"])]
    raw = subprocess.run(command, input=program.encode(), stdout=subprocess.PIPE, check=True).stdout
    rows = [json.loads(v) for v in raw.splitlines()]
    require(len(rows) == len({r["polygon_id"] for r in rows}) == 1266 and sum(r["trusted"] for r in rows) == 521
            and sum("panel" in r for r in rows) == 497, "Incomplete private download")
    with (out / "geometry.jsonl").open("x", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            if "panel" in row:
                row["view"] = f"P{i+1:04}.jpg"
                with (out / row["view"]).open("xb") as g:
                    g.write(base64.b64decode(row.pop("panel"), validate=True))
            print(json.dumps(row), file=f)
    print("TRAIN metadata 1266. Trusted 521. SHA-bound Seed42 A/N panels 497. Server writes 0.")


if __name__ == "__main__":
    main()
