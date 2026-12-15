"""Read-only verification of the archived Seed42 native TRAIN replay and three optimization logs."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import tarfile

from tools.exp18.common import require, sha256
from tools.exp18.data import NATIVE_IDENTITY_SHA256, CLASSES

PIN = "804981f7d388b12316a1d6b42d1551c9bfc674f75b711663a3ec73cf08a0b4c8"
EPOCHS = (1, 51, 101, 151, 200)


def table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_out(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def roster(sources, root):
    from tools.exp14.a11_full_eval import polygon_metadata, size_bin
    result = {}
    for item in sources:
        key = str(item["source_id"])
        require(key.isdigit() and key not in result and item["split"] == "train", "TRAIN member")
        label = root / (key + ".txt")
        require(label.resolve(strict=True) == label and sha256(label) == item["label_sha256"], "TRAIN label")
        info = polygon_metadata(label, *item["source_size"])
        rows = []
        for j, (p, c, area) in enumerate(zip(item["native_labels"], info["classes"], info["areas"], strict=True)):
            require(p["native_label_ordinal"] == j and p["class_id"] == c, "TRAIN label order")
            rows.append((p["polygon_id"], CLASSES[int(c)], size_bin(area)))
        result[key] = rows
    require(len(result) == 668 and sum(map(len, result.values())) == 1266, "V1 TRAIN coverage")
    return result


def scale_bin(s):
    return "lt0.8" if s < .8 else "gt1.2" if s > 1.2 else "0.8-1.2"


def archive(root, out):
    train = root / "pcss-phase6a-audit-20261213/inputs04/train"
    require(sha256(train.with_suffix(".json")) == NATIVE_IDENTITY_SHA256, "TRAIN identity")
    sources = json.loads(train.with_suffix(".json").read_bytes())["sources"]
    lookup = roster(sources, train)
    folder = root / "formal-h200-seed42/formal_inputs_h200_seed42"
    tar = folder / "core.tar.gz"
    require(sha256(tar) == PIN, "Frozen replay package")
    sums = {s["path"].lstrip("/"): s["sha256"] for s in json.loads((folder / "core.tar.gz.members.json").read_bytes())}
    totals, strata, members, references = Counter(), defaultdict(Counter), {}, {}
    with tarfile.open(tar, "r|gz") as tf:
        for m in tf:
            if not m.name.endswith(".jsonl.gz") or "/epochs/epoch_" not in m.name:
                continue
            epoch = int(Path(m.name).name[6:9]) + 1
            require(m.isfile() and 1 <= epoch <= 200 and epoch not in members, "Duplicate TRAIN epoch")
            data = tf.extractfile(m).read()
            members[epoch] = hashlib.sha256(data).hexdigest()
            require(sums[m.name] == members[epoch], "Member hash")
            seen = set()
            batches = gzip.decompress(data).splitlines()
            require(len(batches) == 21, "Incomplete epoch")
            for idx, raw in enumerate(batches):
                row = json.loads(raw)
                native = row["native"]
                require(native["step"] == (epoch - 1) * 21 + idx + 1 and native["epoch"] == epoch, "Step order")
                if epoch in EPOCHS:
                    references[str(native["step"])] = [native["augmented_tensors_sha256"], row["matching"]["sha256"]]
                totals["batches"] += 1
                eligible = {r["polygon_id"] for r in row["candidates"]["candidates"]}
                regions = row["coverage"]["native_region_rows"]
                cells = {r["polygon_id"]: r["p3_cells"] for r in regions}
                selected = {regions[j]["polygon_id"] for j in row["matching"]["a_rows"]}
                require(selected <= eligible <= cells.keys(), "Selection lineage")
                local = Counter()
                for t in row["traces"]:
                    sid = Path(t["im_file"]).stem
                    require(sid in lookup and sid not in seen, "TRAIN source")
                    seen.add(sid)
                    ops = {z["operation"]: z for z in t["steps"]}
                    affine = ops["RandomPerspective"]
                    require(affine["config"]["scale"] == .5 and not any(affine["config"][k] for k in
                            ("degrees", "shear", "perspective")), "Scale interpretation")
                    bucket = scale_bin(affine["params"]["M"]["values"][0][0])
                    require(abs(affine["params"]["M"]["values"][0][0] - affine["params"]["scale"]) < 1e-6,
                            "Unexpected effective scale")
                    totals["images"] += 1
                    totals["hsv"] += int(ops["RandomHSV"]["params"]["applied"])
                    totals["albumentations"] += int(ops["Albumentations"]["params"]["active"])
                    totals["fliplr"] += sum(int(z["params"]["flip"]) for z in t["steps"]
                                             if z["operation"] == "RandomFlip" and z["params"]["direction"] == "horizontal")
                    kept = {r["polygon_id"] for r in t["native_target_rows"]}
                    for (pid, label, band), keep in zip(lookup[sid], affine["keep"]["values"], strict=True):
                        require((pid in kept) == keep and (pid not in cells or keep), "Affine keep mismatch")
                        obs = dict(raw=1, filtered=int(not keep), zero_cells=int(keep and pid not in cells),
                                   one_cell=int(cells.get(pid) == 1), poolable=int(pid in cells),
                                   candidate=int(pid in eligible), selected=int(pid in selected))
                        local.update(obs)
                        for key in ((bucket, label, band), (bucket, "all", "all"), ("all", label, band)):
                            strata[key].update(obs)
                require(local["raw"] == native["raw_targets"] and
                        local["poolable"] + local["zero_cells"] == native["augmented_targets"]
                        and local["poolable"] == len(cells) and local["candidate"] == len(eligible) and
                        local["selected"] == len(selected), "TRAIN batch identity")
                totals.update(local)
            require(seen == set(lookup), "TRAIN epoch membership")
    require(len(members) == 200 and all(totals[k] == v for k, v in
            dict(batches=4200, images=133600, raw=253200, filtered=7177, poolable=246000, zero_cells=23,
                 candidate=100867, selected=22437).items()), "Replay closure")
    table(out / "history.csv", [dict(scale=s, label=c, band=b, **q) for (s, c, b), q in sorted(strata.items())])
    json_out(out / "representatives.json", references)
    json_out(out / "historical_totals.json", dict(totals=totals, archive_sha256=PIN,
             epochs_verified=len(members), split="train", seed=42, sampled_epochs=EPOCHS))
    print(dict(totals), flush=True)


def clips(root, out):
    baseline = Path(__file__).resolve().parents[3] / "results/pcss_phase5/seed42_h200_20261210/summary.json"
    pins = json.loads(baseline.read_bytes())["arms"]
    rows = []
    for arm in ("j0", "j1", "pcss"):
        tar = root / f"pcss-phase5-yolo26-seed42-20261210/run-03/formal-{arm}/evidence.tar.gz"
        with tarfile.open(tar, "r|gz", bufsize=1024 * 1024) as tf:
            for m in tf:
                if m.name != arm + "/steps.jsonl":
                    continue
                require(m.isfile(), "Log type")
                body = tf.extractfile(m).read()
                pin = hashlib.sha256(body).hexdigest()
                require(pin == pins[arm]["input_sha256"]["steps.jsonl"], "Step log identity")
                x = [json.loads(line) for line in body.splitlines()]
                break
            else:
                raise RuntimeError("Missing authenticated step log")
        require(len(x) == 4200 and all(r["step"] == i and r["adamw_calls"] == 1 and r["amp_skips"] == 0
                for i, r in enumerate(x, 1)), "Optimizer clock")
        for lo, hi in [(1, 4200), (1, 63), (64, 2100), (2101, 4200)]:
            selected = x[lo - 1:hi]
            norms = [r["preclip"]["joint"] for r in selected]
            rows.append(dict(arm=arm, first=lo, last=hi, clip_gt10=sum(v > 10 for v in norms),
                             norm_min=min(norms), norm_median=median(norms), norm_max=max(norms),
                             postclip_max=max(r["postclip"]["joint"] for r in selected),
                             lr_weight_start=selected[0]["lr"][0], lr_bias_start=selected[0]["lr"][2],
                             lr_weight_end=selected[-1]["lr"][0], lr_bias_end=selected[-1]["lr"][2],
                             skipped=sum(r["amp_skips"] for r in selected), sha256=pin))
        print(arm, rows[-4], flush=True)
    table(out / "optimizer.csv", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", choices=("archive", "clips"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.only != "clips":
        archive(args.source.resolve(), args.output)
    if args.only != "archive":
        clips(args.source.resolve(), args.output)


if __name__ == "__main__":
    main()
