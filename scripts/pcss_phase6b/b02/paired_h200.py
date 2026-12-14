"""Project TRAIN polygons under paired A0 and S transforms for all 200 archived epochs.

Only A0 has historical native masks, post-format identities and cross-group anchors.
No inference, relabeling, matching, optimizer update or model is performed.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from tools.exp18.common import require, sha256
from .geometry import area, clip
from .history import PIN, EPOCHS, table, json_out
from .layouts import sources


def summarize(root, output):
    train = sources(root)
    identity = json.loads((root / "pcss-phase6a-audit-20261213/inputs04/train.json").read_bytes())["sources"]
    norm = {g["polygon_id"]: np.asarray(g["normalized_native_coordinates"]).reshape(-1, 2) for row in identity
            for g in row["native_labels"]}
    for group in train.values():
        for e in group:
            xy = norm[e["pid"]]
            e.update(norm=xy, bounds=np.stack((xy.min(0), xy.max(0))), norm_area=area(xy))
    folder = root / "formal-h200-seed42/formal_inputs_h200_seed42"
    path = folder / "core.tar.gz"
    require(sha256(path) == PIN, "Replay pin")
    pins = {r["path"].lstrip("/"): r["sha256"] for r in json.loads((folder / "core.tar.gz.members.json").read_bytes())}
    results, repeats, by_epoch = defaultdict(Counter), set(), defaultdict(Counter)
    difference = defaultdict(Counter)
    largest = 0
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            if not m.name.endswith(".jsonl.gz") or "/epochs/epoch_" not in m.name:
                continue
            epoch = int(Path(m.name).name[6:9]) + 1
            data = tf.extractfile(m).read()
            require(epoch not in repeats and hashlib.sha256(data).hexdigest() == pins[m.name], "Member")
            repeats.add(epoch)
            observations = set()
            for i, raw in enumerate(gzip.decompress(data).splitlines()):
                batch = json.loads(raw)
                require(batch["native"]["step"] == (epoch - 1)*21+i+1, "Batch clock")
                regions = batch["coverage"]["native_region_rows"]
                labels = np.asarray([r["class_id"] for r in regions])
                groups = np.asarray([r["group_id"] for r in regions])
                other = groups[:, None] != groups[None, :]
                equal = labels[:, None] == labels[None, :]
                positive = (other & equal).sum(1)
                negative = (other & ~equal).sum(1)
                pool = {r["polygon_id"]: (int(positive[j]), int(negative[j]), r["p3_cells"])
                        for j, r in enumerate(regions)}
                for trace in batch["traces"]:
                    sid = Path(trace["im_file"]).stem
                    require(sid not in observations, "Duplicate source")
                    observations.add(sid)
                    h, w = trace["loaded_hw"]
                    steps = {s["operation"]: s for s in trace["steps"]}
                    spatial = steps["RandomPerspective"]
                    require([h, w] == spatial["input_hw"] and spatial["output_hw"] == [640,640]
                            and "LetterBox" not in steps and spatial["config"]["scale"] == .5
                            and not any(spatial["config"][k] for k in ("perspective","degrees","shear")),
                            "Only scale, translation and reflection supported")
                    s0 = spatial["params"]["scale"]
                    m0 = np.asarray(spatial["params"]["M"]["values"])
                    require(m0[0, 1] == m0[1, 0] == 0 and m0[0, 0] == m0[1, 1] == np.float32(s0),
                            "Native scale casting")
                    side = np.array([w, h])
                    delta = m0[:2, 2]
                    # The saved FP32 offset is rounded after T @ C. Recover the closest translation and
                    # project S using the same FP32 operations. Bound the residual on representative runs.
                    center = delta + .5 * side * m0[0, 0]
                    s1 = float(np.float32(.8 + (s0 - .5)*(1.2-.8)))
                    t1 = (center.astype(np.float32) - (side*.5*s1).astype(np.float32)).astype(np.float64)
                    scales = ((m0[0, 0]*side, delta), (s1*side, t1))
                    for e, keep in zip(train[sid], spatial["keep"]["values"], strict=True):
                        pos, neg, cells = pool.get(e["pid"], (0,0,0))
                        require(not cells or keep, "P3 without Format")
                        visible = []
                        for k, (factor, offset) in enumerate(scales):
                            lo, hi = e["bounds"] * factor + offset
                            full = e["norm_area"] * factor[0] * factor[1]
                            if lo[0] >= 640 or lo[1] >= 640 or hi[0] <= 0 or hi[1] <= 0:
                                shown = 0.
                            elif lo[0] >= 0 and lo[1] >= 0 and hi[0] <= 640 and hi[1] <= 640:
                                shown = full
                            else:
                                shown = area(clip(e["norm"] * factor + offset))
                            fraction = shown / full if full else 0.
                            visible.append((fraction, shown))
                            largest = max(largest, fraction)
                        pair = dict(n=1, removed=int(not keep), zero=int(keep and not cells), single=int(cells == 1),
                               positive=pos, negative=neg, no_positive=int(cells>0 and pos == 0),
                               no_negative=int(cells>0 and neg == 0), active=int(pos>0 and neg>0),
                               filtered_full_out=int(not keep and visible[0][0] <= 1e-6),
                               filtered_inside=int(not keep and visible[0][0] >= .999999))
                        pair["below_half_to_above"] = int(visible[0][0] < .5 <= visible[1][0])
                        pair["above_half_to_below"] = int(visible[1][0] < .5 <= visible[0][0])
                        for name, (fraction, shown) in zip(("a0", "s"), visible):
                            pair[name + "_none"] = int(fraction <= 1e-6)
                            pair[name + "_partial"] = int(1e-6 < fraction < .999999)
                            pair[name + "_lt_half"] = int(fraction < .5)
                            pair[name + "_lt64"] = int(shown < 64)
                            pair[name + "_lt64_visible"] = int(shown < 64 and fraction > 1e-6)
                        for tag in e["tags"]:
                            results[tag].update(pair)
                            difference[tag][e["unit"]] += pair["a0_lt_half"] - pair["s_lt_half"]
                        if epoch in EPOCHS:
                            by_epoch[epoch].update(pair)
            require(observations == train.keys(), "TRAIN coverage")
            if epoch % 25 == 0:
                print(epoch, results["all"]["n"], flush=True)
    require(len(repeats) == 200 and min(repeats) == 1 and max(repeats) == 200 and results["all"]["n"] == 253200
            and results["all"]["removed"] == 7177 and results["all"]["zero"] == 23, "Closure")
    table(output / "paired_h200.csv", [dict(tag=tag, **obs, groups=len(difference[tag]),
          groups_gain=sum(v > 0 for v in difference[tag].values()),
          groups_loss=sum(v < 0 for v in difference[tag].values())) for tag, obs in sorted(results.items())])
    table(output / "paired_h200_check.csv", [dict(epoch=k, **row) for k, row in sorted(by_epoch.items())])
    json_out(output / "paired_h200_receipt.json", dict(max_fraction=largest, split="train", pin=PIN, epochs=len(repeats)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.source.resolve(), args.output)
