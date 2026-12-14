"""Verify all submitted Phase5 LR, precision, gradient and independent source clocks."""
import argparse
import json
import math
import hashlib
from pathlib import Path
from statistics import median
import tarfile

from tools.exp18.common import require
from tools.exp18.schedule import point
from .history import table


def trajectory(root, out):
    baseline = Path(__file__).resolve().parents[3] / "results/pcss_phase5/seed42_h200_20261210/summary.json"
    pins = json.loads(baseline.read_bytes())["arms"]
    logs, rows = {}, []
    for arm in ("j0","j1","pcss"):
        path = root / f"pcss-phase5-yolo26-seed42-20261210/run-03/formal-{arm}/evidence.tar.gz"
        with tarfile.open(path, "r|gz", bufsize=1024*1024) as tf:
            for m in tf:
                if m.name != arm + "/steps.jsonl":
                    continue
                require(m.isfile(), "Expected formal steps")
                data = tf.extractfile(m).read()
                require(hashlib.sha256(data).hexdigest() == pins[arm]["input_sha256"]["steps.jsonl"], "Step pin")
                records = [json.loads(raw) for raw in data.splitlines()]
                break
            else:
                raise RuntimeError("Missing formal steps")
        require(len(records) == 4200, "Clock")
        for i, r in enumerate(records, 1):
            expected = point(i)
            require(r["step"] == r["ema_updates"] == i and r["lr"] == expected["lr"] and r["epoch"] == expected["epoch"]
                    and r["images"] == expected["images"] and r["adamw_calls"] == 1 and not r["amp_skips"],
                    "Schedule mismatch")
            dual = r["criterion"]
            wanted = max(1.-(r["epoch"]-1)/199, 0.)*(.8-.1)+.1
            require(dual["updates"] == r["epoch"]-1 and dual["o2m"] == wanted and dual["o2o"] == 1.-wanted,
                    "E2E schedule")
            require(logs.setdefault(i, (r["native_batch_sha256"],r["trace_sha256"])) ==
                    (r["native_batch_sha256"],r["trace_sha256"]), "Three-arm identity")
            require(r["preclip"]["joint"] > 10 and abs(r["postclip"]["joint"] - 10) < .0001 and
                    all(math.isfinite(x) for x in (r["loss"], *r["preclip"].values(), *r["postclip"].values())),
                    "Optimizer clipping or finiteness")
            require(all(z["conv_fp32"]["dtype"] == "torch.float32" and z["conv_fp32"]["finite"]
                    and z["recast"]["finite"] for z in r["proto_cv2"]["cv2_calls"]), "FP32")
        for lo, hi in ((1,4200),(1,63),(64,2100),(2101,4200)):
            seq = records[lo-1:hi]
            factors = [10/r["preclip"]["joint"] for r in seq]
            fields = {}
            for name in ("A","N"):
                conv = [z["conv_fp32"] for r in seq for z in r["proto_cv2"]["cv2_calls"] if z["branch"] == name]
                fields[name+"_calls"] = len(conv)
                fields[name+"_beyond_fp16"] = sum(r["outside_fp16_range"] > 0 for r in conv)
                fields[name+"_values_beyond_fp16"] = sum(r["outside_fp16_range"] for r in conv)
                fields[name+"_abs_max"] = max((max(abs(r["min"]),abs(r["max"])) for r in conv), default=None)
            rows.append(dict(arm=arm, first=lo, last=hi, checks=len(seq),
                             amp_scale_min=min(r["amp_scale"] for r in seq), amp_scale_max=max(r["amp_scale"] for r in seq),
                             clip_multiplier_median=median(factors), **fields))
        print(arm, rows[-4], flush=True)
    table(out / "trajectory.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trajectory(args.source, args.output)
