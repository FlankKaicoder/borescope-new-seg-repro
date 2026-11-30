"""Recover printed J1 AP50 from existing console logs, bound to sealed VAL summaries."""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re


JOBS = ("MASTER_STANDARD", "MASTER_FIXED", "EMA_STANDARD", "EMA_FIXED")
PHASES = (
    ("worker_j1_c53e5db122504b4d9af16abebf02c318.log",
     "6f93c287752860ffbce36537a93c1fa8a978dbe650992d625edf2af0cf467d66",
     8, (5, 10)),
    ("worker_j1_55894b4efc734914858f46ce6073296e.log",
     "2410ce6cf8d188211641c34ae1e1a290880951e3190bac7d592b05f87ec09e33",
     152, tuple(range(15, 51, 5))),
)
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
OVERALL = re.compile(r"^\s+all\s+\d+\s+\d+\s")
NATIVE_ORDER = ("box_precision", "box_recall", "box_map50", "box_map",
                "mask_precision", "mask_recall", "mask_map50", "mask_map")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, description):
    if not condition:
        raise ValueError(description)


def parse_row(line):
    tokens = line.split()
    require(len(tokens) >= 11, "Malformed console AP table row")
    name = " ".join(tokens[:-10])
    images, instances = (int(value) for value in tokens[-10:-8])
    metrics = dict(zip(NATIVE_ORDER, map(Decimal, tokens[-8:]), strict=True))
    require(all(value.is_finite() and 0 <= value <= 1 for value in metrics.values()),
            "Console AP table contains a nonfinite or out-of-unit value")
    return name, images, instances, metrics


def at_display_precision(printed, structured):
    return printed == Decimal(format(structured, ".3g"))


def from_block(lines, start, summary_path, phase_name, source_hash, ordinal):
    raw = summary_path.read_bytes()
    document = json.loads(raw)
    row = document["evaluation"]
    binding = document["binding"]
    require(summary_path.name == f"validation_{binding['epoch']:03d}_{binding['role']}_{binding['mode']}.json",
            "Native J1 summary name and epoch/role/mode disagree")
    block = lines[start:start + 8]
    require(len(block) == 8 and lines[start + 8].startswith("Speed:"),
            "Console block is incomplete or no longer contiguous")
    overall, images, instances, metrics = parse_row(block[0])
    require(overall == "all" and images == row["images"] and instances == row["instances"],
            f"Console and structured population differ: {summary_path.name}")
    anchor_names = tuple(key for key in NATIVE_ORDER if not key.endswith("map50"))
    require(all(at_display_precision(metrics[key], row[key]) for key in anchor_names),
            f"Console aggregate P/R/AP50–95 cannot bind to {summary_path.name}")
    per_class = {}
    for printed_line, item in zip(block[1:], row["per_class"], strict=True):
        name, _, support, observed = parse_row(printed_line)
        require((name, support) == (item["class"], item["support"]) and
                at_display_precision(observed["box_map"], item["box_ap50_95"]) and
                at_display_precision(observed["mask_map"], item["mask_ap50_95"]),
                f"Console class support or AP50–95 cannot bind to {summary_path.name} {item['class']}")
        per_class[str(item["id"])] = {f"{domain}_ap50": float(observed[f"{domain}_map50"])
                                      for domain in ("box", "mask")}
    return {
        "box_map50": float(metrics["box_map50"]), "mask_map50": float(metrics["mask_map50"]),
        "per_class": per_class,
        "provenance": {"console_file": phase_name, "console_sha256": source_hash,
                       "pass_ordinal_in_log_1based": ordinal, "decoded_start_line_1based": start + 1,
                       "structured_summary_sha256": sha(raw), "epoch": binding["epoch"],
                       "role": binding["role"], "mode": binding["mode"],
                       "display_significant_digits": 3, "matched_overall_metrics": list(anchor_names),
                       "matched_per_class": ["class", "support", "box_ap50_95", "mask_ap50_95"],
                       "printed_metric_rows": [line.strip() for line in block]},
    }


def recover(log_root, results):
    records = {}
    sources = []
    for name, expected_hash, expected_count, epochs in PHASES:
        raw = (log_root / name).read_bytes()
        require(sha(raw) == expected_hash, f"Archived console bytes changed: {name}")
        lines = ANSI.sub("", raw.decode("utf-8")).splitlines()
        starts = [i for i, line in enumerate(lines) if OVERALL.match(line)]
        require(len(starts) == expected_count, f"Unexpected console pass count: {name}")
        keys = [f"validation_{epoch:03d}_{job}.json" for epoch in epochs for job in JOBS]
        for ordinal, (start, name_for_summary) in enumerate(zip(starts[:len(keys)], keys, strict=True), 1):
            records[name_for_summary] = from_block(lines, start, results / name_for_summary, name, expected_hash, ordinal)
        sources.append({"file": name, "sha256": expected_hash, "bytes": len(raw),
                        "complete_val_blocks_in_log": expected_count, "selected_blocks": len(keys)})
    require(len(records) == 40, "Missing J1 AP50 console rows in E5–E50")
    return {"schema": "PCSS_J1_H200_CONSOLE_AP50_V1", "source": "native_console_3sigfigs",
            "phase_order": "E5/E10 original worker, E15 onward resumed worker; MASTER Standard, MASTER Fixed, EMA Standard, EMA Fixed",
            "note": "AP50 fields retain the displayed precision. Aggregate/class AP50–95 and supports bind each block to the committed structured summary.",
            "sources": sources, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--j1", type=Path, required=True)
    args = parser.parse_args()
    output = recover(args.logs, args.j1)
    with (args.j1 / "console_ap50.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
