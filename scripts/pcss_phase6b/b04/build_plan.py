"""Build only the predeclared strict same-step PCSS plan from a fresh, complete TRAIN H200 ledger."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import re

from scripts.pcss_phase6b.replay_s.ledger import read_epoch, read_manifest
from tools.exp18.common import digest, require, sha256, write_json_exclusive
from .adapter import MANIFEST, PROJECT, read_plan_epoch, row_from_batch
from .audit import batch, report
from .evidence import (CATALOGUE, PAIRS, REVIEW, ROOT, ROUND, SCREEN, TRAIN, WEIGHTS, checked, metadata,
                       opinion, output, serial)
from .schedule import Allocation, aperture, bind_candidate_plan, exposures, stock, validate


def bind_native(ledger_row, roster, seed):
    projected = ledger_row["b04"]
    require(projected["schema"] == PROJECT and projected["seed"] == seed
            and digest(projected) == ledger_row["b04_sha256"]
            and projected["trace"] == ledger_row["trace_sha256"]
            and projected["native"] == ledger_row["native"]["augmented_tensors_sha256"]
            and projected["step"] == ledger_row["native"]["step"], "Native row not bound")
    b = batch(projected, projected, roster, seed)
    indices = []
    for ref, (key, c) in zip(ledger_row["candidate_rows"], b.cells.items(), strict=True):
        polygon, a_row, a_slot, ordinal, mask, identity = ref
        require(polygon == key and c.slot == a_slot and a_row >= 0 and ordinal >= 0
                and len(mask) == len(identity) == 64
                and ledger_row["slots"][a_slot][0] == roster[key]["image_id"], "Candidate identity mismatch")
        indices.append(a_row)
    require(sorted(set(indices)) == indices, "A pool order changed")
    return b


def save_plan(root, projected, selected, roster, meta, extras):
    require(len(projected) == len(selected) == 4200, "Only complete H200 schedules may be sealed")
    epochs = []
    (root / "epochs").mkdir()
    for i in range(200):
        name = f"E{i+1:03d}.jsonl.gz"
        dest = root / "epochs" / name
        rows = []
        with dest.open("xb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as archive:
                for t in range(i*21, (i+1)*21):
                    classes = Counter(int(roster[k]["class_id"]) for k in selected[t])
                    row = row_from_batch(projected[t], selected[t],
                                         {**meta, "classes": [classes[c] for c in range(7)]})
                    rows.append(row)
                    archive.write(serial(row))
            raw.flush()
            os.fsync(raw.fileno())
        record = dict(epoch=i+1, file=name, bytes=dest.stat().st_size, sha256=sha256(dest), rows_sha256=digest(rows))
        write_json_exclusive(dest.with_suffix("").with_suffix(".json"), record)
        epochs.append(record)
    return write_json_exclusive(root / "SEALED.json", dict(schema=MANIFEST, status="SEALED_OFFLINE", **meta,
                                **extras, epochs=epochs, strict_step_mismatches=0))["sha256"]


def verify_plan(root, pin, native, roster, states, meta):
    """Independent member readback and same-source, support, denial and budget re-check."""
    header = json.loads(checked(root / "SEALED.json", pin))
    require(all(header[k] == meta[k] for k in meta), "Plan metadata mismatch")
    seen, batches = [], []
    for i in range(200):
        plans = read_plan_epoch(root, pin, i)
        baseline = read_epoch(native, meta["source_manifest_sha256"], i)
        for r, src in zip(plans, baseline, strict=True):
            b = bind_native(src, roster, meta["seed"])
            selected = r["selected"]
            classes = Counter(int(roster[k]["class_id"]) for k in selected)
            require([k for k in b.cells if k in set(selected)] == selected
                    and [b.cells[k].target for k in selected] == r["target_sha256"]
                    and r["classes"] == [classes[c] for c in range(7)]
                    and r["b04_sha256"] == src["b04_sha256"], "Reordered or damaged targets")
            batches.append(b)
            seen.append(selected)
    bound = bind_candidate_plan(batches, seen, roster, states, "strict", meta["seed"], meta["recipe_sha256"],
                                CATALOGUE, meta["review_sha256"])
    require(bound == meta["schedule_sha256"], "Independent H200 binding changed")
    return bound


def build_plan(archive_root, native, source_pin, name, *, review="baseline", review_pin=REVIEW):
    archive_root = Path(archive_root).absolute()
    native = Path(native).absolute()
    work = archive_root / ROUND
    require(archive_root.name == "exp18" and native.resolve(strict=True) == native and native.is_relative_to(work)
            and all(re.fullmatch("[a-z0-9_-]+", x) and "test" not in x for x in (review, name)),
            "Use separate current-round result and review snapshots")
    header = read_manifest(native, source_pin, full=True)
    seed = header["seed"]
    config = header["configuration"]
    require(config["native_sha256"] == TRAIN and config["catalogue_sha256"] == CATALOGUE
            and config["matching"]["seed"] == seed and config["horizon"] == 200
            and config["batch"] == config["nbs"] == 32 and config["imgsz"] == 640
            and config["mask_ratio"] == 4 and config["overlap_mask"] is True,
            "Source ledger is outside the approved TRAIN protocol")
    for filename in ("adapter.py", "bridge.py"):
        source_code = Path(__file__).with_name(filename).read_bytes().replace(b"\r\n", b"\n")
        require(header["code"][filename] == hashlib.sha256(source_code).hexdigest(),
                "Runtime geometry source differs from the sealed replay")
    _, roster, _ = metadata(archive_root)
    inbox = work / "b03/returns"
    require(inbox.resolve(strict=True) == inbox, "Unexpected B03 inbox")
    pending = [v for v in inbox.iterdir() if v.name.startswith("B03_decisions_") and v.suffix.lower() == ".json"]
    if pending:
        require(review != "baseline" and review_pin != REVIEW, "Use the updated B03 decision summary")
        files = work / "b03" / review / "records.json"
        require(files.resolve(strict=True) == files, "Review binding")
        approved = json.loads(files.read_bytes())["returned_sha256"]
        require(all(p.resolve(strict=True) == p and sha256(p) in approved for p in pending),
                "Unprocessed B03 returns invalidate current approval snapshot")
    states = opinion(roster, work / "b03" / review / "pcss_review.csv", review_pin)
    batches, projected = [], []
    for epoch in range(200):
        rows = read_epoch(native, source_pin, epoch)
        received = set()
        for row in rows:
            b = bind_native(row, roster, seed)
            require(not received.intersection(b.cells), "Repeated candidate in an epoch")
            received.update(b.cells)
            batches.append(b)
            projected.append(row["b04"])
    before, candidates, supported, quality, fixed = stock(roster, states, batches)
    controller = Allocation(roster, batches, before, quality, fixed, 9)
    strict = controller.strict()
    stats = validate(batches, roster, before, strict, quality, fixed, 9, True)
    bound = bind_candidate_plan(batches, strict, roster, states, "strict", seed, header["recipe_sha256"],
                                CATALOGUE, review_pin)
    meta = dict(seed=seed, recipe=header["recipe"], recipe_sha256=header["recipe_sha256"],
                source_manifest_sha256=source_pin, review_sha256=review_pin, schedule_sha256=bound,
                catalogue_sha256=CATALOGUE, native_sha256=TRAIN)
    extras = dict(quality_sha256=PAIRS, prior_screen_sha256=SCREEN, review_states=dict(Counter(states.values())),
                  floor=9, observed_p10_floor=aperture(batches), changes=stats, steps=4200,
                  actual_N_forward_verified=False, formal_training_approved=False)
    root = work / "b04" / name
    require(root.parent.resolve(strict=True) == root.parent and not root.exists(), "Fresh plan folder required")
    root.mkdir()
    weights = json.loads(checked(ROOT / "results/pcss_v04/class_weights_20261129/weights.json", WEIGHTS))[
        "weights_by_class"]
    budgets, strata = [], []
    for mode, chosen in (("historical", before), ("strict", strict), ("all_candidates", candidates),
                         ("support_ceiling", supported), ("quality_ceiling", quality)):
        row, grouped, _ = report(seed, mode, batches, roster, chosen, exposures(candidates), weights, 9)
        budgets.append(row)
        strata.extend(grouped)
    output(root / "budgets.csv", budgets)
    output(root / "by_class_scale.csv", strata)
    if controller.edits:
        output(root / "exchanges.csv", controller.edits)
    payload = root / "plan"
    payload.mkdir()
    pin = save_plan(payload, projected, strict, roster, meta, extras)
    verify_plan(payload, pin, native, roster, states, meta)
    result = dict(status="PASS_OFFLINE_ONLY", manifest_sha256=pin, **meta, **extras,
                  budgets_sha256=sha256(root / "budgets.csv"), strata_sha256=sha256(root / "by_class_scale.csv"))
    write_json_exclusive(root / "VERIFIED.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exp18", type=Path, required=True)
    cli.add_argument("--native-root", type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--opinion", default="baseline")
    cli.add_argument("--opinion-sha256", default=REVIEW)
    args = cli.parse_args()
    print(json.dumps(build_plan(args.exp18, args.native_root, args.native_sha256, args.name,
                                review=args.opinion, review_pin=args.opinion_sha256)))
