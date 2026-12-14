"""Local, read-only evidence checks immediately before Windows permit publication."""
import csv
import hashlib
import io
import json

from scripts.pcss_phase6b.analysis.compare import load_summary
from scripts.pcss_phase6b.analysis.prepare import wanted
from scripts.pcss_phase6b.p00.archive import digest, encoded, exclusion, exists, guarded, require, stable
from tools.exp18.common import digest as semantic
from .indexing import PERMIT
from .scope import ARCHIVE, EPOCHS, JOBS, ROLES, SCHEMA, address, choices, inventory_check, weight
from .transfer import PLAN, RECEIPT


def _folder(path):
    folder = path.absolute()
    require(".." not in folder.parts and not any(exclusion(k) == "protected" for k in folder.parts),
            "Unexpected analysis directory")
    guarded(folder, True)
    return folder


def _read(path):
    with stable(path) as (stream, _):
        return stream.read()


def _members(folder, plan):
    """Re-hash the exact input set only. Never traverse or open weights."""
    refs = {r["relative"]: r for r in plan["members"]}
    items = {name: row for name, row in refs.items() if wanted(name)}
    require(len(items) == 525, "Incomplete analysis member set")
    records = {}
    for name, row in items.items():
        with stable(folder/name) as (f, meta):
            require(meta["bytes"] == row["bytes"], "Recovered member length differs")
            if name in ("DONE.json", "POLICY.json") or name.startswith("val/validation_"):
                data = f.read()
                pin = digest(data)
                records[name] = json.loads(data)
            else:
                pin = hashlib.file_digest(f, "sha256").hexdigest()
            require(pin == row["sha256"], "Recovered member digest differs")
    return refs, records, sum(r["bytes"] for r in items.values())


def _coverage(public, private, plan, arm, refs, records):
    # Reuse the comparison reader's frozen GT and VAL pins and payload checksum.
    summary = private/"summary.json"
    with stable(summary):
        bundle = load_summary(private)
    proof = bundle["proof"]
    verification = json.loads(_read(public/"verification.json"))
    expected = dict(proof, private_payload_sha256=semantic(bundle))
    require(semantic(verification) == semantic(expected)
            and proof["all_archives_raster_checked"] is True and proof["pinned"] is True
            and proof["policy_checked"] is True and proof["updates"] == 4200
            and proof["arm"] == arm and proof["seed"] == plan["seed"]
            and proof["done_sha256"] == refs["DONE.json"]["sha256"]
            and proof["native_batches_and_traces"] == records["POLICY.json"]["native_sha256"]
            and proof["prediction_bytes"] == records["DONE.json"]["prediction_bytes"],
            "Missing or stale deep formal reduction")
    require(set(bundle["cases"]) == {r+"_"+k for r in ROLES for k in ("BEST", "LAST")},
            "Missing paired endpoint")
    for role in ROLES:
        for mode in ("STANDARD", "FIXED"):
            spans = [s for s in bundle["spans"] if s["role"] == role and s["mode"] == mode]
            expected_epochs = {"BEST": plan["protection"]["best"][role], "LAST": 200, "TAIL6": None}
            require(len(spans) == 3 and {s["span"]:s["epoch"] for s in spans} == expected_epochs,
                    "Analysis endpoints differ from retained checkpoints")

    # Cross-check every receipt, including the FIXED jobs with no private NPZ.
    rows = list(csv.DictReader(io.StringIO(_read(public/"receipts.csv").decode("utf-8-sig")), strict=True))
    expected_rows = []
    for epoch in EPOCHS[1:]:
        for job in JOBS:
            role, mode = job.split("_")
            path = f"val/validation_{epoch:03d}_{job}.json"
            doc = records[path]
            npz = f"predictions/{epoch:03d}_{role}.npz"
            expected_rows.append(dict(epoch=str(epoch), job=job, checkpoint=refs[weight(epoch)]["sha256"],
                                      state=doc["binding"]["evaluation_state_sha256"],
                                      document=refs[path]["sha256"], metrics=doc["evaluation_sha256"],
                                      archive=refs[npz]["sha256"] if mode == "STANDARD" else ""))
    require(rows == expected_rows, "Incomplete or foreign evaluation receipts")


def admit(dest, args):
    """CLI guard only. Existing authorize() still verifies the entire archive and publishes atomically."""
    require(args.dependencies_closed is True, "Dependencies must be explicitly closed")
    recovered, public, private = map(_folder, (args.recovered_dir, args.reduction_dir, args.summary_dir))
    paths = (dest, recovered, public, private)
    for i, folder in enumerate(paths):
        require(all(not folder.is_relative_to(other) and not other.is_relative_to(folder)
                    for other in paths[:i]), "Evidence directories must be separate")
    raw = _read(dest/RECEIPT)
    require(digest(raw) == args.receipt_sha256, "Incorrect package receipt digest")
    receipt = json.loads(raw)
    plan = json.loads(_read(dest/PLAN))
    inventory_check(plan, args.task, args.arm)
    require(receipt["status"] == "VERIFIED" and receipt["stage"] == "formal" and receipt["schema"] == SCHEMA
            and receipt["server_base"] == address(args.task, args.arm) and receipt["archive"] == ARCHIVE
            and receipt["remote_inventory_sha256"] == digest(encoded(plan)), "Mismatched inventory or receipt")
    candidates = choices(plan, args.keep)
    if exists(dest/PERMIT):
        prior = json.loads(_read(dest/PERMIT))
        require(prior["keep"] == sorted(set(args.keep)) and prior["candidates"] == candidates
                and prior["receipt_sha256"] == args.receipt_sha256, "A retry must retain the same protection")
    recovery = json.loads(_read(recovered/"RECOVERY.json"))
    refs, records, size = _members(recovered, plan)
    expected = dict(status="PASS", task=args.task, arm=args.arm, receipt_sha256=args.receipt_sha256,
                    archive_sha256=receipt["sha256"], files=525, bytes=size,
                    done_sha256=refs["DONE.json"]["sha256"], checkpoint_files_extracted=0)
    require(semantic(recovery) == semantic(expected), "Recovery does not match this verified package")
    _coverage(public, private, plan, args.arm, refs, records)
