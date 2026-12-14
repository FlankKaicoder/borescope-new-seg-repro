"""Publish verified arms via the P00 two-table journal. R3-style exact per-member retention."""
from contextlib import contextmanager
import csv
import io
import json

from scripts.pcss_phase6b.p00.archive import (BATCHES, COLUMNS, COMMITTED, JOURNAL, RUN, digest,
    encoded, exists, guarded, index_lock, load_bytes, replace_if_stable, require, revisions, save_once, transaction)
from .scope import ARCHIVE, SCHEMA, check_permit, choices
from .transfer import PLAN, RECEIPT, verify_archive

PERMIT = "PERMIT.json"
PROOF = "REMOVAL.json"
PRIOR = "RETENTION_PREPARED.json"
FINISH = "RETENTION_COMMITTED.json"


def verified(dest, task, arm, pin):
    data = load_bytes(dest/RECEIPT)
    require(digest(data) == pin, "Incorrect package receipt digest")
    plan = json.loads(load_bytes(dest/PLAN))
    receipt = verify_archive(dest, plan, task, arm)
    require(data == encoded(receipt), "Archive readback differs")
    return plan, receipt


@contextmanager
def exclusive(root, dest):
    lock = root/".pcss-index-update.lock"
    if exists(lock):
        guarded(lock)
    with index_lock(root):
        for other in (root/RUN/BATCHES).iterdir():
            guarded(other, True)
            for before, after in ((JOURNAL, COMMITTED), (PRIOR, FINISH)):
                require(other == dest or not exists(other/before) or exists(other/after),
                        "Recover the outstanding archive transaction first")
        yield


def entries(root, dest, plan, receipt, absent=()):
    package = (dest/ARCHIVE).relative_to(root).as_posix()
    files = [dict(server_path=m["server_path"], archive=package, member=m["member"], kind="file",
                  **{k:m[k] for k in COLUMNS}, link_target="",
                  server_status="DELETED" if m["relative"] in absent else "RESIDENT")
             for m in plan["members"]]
    summary = dict(experiment=RUN, package=package, kind="formal", files=len(files),
                   original_bytes=receipt["uncompressed_bytes"], archive_bytes=receipt["archive_bytes"],
                   sha256=receipt["sha256"], verified=True, removed_files=0, resident_files=len(files),
                   original_roots=plan["base"], status="VERIFIED_ARCHIVE_ONLY")
    return package, [("files.csv","archive",files), ("index.csv","package",[summary])]


def conflicts(root, package, plan):
    wanted = {m["server_path"] for m in plan["members"]}
    guarded(root/"files.csv")
    with (root/"files.csv").open(encoding="utf-8-sig", newline="") as f:
        collisions = [r for r in csv.DictReader(f, strict=True) if r["server_path"] in wanted and r["archive"]!=package]
        require(not collisions, "Existing remote path in another package")


def authorize(root, dest, task, arm, pin, keep, dependencies_closed):
    require(dependencies_closed is True and not exists(dest/PRIOR), "Unresolved dependencies or closed transaction")
    plan, receipt = verified(dest, task, arm, pin)
    candidates = choices(plan, keep)
    package, items = entries(root, dest, plan, receipt)
    conflicts(root, package, plan)
    transaction(root, dest, package, items, pin)
    permit = dict(schema=SCHEMA, base=plan["base"], receipt_sha256=pin, package_sha256=receipt["sha256"],
                  index_update_sha256=digest(load_bytes(dest/COMMITTED)), plan_sha256=digest(encoded(plan)),
                  keep=sorted(set(keep)), candidates=candidates, dependencies_closed=True)
    check_permit(permit, plan, task, arm)
    save_once(dest/PERMIT, encoded(permit))
    sizes = {r["relative"]:r["bytes"] for r in plan["members"]}
    return dict(permit_sha256=digest(encoded(permit)), protection=plan["protection"], extra=permit["keep"],
                count=len(candidates), bytes=sum(sizes[n] for n in candidates))


def approved(root, dest, task, arm, permit_pin, applying):
    raw = load_bytes(dest/PERMIT)
    permit = json.loads(raw)
    require(digest(raw) == permit_pin and raw == encoded(permit), "Permit digest mismatch")
    plan, receipt = verified(dest, task, arm, permit["receipt_sha256"])
    check_permit(permit, plan, task, arm)
    require(receipt["sha256"] == permit["package_sha256"]
            and digest(load_bytes(dest/COMMITTED)) == permit["index_update_sha256"], "Permit binding changed")
    package, items = entries(root, dest, plan, receipt)
    conflicts(root, package, plan)
    if applying:
        require(not exists(dest/PRIOR) and all(before == after for before, after in revisions(root, package, items).values()),
                "Unexpected retention or publication state")
    return plan, permit, receipt


def expected(event, permit, plan, phase):
    removed = permit["candidates"]
    refs = {m["relative"]:m["bytes"] for m in plan["members"]}
    require(event["status"] == phase and event["schema"] == SCHEMA
            and event["permit_sha256"] == digest(encoded(permit)) and event["deleted"] == removed
            and event["protected"] == sorted(set(refs)-set(removed))
            and event["logical_bytes"] == sum(refs[n] for n in removed),
            "Remote deletion counts, members or bytes do not match the permit")


def transition(raw, details):
    # P00 appends exact records, so retain all unrelated bytes including UTF-8 BOM and line endings.
    changed = {r["server_path"] for r in details if r["server_status"] == "DELETED"}
    text = raw.decode("utf-8")
    stream = io.StringIO(text, newline="")
    reader = csv.reader(iter(stream.readline, ""), strict=True)
    records, seen, offset = [], set(), 0
    for fields in reader:
        end = stream.tell()
        fragment = text[offset:end]
        if fields[0] in changed:
            body = fragment.rstrip("\r\n")
            require(fields[0] not in seen and fields[-1] == "RESIDENT" and body.endswith(",RESIDENT"),
                    "Duplicate or ineligible status")
            fragment = body.removesuffix(",RESIDENT")+",DELETED"+fragment[len(body):]
            seen.add(fields[0])
        offset = end
        records.append(fragment)
    require(seen == changed and offset == len(text), "Retention member count changed")
    return "".join(records).encode("utf-8")


def confirm(root, dest, plan, receipt, permit, audit):
    proof = json.loads(load_bytes(dest/PROOF))
    expected(proof, permit, plan, "ROTATED")
    expected(audit, permit, plan, "AUDITED")
    package, items = entries(root, dest, plan, receipt, permit["candidates"])
    target, backup = root/"files.csv", dest/"files.csv.before_retention"
    old = load_bytes(target)
    if not exists(dest/PRIOR):
        _, initial = entries(root, dest, plan, receipt)
        require(all(a == b for a,b in revisions(root, package, initial).values()), "Missing exact predecessor")
        save_once(backup, old)
        if not exists(dest/"AUDITED.json"):
            save_once(dest/"AUDITED.json", encoded(audit))
    before = load_bytes(backup)
    after = transition(before, items[0][2])
    report = dict(permit_sha256=proof["permit_sha256"], removed=len(proof["deleted"]),
                  retained=len(proof["protected"]), logical_bytes=proof["logical_bytes"],
                  files_before=digest(before), files_after=digest(after),
                  proof_sha256=digest(load_bytes(dest/PROOF)), audit_sha256=digest(load_bytes(dest/"AUDITED.json")))
    expected(json.loads(load_bytes(dest/"AUDITED.json")), permit, plan, "AUDITED")
    save_once(dest/PRIOR, encoded(report))
    if not exists(dest/FINISH):
        require(old in (before,after), "Foreign retention change")
        if old == before:
            replace_if_stable(target, before, after)
    require(all(a == b for a,b in revisions(root, package, items).values()), "Retention readback failed")
    save_once(dest/FINISH, encoded(report))
    return report
