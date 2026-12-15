"""Windows final archive audit. No publishing, network access or model loading.

python -B -m scripts.pcss_phase6b.delivery.archives --index-root E:/autodlwenjian --out results/pcss_phase6b/e00/archives01
--partial is development only. Both modes use the original verifiers' temporary
restore files. Only the newly created output directory receives persistent writes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

from scripts.pcss_phase6b.p00 import archive as local
from scripts.pcss_phase6b.p00.archive import digest, encoded, guarded, load_bytes, require, stable
from scripts.pcss_phase6b.rotation import indexing, scope, transfer
from scripts.pcss_phase6b.rotation.report import report
from .evidence import PUBLIC, SLOTS, csv_out

OUTPUT = PUBLIC/"e00"
EVIDENCE = OUTPUT/"evidence01/EVIDENCE.json"
LABELS = {("c" if i <= 3 else "d")+f"{i:02}": (f"T{i:02}",seed,arm) for i,(seed,arm) in SLOTS.items()}
FORMAL = {label+"-formal-01":v for label,v in LABELS.items()}
LOCAL = {"b01-input-01","b04-a0-cpu-01","b04-a0-peak-01","b04-a0-strict-01","b04-s-strict-01","b06-logs-01",
         "b06-research-01","c02-distill-01","c03-dense-l1-01","d00-pch-01","d00-resources-01","e00-resources-01","e00-inputs-01","e00-export-01",
         *(label+suffix for label in LABELS for suffix in ("-audit-01","-smoke-01"))}
RETENTION = (indexing.PROOF, "AUDITED.json", indexing.PRIOR, indexing.FINISH, "files.csv.before_retention")
TABLES = {"files.csv":"archive","index.csv":"package"}


def pin(path):
    with stable(path) as (stream, _):
        return hashlib.file_digest(stream,"sha256").hexdigest()


def anchors(partial):
    if partial and not local.exists(EVIDENCE):
        return {}, None
    raw = load_bytes(EVIDENCE)
    doc = json.loads(raw)
    pins = doc["windows_receipts"]
    require(doc["status"] == "PASS_8_FORMAL_6_PAIRED" and set(pins) == {v[0] for v in FORMAL.values()}
            and len(set(pins.values())) == 8 and all(scope.is_sha(v) for v in pins.values())
            and doc["updates"] == 8*4200 and doc["validation_receipts"] == 8*160
            and doc["prediction_archives"] == 8*80, "Incomplete independent archive anchors")
    return pins, digest(raw)


def snapshot(folder, partial):
    """Only direct package files. A new package or a concurrent revision invalidates this check."""
    guarded(folder,True)
    result = {}
    for batch in sorted(folder.iterdir()):
        tag = batch.name
        require(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}",tag) and not local.exclusion(tag), "Unsafe batch")
        guarded(batch,True)
        names = {f.name:local.identity(local.regular(f)) for f in batch.iterdir()}
        formal = tag in FORMAL
        require(all(k in names for k in (local.COMMITTED,local.JOURNAL,local.RECEIPT,"files.csv.before","index.csv.before"))
                and (scope.ARCHIVE in names) == formal and (local.PACKAGE in names) != formal
                and transfer.PARTIAL not in names, "Unpublished or foreign package")
        count = sum(k in names for k in RETENTION)
        if formal and (not partial or count):
            require(count == len(RETENTION) and indexing.PERMIT in names, "Missing or unfinished retention")
        else:
            require(not count and (formal or indexing.PERMIT not in names), "Unexpected retention")
        require(("PCH_APPLIED.json" in names) == ("PCH_CONFIRMED.json" in names),
                "Unfinished ancillary PCH transaction")
        result[tag] = names
    require(result and (partial or (LOCAL | FORMAL.keys()) <= result.keys()), "Incomplete round")
    return result


def indexes(root, tags):
    prefix = f"{local.RUN}/{local.BATCHES}/"
    packages = {prefix+tag+"/"+(scope.ARCHIVE if tag in FORMAL else local.PACKAGE) for tag in tags}
    hashes = {}
    for name,key in TABLES.items():
        path = root/name
        hashes[name] = pin(path)
        with path.open(encoding="utf-8-sig",newline="") as stream:
            rows = csv.DictReader(stream,strict=True)
            require(key in rows.fieldnames and len(set(rows.fieldnames)) == len(rows.fieldnames), "Index header")
            listed = {r[key] for r in rows if r[key].replace("\\","/").casefold().startswith(prefix)}
        require(packages == listed, "Missing or orphaned package in round index")
    return hashes


def publication(root, batch, package, initial, final, receipt_sha):
    prior = local.revisions(batch,package,initial,".before")
    require(all(a != b for a,b in prior.values()), "Invalid publication predecessor")
    doc = dict(archive=package, verified_receipt_sha256=receipt_sha, indexed_source_files=len(initial[0][2]),
               index_files={k:dict(before_sha256=digest(a),after_sha256=digest(b)) for k,(a,b) in prior.items()})
    del prior
    require(load_bytes(batch/local.JOURNAL) == encoded(dict(status="PREPARED",**doc))
            and load_bytes(batch/local.COMMITTED) == encoded(dict(status="PUBLISHED",**doc)),
            "Unbound publication journal")
    # index.csv retains original publication counts. Only files.csv transitions to DELETED.
    require(all(a == b for a,b in local.revisions(root,package,final).values()), "Live index mismatch")


def formal(root, batch, receipt_sha, partial):
    task,seed,arm = FORMAL[batch.name]
    plan, receipt = indexing.verified(batch,task,arm,receipt_sha)
    require(plan["seed"] == seed and receipt["member_count"] == 607, "Unexpected formal arm")
    package, initial = indexing.entries(root,batch,plan,receipt)
    indexing.conflicts(root,package,plan)
    kept, absent, removed_bytes = list(scope.EPOCHS), [], 0
    status = "INDEXED_RESIDENT"
    if local.exists(batch/indexing.PERMIT):
        raw = load_bytes(batch/indexing.PERMIT)
        permit = json.loads(raw)
        scope.check_permit(permit,plan,task,arm)
        require(encoded(permit) == raw and permit["receipt_sha256"] == receipt_sha
                and permit["package_sha256"] == receipt["sha256"]
                and permit["index_update_sha256"] == pin(batch/local.COMMITTED), "Unbound retention permit")
        if local.exists(batch/indexing.FINISH):
            proof = report(batch,task,arm,digest(raw))
            close = proof["retention"]
            kept, absent = proof["retained_epochs"], permit["candidates"]
            removed_bytes, status = close["logical_bytes"], proof["status"]
            require(status == "CONFIRMED" and set(kept) == scope.retained(plan["protection"]) | set(permit["keep"])
                    and len(kept)+len(absent) == 41 and close["retained"]+len(absent) == 607,
                    "Protected role, recovery or checkpoint count changed")
    require(partial or status == "CONFIRMED", "Formal rotation still outstanding")
    _, final = indexing.entries(root,batch,plan,receipt,absent)
    if absent:
        before = load_bytes(batch/"files.csv.before_retention")
        require(digest(before) == close["files_before"] and
                digest(indexing.transition(before,final[0][2])) == close["files_after"], "Retention journal mismatch")
        del before
    publication(root,batch,package,initial,final,receipt_sha)
    return receipt, dict(task=task,seed=seed,arm=arm,rotation=status,removed=len(absent),removed_bytes=removed_bytes,
                         resident=607-len(absent),kept_pt=len(kept),kept_epochs=" ".join(map(str,kept)),
                         restored=receipt["checkpoint_pt_members"]+receipt["npz_crc_checked"],
                         pt_crc=receipt["checkpoint_pt_members"],npz_crc=receipt["npz_crc_checked"],
                         prior_cpu_samples=len(receipt["server_torch_cpu_epochs"]),sample_zip_crc=0)


def one(root, tag, ordinal, pins, partial):
    _,batch = local.paths(root,tag)
    marker = json.loads(load_bytes(batch/local.COMMITTED))
    token = marker["verified_receipt_sha256"]
    require(scope.is_sha(token) and pin(batch/local.RECEIPT) == token, "Published receipt mismatch")
    if tag in FORMAL:
        require(not pins or pins[FORMAL[tag][0]] == token, "Formal receipt differs from independent evidence")
        receipt, fields = formal(root,batch,token,partial)
        kind = "FORMAL"
    else:
        receipt, plan = local.verify(root,tag,token)
        package, items = local.rows(root,batch,plan,receipt)
        publication(root,batch,package,items,items,token)
        fields = dict(task="",seed="",arm="",rotation="LOCAL_ONLY",removed=0,removed_bytes=0,resident=0,
                      kept_pt=0,kept_epochs="",restored=1,pt_crc=0,npz_crc=0,prior_cpu_samples=0,
                      sample_zip_crc=int(receipt["restore_sample"]["zip_crc"] is True))
        kind = "LOCAL"
    require(receipt["status"] == "VERIFIED" and load_bytes(batch/local.RECEIPT) == encoded(receipt),
            "Archive receipt changed")
    label = tag if tag in FORMAL or tag in LOCAL or tag in {"e00-export-02","e00-handover-01"} else f"local_{ordinal:03}"
    return dict(package=label,kind=kind,members=receipt["member_count"],member_bytes=receipt["uncompressed_bytes"],
                archive_bytes=receipt["archive_bytes"],archive_sha256=receipt["sha256"],verified_sha256=token,**fields)


def totals(rows, partial):
    arms = [r for r in rows if r["kind"] == "FORMAL"]
    closed = sum(r["rotation"] == "CONFIRMED" for r in arms)
    fields = ("members","member_bytes","archive_bytes","restored","pt_crc","npz_crc","prior_cpu_samples",
              "sample_zip_crc","removed","removed_bytes","resident","kept_pt")
    summary = {k:sum(row[k] for row in rows) for k in fields}
    count = len(arms)
    require((partial or count == closed == 8) and len({r["task"] for r in arms}) == count
            and len({r["archive_sha256"] for r in arms}) == count
            and summary["pt_crc"] == 41*count == summary["removed"]+summary["kept_pt"]
            and summary["npz_crc"] == 80*count and summary["resident"]+summary["removed"] == 607*count,
            "Formal coverage or retained counts differ")
    return dict(status="PARTIAL_DEVELOPMENT_ONLY" if partial else "PASS_WINDOWS_8_FORMAL_ARCHIVES",
                packages=len(rows),local_packages=len(rows)-count,formal_packages=count,confirmed_rotations=closed,
                gzip_crc_packages=len(rows),formal_members=607*count,**summary,
                retention_basis="formal arm index and available confirmations",live_server_checked=False,
                torch_deserialization_on_windows=False,publication_counts_in_index_csv=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--index-root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--partial",action="store_true",help="Development only. Never emits a final PASS.")
    args = cli.parse_args()
    root, dest = args.index_root, args.out.absolute()
    require(root.is_absolute() and not any(local.exclusion(x) == "protected" for x in root.parts)
            and dest.parent == OUTPUT and re.fullmatch(r"[a-z][a-z0-9_-]{0,62}",dest.name)
            and not local.exclusion(dest.name) and not local.exists(dest) and not dest.is_relative_to(root),
            "Require an absolute archive root and a fresh e00 result directory")
    guarded(OUTPUT if local.exists(OUTPUT) else OUTPUT.parent,True)
    pins, evidence = anchors(args.partial)
    folder = root/local.RUN/local.BATCHES
    start = snapshot(folder,args.partial)
    tables = indexes(root,start)
    rows = []
    for i,tag in enumerate(start,1):
        row = one(root,tag,i,pins,args.partial)
        rows.append(row)
        print("VERIFIED",i,len(start),row["package"],row["members"],flush=True)
    result = totals(rows,args.partial)
    require(snapshot(folder,args.partial) == start and {f:pin(root/f) for f in TABLES} == tables
            and anchors(args.partial) == (pins,evidence), "Concurrent change during verification")
    dest.mkdir(parents=True,exist_ok=False)
    csv_out(dest/"packages.csv",rows)
    result.update(index_sha256=tables,evidence_sha256=evidence,packages_csv_sha256=pin(dest/"packages.csv"))
    with (dest/"totals.json").open("xb") as out:
        out.write(encoded(result))
    print(result["status"],len(rows),result["members"])


if __name__ == "__main__":
    main()
