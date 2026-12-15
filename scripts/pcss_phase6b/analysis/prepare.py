"""Recover only Windows analysis inputs from a sealed rotation archive. Requires the independent VERIFIED.json hash."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil

from scripts.pcss_phase6b.p00.archive import CHUNK, digest, encoded, guarded, load_bytes, stable, sums
from scripts.pcss_phase6b.rotation import scope as policy, transfer as tx
from .common import outdir, require, safe, save_json, sha256


def wanted(relative):
    return relative in policy.LOGS or relative.startswith(("predictions/","val/"))


def prepare(source, task, arm, receipt_sha, dest):
    source = safe(source)
    dest = dest.absolute()
    require(dest.resolve()==dest and not dest.is_relative_to(source) and not dest.exists(),
            "Select a fresh private analysis directory outside the archive")
    sealed = load_bytes(source/tx.RECEIPT)
    require(digest(sealed)==receipt_sha, "Unverified receipt identity")
    record = json.loads(sealed)
    plan = json.loads(load_bytes(source/tx.PLAN))
    policy.inventory_check(plan,task,arm)
    manifest = load_bytes(source/tx.SUMS)
    require(record["status"]=="VERIFIED" and record["schema"]==policy.SCHEMA and record["stage"]=="formal"
            and record["server_base"]==policy.address(task,arm) and record["archive"]==policy.ARCHIVE
            and record["remote_inventory_sha256"]==digest(encoded(plan))
            and encoded(plan)==load_bytes(source/tx.PLAN) and record["remote_member_manifest_sha256"]==digest(manifest)
            and manifest==sums(plan) and record["checkpoint_pt_members"]==41 and record["npz_crc_checked"]==80
            and record["member_count"]==len(plan["members"]), "Receipt, inventory or checksum ledger mismatch")
    desired = [r for r in plan["members"] if wanted(r["relative"])]
    total = sum(r["bytes"] for r in desired)
    require(len(desired)==525 and all(0<r["bytes"]<tx.LIMIT for r in plan["members"]), "Unexpected analysis members")
    parent = next(a for a in dest.parents if a.exists())
    guarded(parent,True)
    require(shutil.disk_usage(parent).free > total+len(desired)*65536, "Insufficient private workspace")
    check = {}
    with stable(source/policy.ARCHIVE) as (f,stat):
        require(stat["bytes"]==record["archive_bytes"] and hashlib.file_digest(f,"sha256").hexdigest()==record["sha256"],
                "Package differs from verified receipt")
        f.seek(0)
        outdir(dest)
        (dest/"val").mkdir()
        (dest/"predictions").mkdir()
        # Consume the TAR stream in exact manifest order, never pass untrusted names to extractall.
        with gzip.GzipFile(fileobj=f,mode="rb") as raw:
            for row in plan["members"]:
                require(tx.take(raw,512)==tx.header(row), "Member header differs")
                h = hashlib.sha256()
                remaining = row["bytes"]
                target = dest/row["relative"] if wanted(row["relative"]) else None
                if target:
                    guarded(target.parent,True)
                    require(target.resolve()==target and target.is_relative_to(dest), "Member escaped private root")
                sink = target.open("xb") if target else None
                try:
                    while remaining:
                        part = tx.take(raw,min(remaining,CHUNK))
                        if sink:
                            sink.write(part)
                        h.update(part)
                        remaining -= len(part)
                    if sink:
                        sink.flush()
                        os.fsync(sink.fileno())
                finally:
                    if sink:
                        sink.close()
                require(h.hexdigest()==row["sha256"] and tx.take(raw,tx.padded(row["bytes"]))==bytes(tx.padded(row["bytes"])),
                        "Corrupt member or padding")
                if target:
                    require(guarded(target).st_size==row["bytes"] and sha256(target)==row["sha256"],"Recovered bytes differ")
                    check[row["relative"]]=row["sha256"]
            tail = tx.marker(raw.tell())
            require(raw.read(len(tail)+1)==tail, "Corrupt trailer")
    require(len(check)==len(desired), "Incomplete recovery")
    proof = dict(status="PASS", arm=arm, task=task, receipt_sha256=receipt_sha, archive_sha256=record["sha256"],
                 files=len(check),bytes=total,done_sha256=check["DONE.json"],checkpoint_files_extracted=0)
    save_json(dest/"RECOVERY.json",proof)
    return proof


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",type=Path,required=True,help="Batch directory containing ARM.tar.gz and VERIFIED.json")
    cli.add_argument("--receipt-sha",required=True)
    cli.add_argument("--task",required=True)
    cli.add_argument("--arm",required=True,choices=("j0","j1","pcss"))
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    print(json.dumps(prepare(a.archive,a.task,a.arm,a.receipt_sha,a.out)))


if __name__=="__main__":
    main()

