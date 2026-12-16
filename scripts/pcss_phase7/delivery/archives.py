"""Offline verification of published Phase 7 packages, restores, retention and both Windows indexes.

Run with no arguments for a point-in-time check. --final requires the complete frozen
matrix, all registered replicates and closure. No index writes, launches, or remote operations.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

from scripts.pcss_phase6b.delivery.archives import pin
from scripts.pcss_phase6b.p00 import archive as local
from scripts.pcss_phase6b.p00.archive import digest, encoded, guarded, load_bytes, require, save_once
from scripts.pcss_phase6b.rotation import indexing as ix, transfer as tx
from .. import local_archive as win
from ..architectures import dual
from ..preflight import OUT
from ..storage import member, pre, replica_client as replica, scope

TABLES = {"files.csv":"archive", "index.csv":"package"}
FORMAL = {t.lower()+"-formal01":t for t in scope.TASKS | pre.TASKS}
BASE = {local.JOURNAL, local.COMMITTED, local.RECEIPT, "files.csv.before", "index.csv.before"}
RETAIN = {ix.PERMIT, ix.PRIOR, ix.FINISH, ix.PROOF, "AUDITED.json", "files.csv.before_retention"}
PREFIX = win.RUN+"/"+local.BATCHES+"/"


def read(path):
    return json.loads(load_bytes(path))


def snapshot(home):
    guarded(home, True)
    result = {}
    for batch in sorted(home.iterdir()):
        tag = batch.name
        require(re.fullmatch("[a-z][a-z0-9_-]{0,62}",tag) and not local.exclusion(tag)
                and (tag in FORMAL or win.LABEL.fullmatch(tag)), "Unexpected tag")
        guarded(batch,True)
        files = {f.name:local.identity(local.regular(f)) for f in batch.iterdir()}
        expected = set(BASE)
        if tag in FORMAL or tag == replica.TAG:
            expected.update((tx.PLAN,tx.SUMS,tx.ARCHIVE))
            if tag != replica.TAG:
                expected.add(tx.FRAMES)
            if tag == replica.TAG or FORMAL[tag] not in pre.TASKS:
                expected.update(RETAIN)
                if tag != replica.TAG:
                    expected.add("ANALYSIS.json")
        else:
            expected.update((local.PACKAGE,local.INVENTORY,local.SUMS))
        require(set(files)==expected, "Unclosed or foreign package "+tag)
        result[tag] = files
    return result


def retention(dest,plan,task,arm,token):
    proof = read(dest/ix.PERMIT)
    seal = read(dest/ix.FINISH)
    diagnostic = task == replica.TASK
    if diagnostic:
        replica.srv.check(proof,plan,task,arm)
        replica.srv.dependencies(proof,plan,proof["evidence"])
    else:
        scope.check_permit(proof,plan,task,arm)
        doc = OUT/task.lower()/"formal01"
        val = dest.parent/(task.lower()+"-val01")
        require(read(dest/"ANALYSIS.json")==dict(task=task,keep=proof["keep"],
                replay_sha256=pin(doc/"REPLAY.json"),closure_sha256=pin(doc/"ARCHIVE.json"),
                val_receipt_sha256=pin(val/local.RECEIPT),val_publication_sha256=pin(val/local.COMMITTED)),
                "VAL closure mismatch")
    saved = read(OUT/"resources/retention"/(("REPLICA" if diagnostic else task)+".json"))
    require(seal == saved["removal"] == read(dest/ix.PRIOR)
            and saved["status"]=="PASS_COMMITTED" and saved["receipt_sha256"]==token==proof["receipt_sha256"]
            and saved["transaction_sha256"]==pin(dest/ix.FINISH)
            and saved["archive_sha256"]==proof["package_sha256"]==pin_from_receipt(dest)
            and proof["index_update_sha256"]==pin(dest/local.COMMITTED)
            and seal["proof_sha256"]==pin(dest/ix.PROOF) and seal["audit_sha256"]==pin(dest/"AUDITED.json")
            and seal["permit_sha256"]==pin(dest/ix.PERMIT)
            and seal["files_before"]==pin(dest/"files.csv.before_retention"), "Unverified retention")
    names = set(proof["candidates"])
    require(0 < len(names)==len(proof["candidates"])==seal["removed"]
            and seal["removed"]+seal["retained"]==saved["verified_file_rows"]==len(plan["members"])
            and seal["logical_bytes"]==sum(m["bytes"] for m in plan["members"] if m["relative"] in names),
            "Retention count mismatch")
    with patch.object(ix,"SCHEMA",replica.SCHEMA if diagnostic else scope.SCHEMA):
        for item,state in ((ix.PROOF,"ROTATED"),("AUDITED.json","AUDITED")):
            ix.expected(read(dest/item),proof,plan,state)
    return names


def pin_from_receipt(dest):
    return read(dest/local.RECEIPT)["sha256"]


def server_bundle(root,dest,token):
    tag = dest.name
    task = FORMAL.get(tag,replica.TASK)
    plan = read(dest/tx.PLAN)
    diag = tag == replica.TAG
    upstream = task in pre.TASKS
    arm = replica.ARM if diag else (pre.TASKS | scope.TASKS)[task]["arm"]
    with ExitStack() as stack:
        if dual.enabled(task):
            stack.enter_context(dual.for_task(task))
            stack.enter_context(dual.storage())
        check = replica.verify if diag else member.verify
        receipt = check(dest,plan,task,arm)
        require(encoded(receipt)==load_bytes(dest/local.RECEIPT), "Changed remote receipt")
        if not diag:
            public = OUT/task.lower()/"formal01"
            evidence = read(public/"AUDIT.json")["archive"] if upstream else read(public/"ARCHIVE.json")
            require(evidence["receipt_sha256"]==token and
                    evidence["sha256" if upstream else "archive_sha256"]==receipt["sha256"], "Formal pin")
        absent = set() if upstream else retention(dest,plan,task,arm,token)
        name,tables = (replica.detail if diag else ix.entries)(root,dest,plan,receipt,absent)
        if upstream:
            tables[1][2][0]["original_roots"] = pre.original_roots(plan)
    n = len(plan["members"])
    meta = dict(kind="diagnostic" if diag else "upstream" if upstream else "downstream",
                restored=n,pt_crc=receipt["restored"] if diag else receipt["checkpoint_pt_members"],
                npz_crc=receipt.get("npz_crc_checked",0),local_crc_samples=0,
                removed=len(absent),resident=n-len(absent),
                removed_bytes=sum(r["bytes"] for r in plan["members"] if r["relative"] in absent))
    return name,tables,receipt,meta


def verify(root,dest):
    tag = dest.name
    marker = read(dest/local.COMMITTED)
    token = pin(dest/local.RECEIPT)
    require(marker["verified_receipt_sha256"]==token and marker["status"]=="PUBLISHED"
            and encoded(dict(marker,status="PREPARED"))==load_bytes(dest/local.JOURNAL)
            and set(marker["index_files"])==set(TABLES), "Unpublished package")
    for file in TABLES:
        link = marker["index_files"][file]
        require(pin(dest/(file+".before"))==link["before_sha256"]!=link["after_sha256"]
                and scope.is_sha(link["after_sha256"]), "Publication predecessor mismatch")
    if tag in FORMAL or tag == replica.TAG:
        name,tables,receipt,fields = server_bundle(root,dest,token)
    else:
        receipt,plan = local.verify(root,tag,token)
        require(not plan["exclusions"], "Exclusion in published package")
        name,tables = local.rows(root,dest,plan,receipt)
        fields = dict(kind="local",restored=1,pt_crc=0,npz_crc=0,
                      local_crc_samples=int(receipt["restore_sample"]["zip_crc"] is True),
                      removed=0,resident=0,removed_bytes=0)
    require(receipt["status"]=="VERIFIED" and marker["archive"]==name
            and marker["indexed_source_files"]==receipt["member_count"]==len(tables[0][2])
            and token==digest(encoded(receipt)), "Receipt and publication disagree")
    row = dict(package=tag,receipt_sha256=token,archive_sha256=receipt["sha256"],
               archive_bytes=receipt["archive_bytes"],member_bytes=receipt["uncompressed_bytes"],
               members=receipt["member_count"],**fields)
    return name,tables,row


def compare(root,expected):
    for file,key in TABLES.items():
        need = dict(expected[file])
        with (root/file).open(encoding="utf-8-sig",newline="") as stream:
            reader = csv.DictReader(stream,strict=True)
            require(len(reader.fieldnames)==len(set(reader.fieldnames)) and key in reader.fieldnames,"Header")
            for r in reader:
                if not r[key].replace(chr(92),"/").casefold().startswith(PREFIX):
                    continue
                entry = r[key],r.get("member","")
                require(need.pop(entry,None)==r,"Unknown, duplicate or changed "+file+" row")
        require(not need,"Missing index rows")


def audit(final=False):
    home = Path(os.environ["P7_ARCH"])
    root = home.parent.parent
    require(home==root/win.RUN, "Unexpected private directory")
    batches = home/local.BATCHES
    before = snapshot(batches)
    indexes = {k:pin(root/k) for k in TABLES}
    expected = {k:{} for k in TABLES}
    packages = []
    with patch.multiple(local,RUN=win.RUN,PRIVATE=win.LABEL,allowed=win.allowed),patch.object(ix,"RUN",win.RUN):
        for i,tag in enumerate(before,1):
            if tag in FORMAL or tag==replica.TAG or i%25==0:
                print("Verifying",i,tag,flush=True)
            name,tables,row = verify(root,batches/tag)
            packages.append(row)
            for file,key,records in tables:
                for r in records:
                    entry = name,r.get("member","")
                    require(entry not in expected[file] and r[key]==name, "Duplicate expected entry")
                    expected[file][entry] = {k:str(v) for k,v in r.items()}
    compare(root,expected)
    require(snapshot(batches)==before and indexes=={k:pin(root/k) for k in TABLES}, "Concurrent change")
    totals = {k:sum(r[k] for r in packages) for k in ("members","member_bytes","archive_bytes","restored",
              "pt_crc","npz_crc","local_crc_samples","removed","removed_bytes","resident")}
    require(len(expected["files.csv"])==totals["members"] and len(expected["index.csv"])==len(packages)>0,
            "Coverage mismatch")
    counts = dict(Counter(r["kind"] for r in packages))
    if final:
        from ..matrix import matrix
        rows = list(matrix())
        require(set(FORMAL)|{replica.TAG,"b04-cold01","d02-probe01"} <= before.keys()
                and all(r["status"]=="COMPLETE" for r in rows)
                and {r["task"] for r in rows if r["completed_slot"]}==set(FORMAL.values())
                and counts["upstream"]==3 and counts["downstream"]==len(scope.TASKS),"Open formal slot")
    return dict(status="PASS_WINDOWS_FINAL" if final else "INTERIM_ONLY",tables=indexes,
                package_counts=counts,total_packages=len(packages),totals=totals,
                index_scope="Phase 7 exact member and package rows only",packages=packages)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--final",action="store_true")
    args=cli.parse_args()
    result=audit(args.final)
    if args.final:
        dest=OUT/"delivery01"
        dest.mkdir(exist_ok=True)
        save_once(dest/"ARCHIVES.json",encoded(result))
    print(result["status"],result["package_counts"],result["totals"])
