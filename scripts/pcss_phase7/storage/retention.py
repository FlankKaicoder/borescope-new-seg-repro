"""Read back a closed P7 transaction and export only aggregate, path-free metadata."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

from scripts.pcss_phase6b.p00.archive import BATCHES, COMMITTED, digest, encoded, load_bytes, require, save_once, stable
from scripts.pcss_phase6b.rotation import indexing as ix, transfer as tx
from ..local_archive import RUN
from ..preflight import OUT
from . import scope,replica_server


def readback(task):
    private=Path(os.environ["P7_ARCH"])
    root=private.parent.parent
    require(private==root/RUN and (task in scope.TASKS or task=="REPLICA"),"Only known completed transactions")
    replica=task=="REPLICA"
    package="a02-replica01" if replica else task.lower()+"-formal01"
    dest=private/BATCHES/package
    def doc(name):
        return json.loads(load_bytes(dest/name))
    def sha(name):
        return digest(load_bytes(dest/name))
    plan,receipt=doc(tx.PLAN),doc(tx.RECEIPT)
    commit,permit,proof,audit,finish=map(doc,(COMMITTED,ix.PERMIT,ix.PROOF,"AUDITED.json",ix.FINISH))
    require(sha(tx.PLAN)==receipt["remote_inventory_sha256"]==permit["plan_sha256"] and
            sha(tx.RECEIPT)==permit["receipt_sha256"]==commit["verified_receipt_sha256"] and
            permit["index_update_sha256"]==sha(COMMITTED) and finish["proof_sha256"]==sha(ix.PROOF) and
            finish["audit_sha256"]==sha("AUDITED.json") and finish["permit_sha256"]==sha(ix.PERMIT) and
            receipt["sha256"]==permit["package_sha256"] and receipt["member_count"]==len(plan["members"]),
            "Closure integrity")
    if replica:
        replica_server.check(permit,plan,replica_server.TASK,replica_server.ARM)
        replica_server.dependencies(permit,plan,permit["evidence"])
        holds=sorted(permit["keep"])
    else:
        from ..architectures import dual
        if dual.enabled(task):
            with dual.for_task(task),dual.storage():
                scope.check_permit(permit,plan,task,plan["arm"])
        else:
            scope.check_permit(permit,plan,task,plan["arm"])
        holds=sorted(scope.retained(plan["protection"])|set(permit["keep"]))
        require(json.loads(load_bytes(OUT/task.lower()/"formal01/ARCHIVE.json"))["receipt_sha256"]==
                sha(tx.RECEIPT),"Formal archive receipt")
    with stable(dest/receipt["archive"]) as (stream,meta):
        require(hashlib.file_digest(stream,"sha256").hexdigest()==receipt["sha256"] and
                meta["bytes"]==receipt["archive_bytes"],"Missing archive")
    removed=set(permit["candidates"])
    rows={m["relative"]:m for m in plan["members"]}
    require(removed and len(removed)==len(permit["candidates"])==finish["removed"] and removed<set(rows)
            and len(rows)-len(removed)==finish["retained"],"Deletion count")
    for ev,state in ((proof,"ROTATED"),(audit,"AUDITED")):
        require(ev["status"]==state and ev["deleted"]==permit["candidates"] and
                ev["protected"]==sorted(set(rows)-removed) and ev["permit_sha256"]==sha(ix.PERMIT) and
                ev["logical_bytes"]==finish["logical_bytes"]==sum(rows[r]["bytes"] for r in removed),
                "Exact deletion acknowledgement")
    package_path=(dest/receipt["archive"]).relative_to(root).as_posix()
    require(commit["archive"]==package_path and commit["indexed_source_files"]==len(rows),"Package index")
    with (root/"files.csv").open(encoding="utf-8-sig",newline="") as f:
        actual=[row for row in csv.DictReader(f,strict=True) if row["archive"]==package_path]
    by_name={m["member"]:m for m in rows.values()}
    require(len(actual)==len(rows)==len({r["member"] for r in actual}),"Global file index")
    for row in actual:
        m=by_name[row["member"]]
        require(row["server_path"]==m["server_path"] and int(row["bytes"])==m["bytes"] and
                row["sha256"]==m["sha256"] and row["server_status"]==(
                "DELETED" if m["relative"] in removed else "RESIDENT"),"Windows member mismatch")
    with (root/"index.csv").open(encoding="utf-8-sig",newline="") as f:
        summary=[r for r in csv.DictReader(f,strict=True) if r["package"]==package_path]
    require(len(summary)==1 and summary[0]["sha256"]==receipt["sha256"] and
            int(summary[0]["files"])==len(rows),"Windows package index")
    disks={}
    for k,label in [("/","system"),("/root/autodl-tmp","data")]:
        before=proof["disk_before"][k]
        after=proof["disk_after"][k]
        require(before["device"]==after["device"]==audit["disk_after"][k]["device"],"Mount changed")
        disks[label]=dict(before=before["available_bytes"],after=after["available_bytes"],
                          change=after["available_bytes"]-before["available_bytes"],
                          audit=audit["disk_after"][k]["available_bytes"])
    result=dict(task=task,status="PASS_COMMITTED",archive_members=len(rows),archive_bytes=receipt["archive_bytes"],
                archive_sha256=receipt["sha256"],receipt_sha256=sha(tx.RECEIPT),transaction_sha256=sha(ix.FINISH),
                held_states=[s.split("/",1)[1].removesuffix(".pt") for s in holds] if replica else holds,
                disk_bytes=disks,removed_types=dict(Counter(Path(n).suffix[1:] for n in removed)),
                removal=finish,verified_file_rows=len(actual))
    dest=OUT/"resources"/"retention"
    dest.mkdir(exist_ok=True,parents=True)
    save_once(dest/(task+".json"),encoded(result))
    print(task,len(removed),finish["logical_bytes"],disks)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tasks",nargs="+")
    for task in cli.parse_args().tasks:
        readback(task)
