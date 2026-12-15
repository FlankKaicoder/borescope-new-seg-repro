"""Rebuild a verified P7 replica TAR from byte-identical Windows members and remote headers."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

from scripts.pcss_phase6b.p00 import archive as p00
from scripts.pcss_phase6b.p00.archive import (BATCHES,COMMITTED,digest,encoded,exists,load_bytes,require,
                                              revisions,save_once,stable,sums)
from scripts.pcss_phase6b.rotation import indexing as ix,windows,transfer as tx
from scripts.pcss_phase6b.rotation.scope import ARCHIVE
from ..local_archive import RUN,allowed
from ..publish import env,PY,remote
from ..preflight import OUT
from . import replica_server as srv,replica_plan as roster
from .replica_server import TASK,ARM,SCHEMA
from .client import publish

TAG="a02-replica01"
SOURCE="src_rep04"
SOURCE_SHA="fd075703965d60400f66bd83d3f0c562b8cdab1842bdaa05ebdfd5e820d764b0"
entries=ix.entries


def command(args,action):
    require(action in ("freeze","apply","audit"),"Unknown replica operation")
    return (f"set -eu; umask 077; {env(SOURCE)}; export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1; "
            f"echo '{SOURCE_SHA}  source.tgz' | sha256sum --quiet -c -; "
            f"exec {PY} -B -u -m scripts.pcss_phase7.storage.replica_server {action}")


def detail(*args):
    name,tables=entries(*args)
    tables[1][2][0]["kind"]="DIAGNOSTIC_REPLICAS"
    return name,tables


def build(private,dest,plan,inv):
    srv.expected(plan,TASK,ARM)
    require(plan["inventory"]==inv["inventory_sha256"],"Different local copies")
    with p00.output(dest/ARCHIVE) as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0,compresslevel=2) as tar:
        for row,source in zip(plan["members"],inv["members"],strict=True):
            tar.write(tx.header(row))
            h=hashlib.sha256()
            with stable(private/source["member"]) as (stream,info):
                require(info["bytes"]==row["bytes"],"Local copy size mismatch")
                while chunk:=stream.read(2**20):
                    h.update(chunk)
                    tar.write(chunk)
            require(h.hexdigest()==row["sha256"],"Replica mismatch")
            tar.write(bytes(tx.padded(row["bytes"])))
        tar.write(tx.marker(tar.tell()))


def verify(dest,plan,task,arm):
    srv.expected(plan,task,arm)
    require(load_bytes(dest/tx.SUMS)==sums(plan) and load_bytes(dest/tx.PLAN)==encoded(plan),"Manifest changed")
    storage={}
    with stable(dest/ARCHIVE) as (stream,info):
        pin=hashlib.file_digest(stream,"sha256").hexdigest()
        stream.seek(0)
        with gzip.GzipFile(fileobj=stream,mode="rb") as tar:
            for row in plan["members"]:
                require(tx.take(tar,512)==tx.header(row),"Archive header changed")
                left=row["bytes"]
                with tempfile.TemporaryFile(dir=dest) as copy:
                    while left:
                        part=tx.take(tar,min(left,2**20))
                        copy.write(part)
                        left-=len(part)
                    copy.seek(0)
                    require(hashlib.file_digest(copy,"sha256").hexdigest()==row["sha256"],"Readback changed")
                    with zipfile.ZipFile(copy) as z:
                        require(z.testzip() is None,"Archive CRC")
                        storage[row["relative"]]=tx.pt_zip(z)
                n=tx.padded(row["bytes"])
                require(tx.take(tar,n)==bytes(n),"TAR padding")
            marker=tx.marker(tar.tell())
            require(tar.read(len(marker)+1)==marker,"Missing trailer or unexpected data")
    require(len(storage)==31,"Missing replica")
    return dict(status="VERIFIED",schema=SCHEMA,archive=ARCHIVE,sha256=pin,archive_bytes=info["bytes"],
                uncompressed_bytes=sum(m["bytes"] for m in plan["members"]),storage_counts=storage,
                member_count=len(storage),restored=len(storage),remote_inventory_sha256=digest(encoded(plan)),
                remote_member_manifest_sha256=digest(sums(plan)))


def seal(root,private,dest):
    inv=roster.inventory(private)
    if not exists(dest/tx.PLAN):
        plan=json.loads(remote(command(None,"freeze")))["result"]
        srv.expected(plan,TASK,ARM)
        save_once(dest/tx.PLAN,encoded(plan))
    plan=json.loads(load_bytes(dest/tx.PLAN))
    save_once(dest/tx.SUMS,sums(plan))
    if not exists(dest/ARCHIVE):
        build(private,dest,plan,inv)
    receipt=verify(dest,plan,TASK,ARM)
    save_once(dest/tx.RECEIPT,encoded(receipt))
    pin=digest(encoded(receipt))
    with ix.exclusive(root,dest):
        publish(root,dest,plan,receipt,pin)
    return dict(receipt=pin,archive=receipt["sha256"],bytes=receipt["archive_bytes"],restored=receipt["restored"])


def closed_set(private):
    """Only the three completed TRAIN diagnostics can close the dependencies."""
    paths={
        "A01":("a01/probe02/AUDIT.json",[("a01/probe02","DONE.json")]),
        "A02_HISTORY":("a02/history01/SUMMARY.json",[(f"a02/hist{s}_01","A02.json") for s in (42,142)]),
        "A03_SPATIAL":("a03/SPATIAL.json",[("a03/spatial01","SPATIAL.json")]),
    }
    root=private.parent.parent
    inputs,receipts={},{}
    for label,(report,assets) in paths.items():
        base=OUT/report
        doc=inputs[label]=json.loads(load_bytes(base))
        roster._closed(label,doc)
        if label=="A01":
            require(doc["scored_probes"]==240-len(doc["flagged"]["NO_PCA64"]) and doc["probes"]==240,
                    "A01 readout coverage")
            pins=[doc["source"]]
            tables=doc["tables"]
        elif label=="A02_HISTORY":
            from ..stages.reduce import reduce
            from tools.exp18.common import digest as semantic
            decision=reduce([private/x/y for x,y in assets],"history")
            require(decision==json.loads(load_bytes(base.with_name("D01_GATE.json")))
                    and semantic(decision)==doc["gate_digest"],"Historical window mismatch")
            pins=[doc["inputs"][s]["receipt"] for s in ("42","142")]
            tables={k:v["sha256"] for k,v in doc["tables"].items()}
        else:
            pins=[doc["proof"]]
            tables={"spatial":doc["csv"]}
        for name,pin in tables.items():
            require(digest(load_bytes(base.with_name(name+".csv")))==pin,"Altered public diagnostic")
        checks=receipts[label]=[]
        for (folder,filename),pin in zip(assets,pins,strict=True):
            require(digest(load_bytes(private/folder/filename))==pin,"Private receipt missing")
            tag=folder.replace("/","-").replace("_","-")
            target=private/BATCHES/tag
            checkpoint=digest(load_bytes(target/p00.RECEIPT))
            receipt,inv=p00.verify(root,tag,checkpoint)
            require(inv["sources"]==[folder] and not inv["exclusions"] and
                    inv==p00.freeze(private,tag,[folder]),"Closed diagnostic changed")
            package,items=p00.rows(root,target,inv,receipt)
            commit=load_bytes(target/COMMITTED)
            proof=json.loads(commit)
            require(proof["archive"]==package and proof["status"]=="PUBLISHED" and
                    proof["verified_receipt_sha256"]==checkpoint and
                    proof["indexed_source_files"]==len(inv["members"]) and
                    load_bytes(target/p00.JOURNAL)==encoded(dict(proof,status="PREPARED")) and
                    all(a==b for a,b in revisions(root,package,items).values()),"Unpublished diagnostic")
            checks.extend([checkpoint,digest(commit)])
    selection=roster.select(roster.inventory(private),inputs)
    return dict(inputs=inputs,receipts=receipts,selection=selection,additional_holds=[])


def control(args,root,private,dest):
    require(srv.is_sha(args.pin),"Explicit SHA required")
    if args.action=="permit":
        plan,receipt=ix.verified(dest,TASK,ARM,args.pin)
        publish(root,dest,plan,receipt,args.pin)
        proof=closed_set(private)
        approved=proof["selection"]
        require(not exists(dest/ix.PRIOR) and approved["candidates"],"Closed or empty transfer")
        permit=dict(schema=SCHEMA,base=plan["base"],receipt_sha256=args.pin,package_sha256=receipt["sha256"],
                    index_update_sha256=digest(load_bytes(dest/COMMITTED)),plan_sha256=digest(encoded(plan)),
                    keep=sorted(approved["protected"]),candidates=approved["candidates"],dependencies_closed=True,
                    dependencies_sha256=digest(encoded(proof)),evidence=proof)
        srv.check(permit,plan,TASK,ARM)
        srv.dependencies(permit,plan,proof)
        save_once(dest/ix.PERMIT,encoded(permit))
        return dict(permit=digest(encoded(permit)),members=len(permit["candidates"]),
                    bytes=approved["candidate_bytes"],holds=permit["keep"])
    args.permit_sha256=args.pin
    applying=args.action=="apply"
    plan,permit,receipt=ix.approved(root,dest,TASK,ARM,args.pin,applying)
    if applying:
        require(encoded(permit["evidence"])==encoded(closed_set(private)),"Closure changed")
    result=windows.remote_check(args,dest,plan,permit,applying)
    if applying:
        if not exists(dest/ix.PROOF):
            save_once(dest/ix.PROOF,encoded(result))
        ix.expected(json.loads(load_bytes(dest/ix.PROOF)),permit,plan,"ROTATED")
        return dict(members=len(result["deleted"]),bytes=result["logical_bytes"],
                    before=result["disk_before"],after=result["disk_after"])
    return ix.confirm(root,dest,plan,receipt,permit,result)


def run(args):
    private=Path(os.environ["P7_ARCH"])
    root=private.parent.parent
    require(private==root/RUN,"Unexpected Windows root")
    new=args.action=="archive" and not exists(private/BATCHES/TAG)
    _,dest=p00.paths(root,TAG,create=new)
    if args.action=="archive":
        return seal(root,private,dest)
    args.index_root=root
    with ix.exclusive(root,dest):
        return control(args,root,private,dest)


def execute(args):
    with patch.multiple(p00,RUN=RUN,allowed=allowed),patch.multiple(ix,RUN=RUN,SCHEMA=SCHEMA,entries=detail,
            verify_archive=verify,check_permit=srv.check),patch.object(windows,"command",command):
        return run(args)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("archive","permit","apply","confirm"))
    p.add_argument("--pin")
    print(json.dumps(execute(p.parse_args())))
