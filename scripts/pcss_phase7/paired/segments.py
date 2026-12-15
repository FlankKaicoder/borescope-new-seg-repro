"""Recover the exact D01/D03 child POOL receipts named by a session's immutable supplier ledger."""
import json
import re

from scripts.pcss_phase6b.p00.archive import digest,load_bytes,require,save_once
from ..stages.inputs import REPLAY


def segments(task,doc,smoke):
    n=5 if smoke else 200
    native,plan=REPLAY[42]
    require(task in ("D01","D03") and doc["task"]==task and doc["status"]=="PASS" and
            doc["native"]==native and doc["plan"]==plan,"Paired supplier identity")
    rows=doc["segments"]
    require(1<=len(rows)<=2 and 1<=rows[0]["first"]<=n and
            (not smoke or rows[0]["first"]==1),"Invalid segment count or onset")
    first=rows[0]["first"]
    result={}
    for i,row in enumerate(rows):
        active=task=="D03" or first<80
        last=min(79,n) if task=="D01" and active else n
        name=f"b{i:02d}"
        require(row["name"]==name and re.fullmatch("[a-f0-9]{64}",row["sha256"]) and
                row["arm"]==("pcss" if active else "j1") and row["first"]==first<=last==row["last"],
                "Unapproved segment or window")
        result[name+"/POOL.json"]=row
        first=last+1
    require(first==n+1,"Incomplete supply")
    return result


def check(task,root,smoke):
    top=load_bytes(root/"POOL.json")
    require(json.loads(load_bytes(root.parent/"FINISHED.json"))["pool"]==digest(top),"Supplier digest")
    for suffix,item in segments(task,json.loads(top),smoke).items():
        raw=load_bytes(root/suffix)
        doc=json.loads(raw)
        require(digest(raw)==item["sha256"] and doc["manifest"]==REPLAY[42][0] and doc["recipe"]=="A0"
                and doc["seed"]==42 and doc["arm"]==item["arm"] and doc["last_epoch"]==item["last"]
                and doc["plan_sha"]==(REPLAY[42][1] if item["arm"]=="pcss" else None),"Child pool changed")


def smoke_children(task,folder,dest):
    require(re.fullmatch(task+r"/smoke[0-9]{2}/(?:pcss|j0)",folder),"Unknown smoke")
    path="run/s01/in/"
    root=dest/path
    manifest=segments(task,json.loads(load_bytes(root/"POOL.json")),True)
    from ..publish import remote,P7
    for suffix,item in manifest.items():
        src=f"{P7}/{folder}/{path}{suffix}"
        data=remote(f'set -eu; test -f {src}; test "$(readlink -f {src})" = {src}; cat {src}')
        require(digest(data)==item["sha256"],"Child receipt transfer")
        target=root/suffix
        target.parent.mkdir(exist_ok=True)
        save_once(target,data)
    check(task,root,True)
