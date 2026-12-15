"""Streaming verification of checkpoint and evaluation frames from the P6 transport."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

from scripts.pcss_phase6b.p00.archive import (CHUNK, digest, encoded, exists, guarded, load_bytes,
                                             require, stable, sums, save_once, output)
from scripts.pcss_phase6b.rotation.transfer import (ARCHIVE, PLAN, SUMS, RECEIPT, FRAMES, LIMIT,
                                                    header, marker, padded, pt_zip, take)
from . import scope


def segment_names(lo,hi):
    require(0<=lo<=hi<=200 and not lo%5 and not hi%5 and hi>0,"Segment bounds")
    leaves=[]
    for e in range(lo,hi+1,5):
        leaves.extend((scope.weight(e),f"checkpoints/E{e:03d}.receipt.json"))
        if e:
            leaves.append(f"val/epoch_{e:03d}.json")
            leaves.extend(f"val/{k}_{e:03d}_{j}.json" for j in scope.JOBS for k in ("begin","validation"))
            leaves.extend(f"predictions/{e:03d}_{r}.{s}" for r in scope.ROLES for s in ("json","npz"))
    return sorted(leaves)


def expected(plan,task,arm):
    if arm=='pre':
        from . import pre
        return pre.expected(plan,task,arm)
    base=scope.address(task,arm)
    require(plan["base"]==base and plan["task"]==task and plan["arm"]==arm and
            plan["budget"]==scope.PIN and plan["seed"]==scope.TASKS[task]["seed"] and
            scope.is_sha(plan["claim_sha256"]),"Archive scope")
    if plan["type"]=="segment":
        lo,hi=plan["lo"],plan["hi"]
        require(hi<=scope.horizon(task) and hi-lo<=50 and scope.is_sha(plan["authorization"]),
                "Out of range or unbound segment")
        names=segment_names(lo,hi)
    elif plan["type"]=="closure":
        names=sorted(scope.LOGS)
    else:
        require(plan["type"]=="complete","Unknown archive")
        scope.inventory_check(plan,task,arm)
        names=scope.names(task)
    require(names==[m["relative"] for m in plan["members"]],"Publication membership")
    keys=set()
    for row in plan["members"]:
        key=(row["device"],row["inode"])
        require(key not in keys and row["server_path"]==base+"/"+row["relative"]=="/"+row["member"]
                and row["nlink"]==1 and scope.is_sha(row["sha256"]) and 0<row["bytes"]<LIMIT,
                "Invalid member")
        keys.add(key)
    return names


def verify(dest,plan,task,arm):
    names=expected(plan,task,arm)
    index=load_bytes(dest/SUMS)
    require(index==sums(plan) and load_bytes(dest/PLAN)==encoded(plan),"Inventory changed")
    n_pt=n_npz=0
    with stable(dest/ARCHIVE) as (file,info):
        pin=hashlib.file_digest(file,"sha256").hexdigest()
        file.seek(0)
        with gzip.GzipFile(fileobj=file,mode="rb") as raw:
            for row in plan["members"]:
                require(take(raw,512)==header(row),"Member header mismatch")
                h=hashlib.sha256()
                name=row["relative"]
                with tempfile.TemporaryFile(dir=dest) as copy:
                    left=row["bytes"]
                    while left:
                        block=take(raw,min(CHUNK,left))
                        left-=len(block)
                        h.update(block)
                        copy.write(block)
                    copy.flush()
                    copy.seek(0)
                    require(h.hexdigest()==hashlib.file_digest(copy,"sha256").hexdigest()==row["sha256"],
                            "Member and restored identity differ")
                    if name.endswith((".pt",".npz")):
                        with zipfile.ZipFile(copy) as z:
                            require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),"ZIP CRC")
                            if name.endswith(".pt"):
                                if arm=="pre":
                                    from . import pre
                                    count=pre.pt_zip(z,task,name)
                                else:
                                    count=pt_zip(z)
                                require(count>0,"Empty checkpoint")
                                n_pt+=1
                            else:
                                require("receipt.npy" in z.namelist() and
                                        all(k.endswith(".npy") and "/" not in k for k in z.namelist()),"NPZ")
                                n_npz+=1
                    require(take(raw,padded(row["bytes"]))==bytes(padded(row["bytes"])),"TAR member padding")
            tail=marker(raw.tell())
            require(raw.read(len(tail)+1)==tail,"Gzip tail or extra TAR member")
    frames=[json.loads(line) for line in load_bytes(dest/FRAMES).splitlines()]
    require(len(frames)==len(names),"Frame ledger length")
    with stable(dest/ARCHIVE) as (f,_):
        for i,r in enumerate(frames):
            require(r["position"]==i and 0<r["size"]<LIMIT and digest(take(f,r["size"]))==r["sha256"],
                    "Compressed frame")
        require(gzip.decompress(f.read())==tail,"Trailer")
    require(n_pt==sum(s.endswith(".pt") for s in names) and n_npz==sum(s.endswith(".npz") for s in names),
            "Incomplete recovery")
    return dict(status="VERIFIED",schema=plan.get("schema",scope.SCHEMA),stage=plan["type"],server_base=plan["base"],
        archive=ARCHIVE,sha256=pin,archive_bytes=info["bytes"],member_count=len(names),checkpoint_pt_members=n_pt,
        uncompressed_bytes=sum(r["bytes"] for r in plan["members"]),npz_crc_checked=n_npz,
        remote_inventory_sha256=digest(encoded(plan)),remote_member_manifest_sha256=digest(index),
        frames_sha256=digest(load_bytes(dest/FRAMES)),server_torch_cpu_epochs=plan["torch_cpu_epochs"])


def recover(dest,plan,receipt,out,selected=None):
    expected(plan,plan["task"],plan["arm"])
    require(receipt["remote_inventory_sha256"]==digest(encoded(plan)) and
            receipt["frames_sha256"]==digest(load_bytes(dest/FRAMES)) and
            not out.is_relative_to(dest) and out.resolve()==out,"Unbound archive restore")
    out.mkdir(exist_ok=True,parents=True)
    guarded(out,True)
    frames=[json.loads(line) for line in load_bytes(dest/FRAMES).splitlines()]
    recovered={}
    with stable(dest/ARCHIVE) as (file,meta):
        require(hashlib.file_digest(file,"sha256").hexdigest()==receipt["sha256"],"Changed archive")
        file.seek(0)
        for i,(row,frame) in enumerate(zip(plan["members"],frames,strict=True)):
            name=row["relative"]
            require(frame["position"]==i and 0<frame["size"]<LIMIT,"Frame geometry")
            if (selected is None and name.endswith(".pt")) or (selected is not None and name not in selected):
                file.seek(frame["size"],1)
                continue
            block=take(file,frame["size"])
            require(digest(block)==frame["sha256"],"Frame changed")
            raw=gzip.decompress(block)
            n=row["bytes"]
            require(raw[:512]==header(row) and raw[512+n:]==bytes(padded(n)) and
                    digest(raw[512:512+n])==row["sha256"],"Recovered identity")
            path=out/name
            path.parent.mkdir(parents=True,exist_ok=True)
            save_once(path,raw[512:512+n])
            require(digest(load_bytes(path))==row["sha256"],"Recovered file verification")
            recovered[name]=row["sha256"]
    if selected is not None:
        require(set(selected)==set(recovered),"Missing selected state")
    return recovered
