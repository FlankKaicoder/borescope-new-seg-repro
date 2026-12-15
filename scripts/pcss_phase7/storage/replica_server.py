"""Phase 7 historical diagnostic replicas only. The remote interface has no path argument."""
import argparse
import json
import os
from pathlib import Path
import secrets
import sys

from scripts.pcss_phase6b.p00.archive import digest,encoded,exists,guarded,load_bytes,regular,require
from scripts.pcss_phase6b.rotation import server as prev
from scripts.pcss_phase6b.rotation.scope import entry,is_sha
if os.name=='posix':
    from scripts.pcss_storage_r3 import remote_exact_unlink as r3
from . import replica_plan as roster

ROOT=Path(roster.ROOT)
SCHEMA=roster.SCHEMA
TASK,ARM="diagnostics","replicas"
EVIDENCE="DEPENDENCIES.json"


def specs():
    for group in roster.SPECS:
        require(load_bytes(ROOT/group/"spec.json")==roster._bindings(group)[0],"Diagnostic specification changed")


def expected(plan,task,arm):
    static=roster.roster()
    require((task,arm)==(TASK,ARM) and plan["schema"]==SCHEMA and plan["base"]==roster.ROOT
            and plan["protection"]==[m["relative"] for m in static if m["protect"]]
            and plan["inventory"]==roster._manifest(static)["inventory_sha256"],"Replica scope")
    seen=set()
    for row,ref in zip(plan["members"],static,strict=True):
        key=row["device"],row["inode"]
        require(all(row[k]==ref[k] for k in ("relative","server_path","bytes","sha256"))
                and "/"+row["member"]==ref["server_path"] and key not in seen and row["nlink"]==1
                and 0<=int(row["mode"],8)<=0o777 and row["allocated_bytes"]>0,"Foreign replica")
        seen.add(key)


def choices(plan,keep):
    expected(plan,TASK,ARM)
    names=[row["relative"] for row in plan["members"]]
    require(keep==sorted(set(keep)) and set(plan["protection"])<=set(keep)<set(names),"Invalid holds")
    return [name for name in names if name not in keep]


def check(permit,plan,task,arm):
    expected(plan,task,arm)
    require(permit["schema"]==SCHEMA and permit["base"]==roster.ROOT and permit["dependencies_closed"] is True
            and permit["plan_sha256"]==digest(encoded(plan)) and permit["candidates"]==choices(plan,permit["keep"])
            and all(is_sha(permit[k]) for k in ("receipt_sha256","package_sha256","index_update_sha256",
                                               "dependencies_sha256")),"Invalid replica approval")


def dependencies(permit,plan,proof):
    require(digest(encoded(proof))==permit["dependencies_sha256"],"Missing dependency freeze")
    inputs=proof["inputs"]
    require(set(inputs)=={"A01","A02_HISTORY","A03_SPATIAL"},"Not all diagnostic jobs are closed")
    chosen=roster.select(roster._manifest(roster.roster()),inputs,keep=proof["additional_holds"])
    require(encoded(proof["selection"])==encoded(chosen) and chosen["candidates"]==permit["candidates"] and
            sorted(chosen["protected"])==permit["keep"] and set(inputs)==set(proof["receipts"])
            and all(files and all(is_sha(pin) for pin in files) for files in proof["receipts"].values()),
            "Attempt to release a live dependency")
    require(plan["inventory"]==chosen["inventory_sha256"],"Replica plan changed")


def frozen(plan,absent,deep=True):
    specs()
    for row in plan["members"]:
        name=row["relative"]
        if name in absent:
            require(not exists(ROOT/name),"Unexpected replacement")
        elif deep:
            require(entry(ROOT,name,str(ROOT))[0]==row,"Replica identity changed")
        else:
            s=regular(ROOT/name)
            require((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_nlink)==tuple(
                row[k] for k in ("device","inode","bytes","mtime_ns","ctime_ns","nlink")),"Replica modified")


def rotate(plan,permit,pin,proof,apply):
    check(permit,plan,TASK,ARM)
    dependencies(permit,plan,proof)
    require(pin==digest(encoded(permit)),"Unrecognized approval")
    dest=ROOT/"replica_rotation"/pin
    for folder in (dest.parent,dest):
        if apply:
            folder.mkdir(exist_ok=True,mode=0o700)
        guarded(folder,True)
    for name,obj in (("PERMIT.json",permit),(EVIDENCE,proof)):
        if apply:
            prev.record(dest,name,obj)
        require(load_bytes(dest/name)==encoded(obj),"Missing rotation record")
    refs={m["relative"]:m for m in plan["members"]}
    absent=[]
    for i,name in enumerate(permit["candidates"]):
        if exists(dest/f"{i:02d}.removed.json"):
            require(len(absent)==i and load_bytes(dest/f"{i:02d}.intent.json")==encoded(refs[name])
                    and load_bytes(dest/f"{i:02d}.removed.json")==encoded(dict(pin=pin,row=refs[name])),
                    "Broken replica journal")
            absent.append(name)
    require(apply or absent==permit["candidates"],"Incomplete release")
    frozen(plan,absent)
    if apply:
        if not exists(dest/"DISK_BEFORE.json"):
            prev.record(dest,"DISK_BEFORE.json",r3.disk())
        for i,name in enumerate(permit["candidates"]):
            if name in absent:
                continue
            row=refs[name]
            require(name not in permit["keep"] and row["server_path"]==(ROOT/name).as_posix(),"Not approved")
            parent,leaf=r3.parent_fd(row["server_path"])
            try:
                r3.hash_match(parent,leaf,row)
                r3.clear_uses(row)
                prev.record(dest,f"{i:02d}.intent.json",row)
                prev.acknowledge(dict(index=i,relative=name,permit_sha256=pin,nonce=secrets.token_hex(16)))
                frozen(plan,absent,deep=False)
                require(not r3.gpu(),"GPU occupied")
                r3.clear_uses(row)
                r3.stable_parent(parent,row["server_path"])
                r3.hash_match(parent,leaf,row)
                os.unlink(leaf,dir_fd=parent)
                os.fsync(parent)
                require(not exists(ROOT/name),"Unconfirmed unlink")
                prev.record(dest,f"{i:02d}.removed.json",dict(pin=pin,row=row))
                absent.append(name)
            finally:
                os.close(parent)
        frozen(plan,absent)
    return dict(status="ROTATED" if apply else "AUDITED",schema=SCHEMA,permit_sha256=pin,
                deleted=absent,protected=sorted(set(refs)-set(absent)),logical_bytes=sum(refs[n]["bytes"] for n in absent),
                disk_before=json.loads(load_bytes(dest/"DISK_BEFORE.json")),disk_after=r3.disk())


def main():
    import fcntl
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","apply","audit"])
    p.add_argument("--permit-sha256")
    args=p.parse_args()
    guarded(ROOT,True)
    with prev.lock(ROOT,False):
        if args.action=="freeze":
            specs()
            members=roster.roster()
            result=dict(schema=SCHEMA,base=str(ROOT),inventory=roster._manifest(members)["inventory_sha256"],
                        protection=[m["relative"] for m in members if m["protect"]],
                        members=[entry(ROOT,m["relative"],str(ROOT))[0] for m in members])
            expected(result,TASK,ARM)
        else:
            req=json.loads(sys.stdin.buffer.readline(2**21))
            guarded(ROOT/"gpu.lock")
            with (ROOT/"gpu.lock").open("rb") as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
                require(not r3.gpu(),"GPU occupied")
                r3.clear_uses()
                result=rotate(req["plan"],req["permit"],args.permit_sha256,req["permit"]["evidence"],args.action=="apply")
        print(json.dumps(dict(result=result),separators=(",",":")),flush=True)


if __name__=="__main__":
    main()
