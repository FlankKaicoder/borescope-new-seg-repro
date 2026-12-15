"""Read-only CPU exporter and exclusive, journalled release of a completed Phase 7 arm."""
import argparse
import json
import os
from pathlib import Path
import sys
import secrets

from scripts.pcss_phase6b.p00.archive import digest, encoded, exists, guarded, load_bytes, regular, require
from scripts.pcss_phase6b.rotation import server as old
from scripts.pcss_phase6b.rotation.transfer import send
from scripts.pcss_storage_r3 import remote_exact_unlink as r3
from . import scope, member


def assert_frozen(owned,plan,absent,deep=True):
    task=plan["task"]
    stop=scope.horizon(task)
    refs={m["relative"]:m for m in plan["members"]}
    scope.layout(owned,refs,absent)
    require(set(absent)<=set(scope.choices(plan,[])) and
            digest(load_bytes(owned.parents[1]/"CLAIM.json"))==plan["claim_sha256"],"Claim or protection changed")
    done_raw=load_bytes(owned/"DONE.json")
    d=json.loads(done_raw)
    require(digest(done_raw)==refs["DONE.json"]["sha256"] and d["status"]=="TRAIN_COMPLETE"
            and (d["stage"],d["arm"],d["seed"],d["effective_updates"],d["val_passes"],d["TEST"],d["amp_skips"])
            ==("formal",owned.name,plan["seed"],21*stop,4*stop//5,0,0),"Invalid endpoint")
    extension=scope.recovery(task,d)
    require(extension==scope.recovery(task,plan),"Recovery not bound to inventory")
    if extension is not None:
        scope.recovery_files(owned,extension)
    endpoint=d["endpoint"]
    for role in scope.ROLES:
        target=endpoint["best"][role]
        e=plan["protection"]["best"][role]
        require(target["epoch"]==e,"Best changed")
        for ref,epoch in ((target["checkpoint"],e),(endpoint["checkpoint"],stop)):
            name=scope.weight(epoch)
            require(ref["file"]==name and ref["sha256"]==refs[name]["sha256"],"Role changed")
    for name,expected in refs.items():
        if name in absent:
            continue
        if deep:
            require(scope.entry(owned,name,plan["base"])[0]==expected,"Member changed")
        else:
            s=regular(owned/name)
            require((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_nlink)==tuple(
                expected[k] for k in ("device","inode","bytes","mtime_ns","ctime_ns","nlink")),"File identity changed")
    return refs


def remove_one(owned,row,confirm):
    task=owned.parents[1].name
    allowed=set(scope.points(task)[1:-2])
    names={scope.weight(e) for e in allowed}|{f"predictions/{e:03d}_{r}.npz" for e in allowed for r in scope.ROLES}
    require(os.name=="posix" and row["relative"] in names and
            row["server_path"]==(owned/row["relative"]).as_posix(),"Outside intermediate checkpoint scope")
    parent,name=r3.parent_fd(row["server_path"])
    try:
        r3.hash_match(parent,name,row)
        r3.clear_uses(row)
        confirm()
        require(not r3.gpu(),"Busy GPU")
        r3.clear_uses(row)
        r3.stable_parent(parent,row["server_path"])
        r3.hash_match(parent,name,row)
        os.unlink(name,dir_fd=parent)
        os.fsync(parent)
        require(not exists(owned/row["relative"]),"Unconfirmed removal")
    finally:
        os.close(parent)


def logical_action(task, arm, plan, permit, pin, owned, *, apply, remove, ack, disk, sample):
    scope.check_permit(permit, plan, task, arm)
    require(pin == digest(encoded(permit)), "Unexpected permit digest")
    approved = permit["candidates"]
    dest = old.journal(owned, pin, apply)
    if apply:
        old.record(dest, "PERMIT.json", permit)
    require(load_bytes(dest/"PERMIT.json") == encoded(permit), "Unknown permit")
    refs = {m["relative"]:m for m in plan["members"]}
    absent = []
    for i, name in enumerate(approved):
        row = refs[name]
        path = dest / f"{i:02d}.removed.json"
        if exists(path):
            require(len(absent) == i and not exists(owned/name)
                    and load_bytes(dest/f"{i:02d}.intent.json") == encoded(row)
                    and load_bytes(path) == encoded({"permit_sha256":pin, "removed":row}),
                    "Inconsistent or noncontiguous journal")
            absent.append(name)
    require(apply or absent == approved, "Rotation is not fully committed")
    assert_frozen(owned, plan, absent)
    binding = json.loads(load_bytes(owned/"START.json"))["bindings"]
    extension=scope.recovery(task,plan)
    for e in sorted(scope.retained(plan["protection"])):
        sample(owned, scope.epoch_binding(binding,extension,e),
               json.loads(load_bytes(owned/f"checkpoints/E{e:03d}.receipt.json")))
    if apply:
        before = dest/"DISK_BEFORE.json"
        if not exists(before):
            old.record(dest, before.name, disk())
        for i, name in enumerate(approved):
            if name in absent:
                continue
            row = refs[name]
            require(row["relative"] == name and row["server_path"] == (owned/name).as_posix(),
                    "Noncanonical member")
            def confirm():
                old.record(dest, f"{i:02d}.intent.json", row)
                ack(dict(index=i, relative=name, permit_sha256=pin, nonce=secrets.token_hex(16)))
                assert_frozen(owned, plan, absent, deep=False)
            remove(owned, row, confirm)
            require(not exists(owned/name), "Unlink not observed")
            old.record(dest, f"{i:02d}.removed.json", {"permit_sha256":pin, "removed":row})
            absent.append(name)
        assert_frozen(owned, plan, absent)
    return dict(status="ROTATED" if apply else "AUDITED", schema=scope.SCHEMA, permit_sha256=pin,
                deleted=absent, protected=sorted(set(refs)-set(absent)),
                logical_bytes=sum(refs[n]["bytes"] for n in absent),
                disk_before=json.loads(load_bytes(dest/"DISK_BEFORE.json")), disk_after=disk())


def main():
    import fcntl
    cli=argparse.ArgumentParser()
    cli.add_argument("task")
    cli.add_argument("arm")
    cli.add_argument("action",choices=("freeze","stream","apply","audit"))
    cli.add_argument("--start",type=int,default=0)
    cli.add_argument("--permit-sha256")
    cli.add_argument("--trial",default="smoke01")
    cli.add_argument("--l1",type=int,default=1)
    args=cli.parse_args()
    task,arm=args.task,args.arm
    if arm=="pre":
        from . import pre
        pre.identity(task,args.trial,args.l1)
        require(args.action in ("freeze","stream"),"No upstream rotation")
        owned=Path(scope.ROOT)/task
        require(owned.resolve(strict=True)==owned,"Unexpected arm")
        guarded(owned,True)
        with old.lock(owned,False):
            if args.action=="freeze":
                result=pre.freeze(task,args.trial,args.l1)
                print(json.dumps({"result":result},separators=(",",":")),flush=True)
            else:
                plan=json.loads(sys.stdin.buffer.readline(4*1024*1024))["plan"]
                pre.expected(plan,task,arm)
                require(plan["l1"]==args.l1 and plan["trial"]==args.trial,"Gate mismatch")
                pre.stream(sys.stdout.buffer,owned,plan,args.start)
        return
    owned=Path(scope.address(task,arm))
    require(os.name=="posix" and owned.resolve(strict=True)==owned,"Canonical Linux arm required")
    guarded(owned,True)
    with old.lock(owned,False):
        if args.action=="freeze":
            result=scope.freeze(owned,task,arm,old.probe)
            result.update(type="complete",budget=scope.PIN,task=task,arm=arm)
            member.expected(result,task,arm)
        else:
            request=json.loads(sys.stdin.buffer.readline(4*1024*1024))
            plan=request["plan"]
            member.expected(plan,task,arm)
            require(plan["type"]=="complete","Not a finished arm")
            if args.action=="stream":
                assert_frozen(owned,plan,(),deep=False)
                send(sys.stdout.buffer,owned,plan["members"],args.start)
                assert_frozen(owned,plan,(),deep=False)
                return
            lock=Path(scope.ROOT)/"gpu.lock"
            guarded(lock)
            with lock.open("rb") as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
                require(not r3.gpu(),"GPU busy")
                r3.clear_uses()
                from scripts.pcss_phase7.architectures import dual
                if dual.enabled(task):
                    owned=dual.routed(owned)
                result=logical_action(task,arm,plan,request["permit"],args.permit_sha256,owned,
                        apply=args.action=="apply",remove=remove_one,ack=old.acknowledge,disk=r3.disk,sample=old.probe)
        print(json.dumps({"result":result},separators=(",",":")),flush=True)


if __name__=="__main__":
    from scripts.pcss_phase7.architectures import dual
    if len(sys.argv)>1 and dual.enabled(sys.argv[1]):
        with dual.for_task(sys.argv[1]), dual.storage(sys.modules[__name__]):
            main()
    else:
        main()
