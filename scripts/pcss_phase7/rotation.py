"""Fourth retention pass. Only P6 intermediate NPZ with independently recovered local copies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import sys

from scripts.pcss_phase6b.p00.archive import (digest,encoded,exists,guarded,identity,load_bytes,require,
    save_once,stable,index_lock,replace_if_stable)
from scripts.pcss_phase6b.rotation.scope import inventory_check,weight,EPOCHS,retained,ROLES
from scripts.pcss_phase6b.rotation.transfer import ARCHIVE,PLAN,RECEIPT
from scripts.pcss_phase6b.rotation import scope

HERE=Path(__file__).resolve().parents[2]
DEP=HERE/"results/pcss_phase7/p00/dependencies.json"
BASE=Path("/root/p7_20261215")
ARMS=("j0","j0","j0","j1","pcss","j0","j1","pcss")


def targets(arms):
    dep=json.loads(load_bytes(DEP))
    require(dep["status"]=="PASS_DEPENDENCIES" and len(arms)==8,"Dependencies")
    allrows=[]
    for i,(arm,plan) in enumerate(zip(ARMS,arms,strict=True),1):
        task=f"T{i:02}"
        inventory_check(plan,task,arm)
        pinned=dep["prior_arms"][task]
        require(digest(encoded(plan))==pinned["inventory"],"Inventory digest")
        keep=pinned["checkpoints"]
        protected=set(pinned["prediction_epochs"])
        require({5,40,50,80,100,120,150,175,180,185,190,195,200}<=protected and
                retained(plan["protection"])-{0}<=protected and set(keep)<={weight(e) for e in EPOCHS},
                "Recovery, mechanism or endpoint protection")
        unused={f"predictions/{e:03d}_{role}.npz" for e in EPOCHS[1:] if e not in protected for role in ROLES}
        rows=[r for r in plan["members"] if r["relative"] in unused]
        require(len(rows)==len(unused) and all(m["sha256"]==keep[m["relative"]] for m in plan["members"]
                if m["relative"] in keep),"Protection drift")
        allrows.extend(rows)
    require(len({(r["device"],r["inode"]) for r in allrows})==len(allrows)>0,"Duplicate file identity")
    return allrows


def absent(plan,approved):
    key=plan["base"].split("/")[-3]
    keep=json.loads(load_bytes(DEP))["prior_arms"][key]["checkpoints"]
    return [m["relative"] for m in plan["members"] if m["server_path"] in approved or
            (m["relative"].endswith(".pt") and m["relative"] not in keep)]


def server(action,pin):
    import fcntl
    from scripts.pcss_storage_r3 import remote_exact_unlink as r3
    from scripts.pcss_phase6b.rotation.server import assert_frozen,acknowledge,record
    doc=json.loads(sys.stdin.buffer.readline(8000000))
    plans,permit=doc["plans"],doc["permit"]
    rows=targets(plans)
    require(permit["rows"]==rows and digest(encoded(permit))==pin and permit["dependencies"]==digest(load_bytes(DEP)),
            "Whitelist differs from admission")
    journal=BASE/("round4_"+pin)
    require(BASE.resolve(strict=True)==BASE and journal.resolve()==journal,"Journal scope")
    with (BASE/"gpu.lock").open("ab") as lock,(Path(scope.ROOT)/"engine.lock").open("rb") as old:
        for fd in (lock,old):
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not r3.gpu(),"GPU busy")
        r3.clear_uses()
        if action=="apply":
            journal.mkdir(exist_ok=True)
            record(journal,"PERMIT.json",permit)
        require(load_bytes(journal/"PERMIT.json")==encoded(permit),"Unknown prior receipt")
        gone=set()
        for i,row in enumerate(rows):
            p=journal/f"{i:04d}.done"
            if exists(p):
                require(len(gone)==i and load_bytes(p)==encoded(row) and not exists(row["server_path"]),"Progress mismatch")
                gone.add(row["server_path"])
        def check():
            for plan in plans:
                assert_frozen(Path(plan["base"]),plan,absent(plan,gone))
        check()
        if action=="apply":
            if not exists(journal/"before.json"):
                record(journal,"before.json",r3.disk())
            for i,row in enumerate(rows):
                path=row["server_path"]
                if path in gone:
                    continue
                parent,name=r3.parent_fd(path)
                try:
                    r3.hash_match(parent,name,row)
                    r3.clear_uses(row)
                    record(journal,f"{i:04d}.intent",row)
                    acknowledge(dict(permit=pin,index=i,path=path,nonce=secrets.token_hex(16)))
                    require(not r3.gpu() and row["nlink"]==1 and row["device"]==os.stat("/").st_dev,
                            "Activity or changed mount")
                    r3.clear_uses(row)
                    r3.stable_parent(parent,path)
                    r3.hash_match(parent,name,row)
                    r3.at_stat(parent,name,row)
                    os.unlink(name,dir_fd=parent)
                    os.fsync(parent)
                    require(not exists(path),"Removal not confirmed")
                    record(journal,f"{i:04d}.done",row)
                    gone.add(path)
                finally:
                    os.close(parent)
            check()
        require(len(gone)==len(rows),"Incomplete rotation")
        print(json.dumps(dict(result=dict(permit=pin,deleted=len(gone),logical=sum(r["bytes"] for r in rows),
            before=json.loads(load_bytes(journal/"before.json")),after=r3.disk(),action=action))),flush=True)


def client(action,tag,pin):
    from .preflight import P7,PY,TABLES
    from .publish import env
    from scripts.pcss_phase6b.rotation.indexing import transition
    from scripts.pcss_phase6b.rotation.windows import pipe,line
    from scripts.pcss_phase6b.delivery.archives import anchors,FORMAL
    from scripts.pcss_phase6b.delivery import archives as audit
    local=Path(os.environ["P7_ARCH"])
    a=Path(os.environ["P6_ARCH"])
    root=a.parent.parent
    dest=local/"round4"
    dest.mkdir(exist_ok=True)
    guarded(dest,True)
    pins,anchor=anchors(False)
    verified=json.loads(load_bytes(local/"P6_REVERIFY.json"))
    require(verified["anchor"]==anchor and verified["tables"]==TABLES and
            len(verified["rows"])==8 and all(x["restored"]==121 and x["members"]==607 for x in verified["rows"]),
            "Old verification not complete")
    plans,files=[],[DEP,local/"P6_REVERIFY.json",root/"files.csv",root/"index.csv"]
    copies={}
    for r in verified["rows"]:
        label=r["package"]
        task,_,_=FORMAL[label]
        bundle=a/"_packages"/label
        require(audit.pin(bundle/RECEIPT)==pins[task]==r["verified_sha256"] and
                audit.pin(bundle/ARCHIVE)==r["archive_sha256"] and r["rotation"]=="CONFIRMED","Archive")
        plans.append(json.loads(load_bytes(bundle/PLAN)))
        files.extend([bundle/f for f in [PLAN,ARCHIVE,RECEIPT,"INDEX_UPDATE.json","RETENTION_COMMITTED.json"]])
        copies[task]=a/label[:3]/"input01"
    rows=targets(plans)
    for row in rows:
        path=copies[row["server_path"].split("/")[-5]]/row["relative"]
        require(guarded(path).st_size==row["bytes"] and audit.pin(path)==row["sha256"],"Independent Windows copy")
        files.append(path)
    permit=dict(rows=rows,dependencies=digest(load_bytes(DEP)),indexes=TABLES,
                verification=audit.pin(local/"P6_REVERIFY.json"),sole_scope="closed_duplicate_intermediate_predictions")
    token=digest(encoded(permit))
    require(pin==token or action=="freeze","Explicit batch pin required")
    save_once(dest/"PERMIT.json",encoded(permit))
    files.append(dest/"PERMIT.json")
    def stamps(paths):
        return [identity(guarded(p)) for p in paths]
    with index_lock(root):
        target=root/"files.csv"
        backup=dest/"files.csv.before"
        before=load_bytes(backup if exists(backup) else target)
        after=transition(before,[dict(server_path=r["server_path"],server_status="DELETED") for r in rows])
        require(digest(before)==TABLES["files.csv"] and audit.pin(root/"index.csv")==TABLES["index.csv"]
                and load_bytes(target) in ([before,after] if exists(backup) else [before]),"Foreign index change")
        print(token,len(rows),sum(x["bytes"] for x in rows),flush=True)
        if action=="freeze":
            return
        save_once(backup,before)
        original=stamps(files)
        for mode in ("apply","audit"):
            cmd=(f"set -eu; umask 077; {env(tag)}; export CUDA_VISIBLE_DEVICES=''; "
                 f"exec {PY} -B -u -m scripts.pcss_phase7.rotation {mode} --pin {pin} --server")
            last=-1
            result=None
            with pipe(cmd,deadline=1600) as p:
                p.stdin.write(line(dict(plans=plans,permit=permit)))
                p.stdin.flush()
                for msg in p.stdout:
                    event=json.loads(msg)
                    if "result" in event:
                        result=event["result"]
                        continue
                    i=event["index"]
                    require(mode=="apply" and last<i<len(rows) and event["path"]==rows[i]["server_path"]
                            and event["permit"]==token and re.fullmatch("[0-9a-f]{32}",event["nonce"]),"Acknowledgement")
                    batch=int(rows[i]["server_path"].split("/")[-5][1:])-1
                    ids=[0,1,2,3,4+5*batch,5+5*batch,6+5*batch,7+5*batch,8+5*batch,44+i,-1]
                    require(stamps([files[k] for k in ids])==[original[k] for k in ids],"Evidence changed")
                    p.stdin.write(line({"allow":event}))
                    p.stdin.flush()
                    last=i
                    if i%50==0:
                        print("ACK",i,flush=True)
            require(result and result["action"]==mode and result["permit"]==token and result["deleted"]==len(rows)
                    and result["logical"]==sum(r["bytes"] for r in rows) and stamps(files)==original,"Closure")
            if not exists(dest/(mode+".json")):
                save_once(dest/(mode+".json"),encoded(result))
        if load_bytes(target)==before:
            replace_if_stable(target,before,after)
        require(load_bytes(target)==after and audit.pin(root/"index.csv")==TABLES["index.csv"],"Index readback")
        result.update(files_after=digest(after),files_before=digest(before),index=TABLES["index.csv"],
                      status="CONFIRMED",windows_free=shutil.disk_usage(local).free)
        save_once(dest/"CONFIRMED.json",encoded(result))
        print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","apply","audit"])
    parser.add_argument("--tag")
    parser.add_argument("--pin")
    parser.add_argument("--server",action="store_true")
    a=parser.parse_args()
    if a.server:
        server(a.action,a.pin)
    else:
        client(a.action,a.tag,a.pin)
