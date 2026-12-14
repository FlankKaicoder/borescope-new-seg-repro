"""R3 precompiled header workflow restricted to ten completed L1 probes."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import sys

from scripts.pcss_phase6b.p00 import archive as pkg
from scripts.pcss_phase6b.p00.archive import require, encoded, digest, load_bytes, guarded, save_once
from scripts.pcss_storage_r3.supplement_pch import TAIL
from .scope import ROOT, is_sha

JOBS = ("b06_native03","b06_native04","b06_native05","b06_dense03","b06_p205","b06_small05",
        "b06_peak_42_355_01","b06_peak_42_2129_01","b06_peak_142_901_01","b06_peak_142_1157_01")
SCOPE = "P6_COMPLETED_L1_PRIVATE_GCC_HEADER_ONLY"
PROTECT = ("Only the exact ten precompiled headers may qualify. All other objects protected, including source, "
           "lock, environment, results, plans, checkpoints, raw and derived data, labels and runtime receipts.")


def rule(job):
    require(job in JOBS, "Unknown L1 identity")
    return job.replace("b06_peak_","pcss_peak_")


def check(frozen):
    rows = frozen["members"]
    require(frozen["scope"]==SCOPE and frozen["protected"]==PROTECT and rows
            and [x["job"] for x in rows]==[j for j in JOBS if j not in frozen["excluded"]]
            and set(frozen["excluded"])<=set(JOBS), "Out of scope")
    for row in rows:
        expected = rule(row["job"])+"/"+TAIL
        require(row["relative"]==expected and row["server_path"]==ROOT+"/"+expected and
                row["status"]=="ELIGIBLE" and row["nlink"]==1 and row["bytes"]==115198612
                and is_sha(row["done_sha256"]) and is_sha(row["sha256"]), "Invalid cache qualification")
    require(len({(row["device"],row["inode"]) for row in rows})==len(rows), "Duplicate file identity")
    require(all(len({r[k] for r in rows})==1 for k in ("producer_sha256","gcc_prefix_hex")), "Mixed producers")
    return rows


def remote_main(mode, pin):
    from .pch_scope import inspect_one
    from .server import acknowledge, lock, record
    from scripts.pcss_storage_r3 import remote_exact_unlink as r3
    base = Path(ROOT)
    guarded(base, True)
    if mode=="inspect":
        members, excluded = [], {}
        for job in JOBS:
            try:
                members.append(inspect_one(job))
            except (ValueError, OSError, RuntimeError) as err:
                excluded[job]=str(err)
        result=dict(scope=SCOPE,protected=PROTECT,members=members,excluded=excluded)
        print(json.dumps(result), flush=True)
        return
    require(mode in ("apply","audit") and is_sha(pin), "Missing permit")
    request=json.loads(sys.stdin.buffer.readline(2**20))
    permit=request["permit"]
    require(digest(encoded(permit))==pin and permit["dependencies_closed"] is True and
            all(is_sha(permit[k]) for k in ("package_sha256","receipt_sha256","index_update_sha256")), "Unbound permit")
    rows=check(permit["frozen"])
    journal=base/("pch_rotation_"+pin)
    applying=mode=="apply"
    with lock(base,applying):
        if applying:
            require(not r3.gpu(),"GPU active")
            r3.clear_uses()
            journal.mkdir(exist_ok=True,mode=0o700)
        guarded(journal,True)
        if applying:
            record(journal,"PERMIT.json",permit)
            if not pkg.exists(journal/"BEFORE.json"):
                record(journal,"BEFORE.json",r3.disk())
        require(load_bytes(journal/"PERMIT.json")==encoded(permit), "Permit drift")
        for i,row in enumerate(rows):
            removed, intent = journal/f"{i:02d}.removed.json", journal/f"{i:02d}.intent.json"
            target = row["server_path"]
            if pkg.exists(removed):
                require(not pkg.exists(target) and load_bytes(intent)==load_bytes(removed)==encoded(row),
                        "Inconsistent prior operation")
                continue
            require(applying and inspect_one(row["job"])==row, "Candidate changed or still present")
            parent, name = r3.parent_fd(target)
            try:
                r3.hash_match(parent,name,row)
                r3.clear_uses(row)
                record(journal,intent.name,row)
                acknowledge(dict(index=i, relative=row["relative"], permit_sha256=pin, nonce=secrets.token_hex(16)))
                require(not r3.gpu() and inspect_one(row["job"])==row,"Busy GPU or changed identity")
                r3.physical_extent_check(row)
                r3.clear_uses(row)
                r3.stable_parent(parent,target)
                r3.at_stat(parent,name,row)
                os.unlink(name,dir_fd=parent)
                os.fsync(parent)
                require(not pkg.exists(target),"Still present")
                record(journal,removed.name,row)
            finally:
                os.close(parent)
        for row in rows:
            folder=base/rule(row["job"])
            terminal=folder/("PEAK.json" if "peak" in row["job"] else "RESULT.json")
            require(not pkg.exists(row["server_path"]) and digest(load_bytes(terminal))==row["done_sha256"]
                    and digest(load_bytes(Path(row["server_path"]).with_suffix("")))==row["sibling_header_sha256"]
                    and load_bytes(Path(row["lock_path"]))==b"", "Terminal, lock or header verification")
        result=dict(status="APPLIED" if applying else "CONFIRMED",permit_sha256=pin,
                    count=len(rows),logical_bytes=sum(x["bytes"] for x in rows),
                    before=json.loads(load_bytes(journal/"BEFORE.json")),after=r3.disk(),
                    terminal_checks=len(rows),removed=[x["relative"] for x in rows])
        print(json.dumps({"result":result}),flush=True)


def command(args, action):
    from .windows import PYTHON,P5
    require(os.environ["P6_REMOTE"]==ROOT and re.fullmatch("pch_src[0-9]{2}",args.source), "Source")
    path=ROOT+"/"+args.source
    return (f"set -eu; umask 077; cd {path}; export CUDA_VISIBLE_DEVICES='' PYTHONPATH={path}:{P5}; "
            f"exec {PYTHON} -B -u -m scripts.pcss_phase6b.rotation.pch {action}"+
            (f" --pin {args.pin}" if action!="inspect" else ""))


def capture(args):
    from scripts.pcss_phase6b import remote
    raw=remote.remote(command(args,"inspect"))
    frozen=json.loads(raw)
    if frozen["excluded"]:
        print(frozen["excluded"],flush=True)
    rows=check(frozen)
    root=args.index_root/pkg.RUN
    folder=root/args.folder
    guarded(root,True)
    folder.mkdir(exist_ok=True)
    guarded(folder,True)
    save_once(folder/"FROZEN.json",encoded(frozen))
    for row in rows:
        job=row["job"]
        terminal=(root/"b04"/rule(job)/"PEAK.json" if "peak" in job else root/"b06"/job[4:]/"RESULT.json")
        require(digest(load_bytes(terminal))==row["done_sha256"],"Different L1 receipt")
        path=folder/(job+".gch")
        if not pkg.exists(path):
            remote.fetch(row["server_path"],path)
        require(digest(load_bytes(path))==row["sha256"] and path.stat().st_size==row["bytes"],"Transfer differs")
    print(digest(encoded(frozen)),len(rows),sum(x["bytes"] for x in rows))


def windows(args):
    from .windows import pipe, line
    from .indexing import exclusive
    root=args.index_root
    base,batch=pkg.paths(root,args.tag)
    require(is_sha(args.receipt_sha),"Receipt binding")
    with exclusive(root,batch):
        receipt,plan=pkg.verify(root,args.tag,args.receipt_sha)
        publication=load_bytes(batch/pkg.COMMITTED)
        entry=json.loads(publication)
        require(entry["status"]=="PUBLISHED" and entry["verified_receipt_sha256"]==args.receipt_sha, "Unpublished")
        archive,items=pkg.rows(root,batch,plan,receipt)
        require(all(x==y for x,y in pkg.revisions(root,archive,items).values()),"Live archive index drift")
        folder=base/args.folder
        raw=load_bytes(folder/"FROZEN.json")
        frozen=json.loads(raw)
        rows=check(frozen)
        members={args.folder+"/FROZEN.json":(digest(raw),len(raw))}
        for row in rows:
            members[args.folder+"/"+row["job"]+".gch"]=(row["sha256"],row["bytes"])
        require(len(plan["members"])==len(members)==entry["indexed_source_files"]
                and {x["member"]:(x["sha256"],x["bytes"]) for x in plan["members"]}==members,
                "Invalid P00 members")
        permit=dict(frozen=frozen,receipt_sha256=args.receipt_sha,package_sha256=receipt["sha256"],
                    index_update_sha256=digest(publication),dependencies_closed=True)
        binding=digest(encoded(permit))
        if args.action=="permit":
            require(args.dependencies_closed and args.pin==digest(raw), "Require reviewed frozen identity")
            save_once(batch/"PCH_PERMIT.json",encoded(permit))
            print(binding,len(rows),sum(x["bytes"] for x in rows))
            return
        require(binding==args.pin and load_bytes(batch/"PCH_PERMIT.json")==encoded(permit),"Not approved")
        def stamps():
            return [pkg.identity(guarded(x)) for x in (batch/pkg.PACKAGE,batch/pkg.RECEIPT,batch/pkg.INVENTORY,
                    batch/pkg.SUMS,batch/pkg.COMMITTED,batch/"PCH_PERMIT.json",root/"files.csv",root/"index.csv")]
        before=stamps()
        applying=args.action=="apply"
        if not applying:
            applied=json.loads(load_bytes(batch/"PCH_APPLIED.json"))
            require(applied["permit_sha256"]==binding and applied["status"]=="APPLIED"
                    and applied["removed"]==[x["relative"] for x in rows],"No confirmed application")
        count,result=-1,None
        with pipe(command(args,"apply" if applying else "audit")) as proc:
            proc.stdin.write(line(dict(permit=permit)))
            proc.stdin.flush()
            for raw in proc.stdout:
                msg=json.loads(raw)
                require(result is None, "Duplicate result")
                if "result" in msg:
                    result=msg["result"]
                    continue
                i=msg["index"]
                require(applying and count<i<len(rows) and msg["permit_sha256"]==binding
                        and msg["relative"]==rows[i]["relative"] and re.fullmatch("[0-9a-f]{32}",msg["nonce"])
                        and stamps()==before,"Unapproved item")
                proc.stdin.write(line({"allow":msg}))
                proc.stdin.flush()
                count=i
        require(result and result["status"]==("APPLIED" if applying else "CONFIRMED") and stamps()==before and
                result["permit_sha256"]==binding and result["count"]==result["terminal_checks"]==len(rows)
                and result["logical_bytes"]==sum(x["bytes"] for x in rows)
                and result["removed"]==[x["relative"] for x in rows],"Incomplete PCH rotation")
        if not applying:
            result["after"]=applied["after"]
        evidence=batch/("PCH_"+result["status"]+".json")
        if pkg.exists(evidence):
            prior=json.loads(load_bytes(evidence))
            require(dict(result,after=prior["after"])==prior, "Previous record differs")
            result=prior
        else:
            save_once(evidence,encoded(result))
        summary=dict(status=result["status"],scope=SCOPE,jobs=[r["job"] for r in rows],excluded=len(frozen["excluded"]),
                     permit=binding,package=receipt["sha256"],restore=receipt["restore_sample"]["sha256"],
                     logical_bytes=result["logical_bytes"],removed=len(rows),terminal_checks=result["terminal_checks"],
                     root_available=[result[t]["/"]["available_bytes"] for t in ("before","after")],
                     data_available=[result[t]["/root/autodl-tmp"]["available_bytes"] for t in ("before","after")])
        if not applying:
            save_once(args.out.absolute(),encoded(summary))
        print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("inspect","apply","audit") if os.name=="posix" else
                   ("capture","permit","apply","confirm"))
    p.add_argument("--pin")
    if os.name=="nt":
        p.add_argument("--index-root",type=Path,required=True)
        p.add_argument("--folder",required=True)
        p.add_argument("--tag",required=True)
        p.add_argument("--source",required=True)
        p.add_argument("--receipt-sha")
        p.add_argument("--dependencies-closed",action="store_true")
        p.add_argument("--out",type=Path)
    a=p.parse_args()
    if os.name=="posix":
        remote_main(a.action,a.pin)
    else:
        require(re.fullmatch("d00_pch[0-9]{2}",a.folder) and a.tag=="d00-pch-"+a.folder[-2:]
                and (a.action!="confirm" or (a.out and not pkg.exists(a.out))),"Scope or output")
        if a.action=="capture":
            capture(a)
        else:
            windows(a)
