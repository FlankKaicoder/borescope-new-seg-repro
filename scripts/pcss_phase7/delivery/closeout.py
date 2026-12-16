"""Reconcile VAL reports, supervision, exact on-server inventories and protected dependencies."""
import argparse
import base64
import csv
from collections import Counter
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import zlib

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.delivery import live
from scripts.pcss_phase6b.p00.archive import digest,encoded,load_bytes,require,save_once
from .. import account,matrix,preflight,rotation,runner
from ..architectures import estimate
from ..replication import slots
from .archives import FORMAL, OUT, TABLES, ix, local, pin, pre, read, replica, scope, tx

DEST=OUT/"delivery01"
ARCHIVE=Path(os.environ["P7_ARCH"])
PREFIX=preflight.P7
BILL=162000*10**9


def budget(final):
    jobs=account.report(ARCHIVE/"logs")
    book=estimate.ledger(ARCHIVE)
    names={j["job"] for j in jobs}
    require(not book["pending"] and names==set(book["jobs"]) and
            jobs[-1]["total_ns"]==book["elapsed_ns"]<=BILL,"Wall clock or unfinished task")
    batches=book["batches"]
    require(sorted(batches)==[f"batch{i:03d}" for i in range(1,len(batches)+1)],"Missing batch")
    for name in batches:
        current=account.audit(ARCHIVE/"logs"/name)
        buf=io.StringIO(newline="")
        writer=csv.DictWriter(buf,list(current[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(current)
        require(digest(buf.getvalue().encode())==batches[name],"Public resource ledger drift")
    grouped=Counter()
    formal=set()
    for task,attempt in book["attempts"].items():
        ids=attempt["jobs"]
        require(len(set(ids))==len(ids) and not set(ids)&formal and task in book["passed"]
                and task in matrix.PLAN and book["passed"][task]["job"]==ids[-1],"Duplicate or unclosed formal job")
        formal.update(ids)
        folder=OUT/task.lower()/"formal01"
        if task in pre.TASKS:
            document=read(folder/"AUDIT.json")
            require(ids==[document["lease"]["job"]] and attempt["elapsed_ns"]==document["lease"]["elapsed_ns"],
                    "Upstream seconds")
        else:
            document=read(folder/"RESULT.json")
            require(ids==document["jobs"] and abs(document["supervision_s"]-attempt["elapsed_ns"]/1e9)<1e-6,
                    "Formal job time changed")
        if task in slots.SLOTS:
            slots.verify_evidence(task)
            require(read(folder/"TREATMENT.json")==runner.treatment(task,"smoke01",document["done"],False),
                    "Conditional treatment differs")
        grouped[matrix.PLAN[task]["kind"]]+=attempt["elapsed_ns"]
    for name in names-formal:
        group="Smoke" if "_smoke" in name else "L1" if "_l1" in name else "diagnostics"
        grouped[group]+=book["jobs"][name]["elapsed_ns"]
    require(sum(grouped.values())==book["elapsed_ns"],"Incomplete time attribution")
    count=slots.capacity(book["passed"])
    if final:
        require(set(book["passed"])==set(matrix.PLAN) and dict(count,seconds=BILL//10**9)==slots.CORE["limit"],"Incomplete final budget")
    return dict(status="PASS" if final else "INTERIM",formal=count,leases=len(jobs),batches=len(batches),
                elapsed_ns=book["elapsed_ns"],remaining_ns=BILL-book["elapsed_ns"],by_activity_ns=dict(grouped),
                statuses=dict(Counter(j["status"] for j in jobs)),
                interruptions=[dict(job=j["job"],status=j["status"],elapsed_ns=j["elapsed_ns"])
                               for j in jobs if j["status"]!="PASS"],
                telemetry_samples=sum(j["samples"] for j in jobs),
                max_anon_bytes=max(j["max_anon"] for j in jobs),
                max_gpu_mib=max(j["max_mib"] or 0 for j in jobs),max_gpu_watts=max(j["max_power"] or 0 for j in jobs),
                min_system_bytes=min(j["min_root_free"] for j in jobs),
                min_data_bytes=min(j["min_data_free"] for j in jobs),batch_pins=batches,
                tasks={t:dict(jobs=a["jobs"],elapsed_ns=a["elapsed_ns"]) for t,a in book["attempts"].items()})


def observations():
    prior=Path(os.environ["P6_ARCH"])
    plans=[read(prior/local.BATCHES/tag/tx.PLAN) for tag in live.FORMAL]
    targets=rotation.targets(plans)
    round4=read(OUT/"p00/round4.json")
    approved={m["server_path"] for m in targets}
    require(len(approved)==round4["deleted"]==432 and sum(m["bytes"] for m in targets)==round4["logical"]
            and round4["status"]=="CONFIRMED","R4 coverage")
    files={}
    def add(name,plan,removed,roots):
        result=[]
        for m in plan["members"]:
            path,rel=m["server_path"],m["relative"]
            require(path in {s+"/"+rel for s in roots} and ".." not in PurePosixPath(path).parts
                    and re.fullmatch(r"[a-zA-Z0-9_./-]+",rel) and "test" not in rel.lower()
                    and not rel.startswith("/") and PurePosixPath(rel).as_posix()==rel and m["nlink"]==1,
                    "Unexpected server receipt path")
            result.append([path,rel in removed,m["bytes"],m["sha256"],m["device"],m["inode"],m["mtime_ns"]])
        require(len(removed)==sum(x[1] for x in result) and name not in files,"Duplicate arm or removal")
        files[name]=result
    for plan,(task,seed,arm) in zip(plans,live.FORMAL.values(),strict=True):
        add(task,plan,rotation.absent(plan,approved),[preflight.P6+"/"+task+"/formal/"+arm])
    for tag,task in {**FORMAL,replica.TAG:"REPLICA"}.items():
        folder=ARCHIVE/local.BATCHES/tag
        if not folder.exists():
            continue
        plan=read(folder/tx.PLAN)
        receipt=read(folder/tx.RECEIPT)
        require(receipt["remote_inventory_sha256"]==pin(folder/tx.PLAN),"Changed inventory")
        gone=[]
        if task not in pre.TASKS:
            kept=read(OUT/"resources/retention"/(task+".json"))
            require(kept["receipt_sha256"]==pin(folder/tx.RECEIPT)
                    and kept["removal"]["proof_sha256"]==pin(folder/ix.PROOF),"Retention receipt")
            gone=read(folder/ix.PROOF)["deleted"]
        else:
            summary=read(OUT/task.lower()/"formal01/AUDIT.json")
            require(summary["archive"]["receipt_sha256"]==pin(folder/tx.RECEIPT),"Upstream receipt")
        if task=="REPLICA":
            roots=[PREFIX]
            require(all(m["relative"].startswith(("a01_states/","a02_states/")) for m in plan["members"]),"Replica")
        elif task in pre.TASKS:
            roots=[PREFIX+"/"+task]
            if task in ("D02AP","D02NP"):
                roots.append("/root/autodl-tmp/p7_d02_20261215/"+task)
        else:
            suffix="/formal/"+scope.TASKS[task]["arm"]
            roots=[PREFIX+"/"+task+suffix,"/root/autodl-tmp/p7_"+task.lower()+"_20261215"+suffix]
        add(task,plan,gone,roots)
    paths=[x[0] for rows in files.values() for x in rows]
    require(len(paths)==len(set(paths)),"Shared identity")
    return files


CHECK=r"""
from pathlib import Path
import stat,hashlib,json,os,subprocess
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
result={}
for task,rows in data.items():
    present=absent=pt=size=0
    for name,gone,n,sha,dev,ino,stamp in rows:
        path=Path(name)
        assert path.resolve()==path and 'test' not in name.lower()
        if gone:
            assert not os.path.lexists(name), task+' unexpectedly present'
            absent+=1
            continue
        def exact(s):
            assert stat.S_ISREG(s.st_mode) and s.st_nlink==1
            assert (s.st_size,s.st_dev,s.st_ino,s.st_mtime_ns)==(n,dev,ino,stamp), task+' identity'
        exact(path.lstat())
        with path.open('rb') as f:
            exact(os.fstat(f.fileno()))
            assert hashlib.file_digest(f,'sha256').hexdigest()==sha, task+' content'
            exact(os.fstat(f.fileno()))
        exact(path.lstat())
        size+=n
        pt+=int(path.suffix=='.pt')
        present+=1
    result[task]=dict(present=present,absent=absent,pt=pt,bytes=size)
print(json.dumps(result))
"""


def verify_live(seal):
    start=preflight.site()
    deps=read(OUT/"p00/dependencies.json")
    require(start["pins"]==deps["server"]["pins"],"Dependency drift")
    jobs=account.report(ARCHIVE/"logs")
    hashes=remote.run(f"cd {PREFIX}; for x in log_*/BEGIN.json;do sha256sum \"$x\" \"${{x%/*}}/END.json\";done")
    require(sorted(x[:64] for x in hashes.decode().splitlines())==
            sorted(j[k] for j in jobs for k in ("begin","receipt")),"Untracked GPU work")
    history=live.historical(ARCHIVE.parent.parent)
    require(all(history[k]==v for k,v in deps["historical"].items()),"Historical protection")
    replay=live.replays()
    require(replay==deps["train"],"TRAIN verification")
    plans=observations()
    require(set(plans)==set(matrix.PLAN)|{"REPLICA"}|set(deps["prior_arms"]),"Incomplete deployment")
    data=base64.b64encode(zlib.compress(encoded(plans)))
    body=b"import base64,zlib,json\ndata=json.loads(zlib.decompress(base64.b64decode("+repr(data).encode()+b")))\n"
    totals=json.loads(remote.remote(f"CUDA_VISIBLE_DEVICES='' {preflight.PY} -B -",body+CHECK.encode()))
    old=sum(totals[t]["pt"] for t in deps["prior_arms"])
    require(old==39,"P6 retained states")
    for row in seal["packages"]:
        if row["package"] in FORMAL or row["package"]==replica.TAG:
            counts=totals[FORMAL.get(row["package"],"REPLICA")]
            require(counts["present"]==row["resident"] and counts["absent"]==row["removed"]
                    and counts["bytes"]+row["removed_bytes"]==row["member_bytes"],"Archive vs server")
    end=preflight.site()
    require(end["pins"]==start["pins"] and end["free"][0]>8*2**30 and end["free"][1]>2**30,"Final reserves")
    windows=sum(p.stat().st_size for p in ARCHIVE.rglob("*") if p.is_file())
    return dict(status="PASS_LIVE",before=deps["server"],after=end,ssh=True,train=replay,
                history=deps["historical"],p6_checkpoints=old,p6_prediction_rotation=432,
                current=totals,coverage_sha256=digest(encoded(plans)),windows_tree_bytes=windows,
                windows_free_bytes=shutil.disk_usage(ARCHIVE).free,raw_data_scanned=False,TEST=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--final",action="store_true")
    final=parser.parse_args().final
    ledger=budget(final)
    print(ledger["formal"],ledger["elapsed_ns"],ledger["by_activity_ns"],flush=True)
    if not final:
        print("Inventories",len(observations()))
        return
    rows=list(matrix.matrix())
    require(all(r["status"]=="COMPLETE" for r in rows) and sum(r["completed_slot"] for r in rows)==24
            and sum(r["credited_updates"] for r in rows)==ledger["formal"]["updates"],"Open results")
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,matrix.COLUMNS,lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in row.items()})
    receipt=read(DEST/"ARCHIVES.json")
    require(receipt["status"]=="PASS_WINDOWS_FINAL" and receipt["tables"]==
            {k:pin(ARCHIVE.parent.parent/k) for k in TABLES},"Archive indexes changed")
    status=verify_live(receipt)
    save_once(DEST/"MATRIX.csv",buf.getvalue().encode())
    save_once(DEST/"RESOURCES.json",encoded(ledger))
    save_once(DEST/"LIVE.json",encoded(status))
    print(status["status"],status["after"]["free"],len(rows),flush=True)


if __name__=="__main__":
    main()
