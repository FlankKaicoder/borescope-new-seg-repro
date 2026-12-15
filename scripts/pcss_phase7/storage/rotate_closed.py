"""Run the existing two-step acceptance for a completed, explicitly released P7 downstream slot."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from scripts.pcss_phase6b.p00.archive import BATCHES,digest,load_bytes,require,exists
from scripts.pcss_phase6b.rotation import indexing as ix
from scripts.pcss_phase6b.rotation.transfer import PLAN
from ..preflight import OUT,P7
from ..publish import remote
from ..runner import read,SOURCES,latest,storage_tag,slots,treatment
from . import client,scope,retention


def sources_match(task,plan,result,jobs):
    if not jobs:
        return False
    extension=scope.recovery(task,plan)
    if extension is None:
        return "semantic_recovery" not in result and jobs[-1]["bundle"]==result["source"]
    from ..architectures.estimate import small_history
    return (scope.recovery(task,result)==extension and
            result["source"]==extension["parent_bundle"] and result["policy"]==scope.SMALL_POLICY and
            result["source_commit"]==extension["parent_commit"] and
            plan["claim_sha256"]==scope.SMALL_CLAIM and plan["protection"]["semantic_boundaries"]==[145,150]
            and result["semantic_repair"]["jobs"]==small_history(jobs,extension) and
            sum(r["elapsed_ns"] for r in jobs)/1e9==result["supervision_s"])


def checked(task,pin,keep):
    require(task in scope.TASKS and scope.is_sha(pin) and len(set(keep))==len(keep),"Unknown closure")
    home=OUT/task.lower()
    result=read(home/"formal01/RESULT.json")
    archive=read(home/"formal01/ARCHIVE.json")
    contrast=read(home/"contrast01/CONTRAST.json")
    dest=Path(os.environ["P7_ARCH"])/BATCHES/(task.lower()+"-formal01")
    plan=read(dest/PLAN)
    jobs=[r for r in latest()[0] if r["job"] in result["jobs"]]
    require(result["task"]==archive["task"]==contrast["task"]==plan["task"]==task and
            pin==archive["receipt_sha256"] and result["archive"]==archive["archive_sha256"] and
            result["status"]=="COMPLETE" and result["done"]==archive["done_sha256"]==contrast["sources"][task]["done"]
            and result["contrast"]==digest(load_bytes(home/"contrast01/CONTRAST.json")) and
            result["endpoints"]==digest(load_bytes(home/"formal01/endpoints.csv")) and
            result["assignment"]==scope.TASKS[task] and not result["TEST"] and not result["amp_skips"] and
            result["effective_updates"]==21*scope.horizon(task) and result["val_passes"]==4*scope.horizon(task)//5 and
            jobs and jobs[-1]["status"]=="PASS" and result["jobs"]==[r["job"] for r in jobs] and
            sources_match(task,plan,result,jobs) and plan["protection"]==archive["protection"],
            "Unclosed evidence or unknown job")
    if task=="B04":
        from ..report import repair_evidence
        folder=Path(os.environ["P7_ARCH"])/task
        raw=load_bytes(folder/"input01/DONE.json")
        require(digest(raw)==result["done"],"B04 DONE changed")
        audit=repair_evidence(folder.parent,archive,read(folder/"input01/POLICY.json"),json.loads(raw),jobs)
        require(all(result[k]==v for k,v in audit.items()),"B04 execution evidence changed")
    if task in ("D01","D03") or task.startswith("S"):
        audit=read(home/"aux01/AUDIT.json")
        require(audit["status"]=="PASS_AUX_LEDGER" and audit["sources"][task]["done"]==result["done"],
                "Training supervision ledger missing")
    if task in slots.SLOTS:
        require(read(home/"formal01/TREATMENT.json")==treatment(task,"smoke01",result["done"],False),
                "Conditional training audit changed")
    if task=="B02":
        audit=read(home/"formal01/U32.json")
        require(audit["status"]=="PASS_U32_FULL_BUDGET" and audit["candidate"]==result["done"],
                "U32 treatment still unresolved")
    approved=scope.choices(plan,keep)
    held=scope.retained(plan["protection"])|set(keep)
    refs={m["relative"]:m["bytes"] for m in plan["members"]}
    require(len(approved)==3*(len(scope.points(task))-len(held)) and len(set(approved))==len(approved),
            "Expected one checkpoint and two role predictions per intermediate point")
    return dest,dict(files=len(approved),logical_bytes=sum(refs[n] for n in approved),held=sorted(held))


def execute(task,pin,keep,release):
    dest,review=checked(task,pin,keep)
    print("REVIEW",task,json.dumps(review),flush=True)
    if not release:
        return
    if exists(dest/ix.FINISH):
        require(read(dest/ix.PERMIT)["keep"]==sorted(keep),"Approved holds changed")
        return retention.readback(task)
    source="src_store02" if task in ("B01","B02") else storage_tag(task)
    code="95d16136961cabc25539e2dc2d6811ce0013e19f6c39022cb8056c0a400e280d" if source=="src_store02" else SOURCES[source]
    def run(action,sha):
        r=remote(f'set -eu; cd {P7}; test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; '
                 f'sha256sum {source}/source.tgz')
        require(r.decode().split()[0]==code,"Storage bundle mismatch")
        args=SimpleNamespace(task=task,number="01",source=source,action=action,pin=sha,keep=keep,dependencies_closed=True)
        return client.execute(args)
    if not exists(dest/ix.PROOF):
        permit=run("permit",pin)
        require(permit["count"]==review["files"] and permit["bytes"]==review["logical_bytes"]
                and permit["permit_sha256"]==digest(load_bytes(dest/ix.PERMIT)),"Permit disagreement")
        print("PERMIT",json.dumps(permit),flush=True)
    p=read(dest/ix.PERMIT)
    require(p["keep"]==sorted(keep) and p["receipt_sha256"]==pin and
            p["candidates"]==scope.choices(read(dest/PLAN),keep),"Approval changed")
    approved=digest(load_bytes(dest/ix.PERMIT))
    if not exists(dest/ix.PROOF):
        proof=run("apply",approved)
        require(proof["deleted"]==review["files"] and proof["logical_bytes"]==review["logical_bytes"],
                "Incomplete retirement, reconcile journal first")
        print("APPLIED",proof["deleted"],proof["logical_bytes"],flush=True)
    confirm=run("confirm",approved)
    require(confirm["removed"]==review["files"] and confirm["logical_bytes"]==review["logical_bytes"],
            "Readback differs")
    return retention.readback(task)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("task",choices=scope.TASKS)
    cli.add_argument("pin")
    cli.add_argument("--keep",type=int,action="append",default=[])
    cli.add_argument("--dependencies-closed",action="store_true")
    opts=cli.parse_args()
    execute(opts.task,opts.pin,opts.keep,opts.dependencies_closed)
