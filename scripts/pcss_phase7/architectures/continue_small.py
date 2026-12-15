"""Windows continuation coordinator for one already charged Small H200. No fresh train command."""
import argparse
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from scripts.pcss_phase6b.p00.archive import digest, encoded, load_bytes, require, save_once
from scripts.pcss_phase7 import runner as r
from scripts.pcss_phase7.local_archive import seal
from scripts.pcss_phase7.storage import held, scope
from . import dual, lineage

TAG="src_repair01"
TRACE="b04_trace05"
RESUME="b04_resume02"
RECEIPT="451996b8602fedde4aa59186fdbfc0e7fe1782a5a443e801138ed37a19bd2bfd"


def command(stage):
    if stage=="check":
        return TRACE,600,"architectures.repair_probe",["--out",r.P7+"/"+TRACE]
    require(stage=="resume","Unknown stage")
    smoke=r.read(r.local("B04")/"smoke_02.json")
    require(smoke["gate"]==held.SMOKE and smoke["policy"]==held.POLICY and smoke["identical_u1"]
            and smoke["source_commit"]==lineage.PARENT_COMMIT and smoke["steps"]==105
            and smoke["amp_skips"]==smoke["TEST"]==0 and smoke["val_passes"]==4,"Original Smoke")
    return RESUME,12000,"architectures.recover",["resume","--task","B04","--trial","smoke02",
        "--l1","2","--commit",r.RELEASES[TAG][1],"--decision",smoke["decision"],"--gate",held.SMOKE,
        "--resume-pin",lineage.PIN,"--repair-gate",RECEIPT,"--repair-reference",RECEIPT]


def evidence(root,stage):
    require(r.sources("B04")=="src_arch03" and r.storage_tag("B04")=="src_store05" and
            digest(load_bytes(root/"logs"/r.RELEASES[TAG][0]/TAG/"source.tgz"))==r.SOURCES[TAG],
            "Repair source not archived")
    for file in ("B04_RECOVERY01","B04_NUMERICAL","B04_REPAIR"):
        require(load_bytes(r.HERE/f"docs/pcss_phase7/{file}.md"),"Missing history")
    cold=r.read(r.local("B04")/"cold_01.json")
    require(cold["status"]=="VERIFIED_COLD_HOLD" and cold["claim"]==held.CLAIM and cold["release_allowed"] is False
            and digest(load_bytes(root/held.p00.BATCHES/held.TAG/held.p00.RECEIPT))==cold["receipt"]
            and cold["restored_sha256"]==lineage.PIN,"Cold archive required")
    for n in ("04","05") if stage=="resume" else ("04",):
        require(digest(load_bytes(root/f"B04/trace{n}/b04_trace{n}/TRACE.json"))==RECEIPT,"Missing TRAIN trace")
    if stage=="resume":
        gate=r.read(r.local("B04")/"repair_02.json")
        require(gate["receipt"]==RECEIPT and gate["source"]==r.SOURCES[TAG] and gate["status"]=="PASS_REPAIR_U3072"
                and gate["job"]==TRACE and gate["formal_updates"]==0,"No reproducible repair gate")


def preflight(job,limit):
    expected={"B04/CLAIM.json":held.CLAIM,"src_arch03/source.tgz":lineage.PARENT_BUNDLE,
              "B04/smoke02/j0/DONE.json":held.SMOKE,TAG+"/source.tgz":r.SOURCES[TAG],
              "src_store05/source.tgz":r.SOURCES["src_store05"],
              "b04_trace04/TRACE.json":RECEIPT,
              held.VOLUME+"/checkpoints/E145.pt":lineage.PIN,
              **{"B04/formal/j0/"+n:v for n,v in lineage.BOUND.items()}}
    if job==RESUME:
        expected[TRACE+"/TRACE.json"]=RECEIPT
    blocked=["log_"+job,"B04/formal/j0/DONE.json","B04/formal/j0/run/s03"]
    if job==TRACE:
        blocked.append(TRACE)
    raw=r.remote(f"""set -eu
cd {r.P7}
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
for f in {" ".join(blocked)}; do test ! -e "$f";test ! -L "$f";done
for f in {" ".join(expected)}; do test -f "$f";test ! -L "$f";sha256sum "$f"; done
df -B1 --output=avail . /root/autodl-tmp |tail -2
for i in log_*/BEGIN.json; do test -f "${{i%/*}}/END.json";sha256sum "${{i%/*}}/END.json";done""").decode().splitlines()
    n=len(expected)
    require(raw[:n]==[v+"  "+k for k,v in expected.items()],"B04 evidence changed")
    free,data=map(int,raw[n:n+2])
    jobs,used=r.latest()
    require(sorted(i.split()[0] for i in raw[n+2:])==sorted(j["receipt"] for j in jobs)
            and used+(limit+30)*10**9<=162000*10**9,"Incomplete or exhausted supervision")
    if job==RESUME:
        c=r.read(r.local("B04")/"smoke_02.json")
        with dual.for_task("B04"):
            print("MOUNTS",dual._capacity(free,data,c["prediction_bytes"],c["checkpoint_bytes"],11),flush=True)
    else:
        require(free>9*2**30 and data>2**30,"Diagnostic reserve")
    print("READY",job,free,data,used/1e9,flush=True)


def run(stage,attach):
    root=Path(os.environ["P7_ARCH"])
    job,limit,module,argv=command(stage)
    evidence(root,stage)
    begin=f"{r.P7}/log_{job}/BEGIN.json"
    raw=r.remote(f"set -eu; if test -e {begin};then cat {begin};fi")
    if not raw:
        require(not attach,"Missing BEGIN, attach only")
        preflight(job,limit)
        r.launch(TAG,job,42,limit,module,argv)
        time.sleep(5)
        raw=r.remote("cat "+begin)
    b=json.loads(raw)
    require(b["job"]==job and b["seed"]=="42" and b["limit_s"]==limit and b["budget"]==r.account.PIN and
            b["source"]==r.SOURCES[TAG] and b["command"]==[r.PY,"-u","-B","-m","scripts.pcss_phase7."+module,*argv],
            "Existing lease mismatch")
    end=r.follow.follow(job,limit+120)
    row=r.record_job(job)
    require(end["status"]==row["status"]=="PASS" and end["exit"]==0 and row["begin"]==digest(raw),"Review HOLD")
    if job==TRACE:
        dest=root/"B04/trace05"
        r.account.bundle([TRACE+"/TRACE.json"],dest)
        require(digest(load_bytes(dest/TRACE/"TRACE.json"))==RECEIPT,"Independent replay differs")
        seal("b04-trace05",["B04/trace05"])
        doc=dict(r.read(r.local("B04")/"repair_01.json"),stage="TRAIN_REPAIR_REPLAY02",job=job,
                 source=r.SOURCES[TAG],source_commit=r.RELEASES[TAG][1],lease=row["receipt"])
        save_once(r.local("B04")/"repair_02.json",encoded(doc))
        print("PASS_TRAIN_REPLAY",RECEIPT,flush=True)
        return
    from scripts.pcss_phase7.storage.close import close
    data=r.remote(f"cat {r.P7}/B04/formal/j0/DONE.json")
    done=json.loads(data)
    extension=scope.recovery("B04",done)
    require(extension["bundle"]==r.SOURCES[TAG] and extension["code_commit"]==r.RELEASES[TAG][1]
            and extension["gate_sha256"]==RECEIPT and done["policy_sha256"]==held.POLICY and
            done["effective_updates"]==4200 and done["val_passes"]==160 and done["TEST"]==0,"B04 closure")
    pin=digest(data)
    close(SimpleNamespace(task="B04",source=r.storage_tag("B04"),number="01",archive_only=False,done=pin))
    r.compare("B04",pin,r.local("B04"),root)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("check","resume"))
    cli.add_argument("--attach-only",action="store_true")
    args=cli.parse_args()
    run(args.stage,args.attach_only)
