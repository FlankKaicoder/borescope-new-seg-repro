"""Consolidate closed supervision leases without double counting parallel CPU work."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import shlex
import tarfile
from datetime import datetime,timezone,timedelta

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.p00.archive import (require,encoded,digest,load_bytes,guarded,save_once)
from .preflight import P7,PLAN,OUT
from .local_archive import seal

LOGS=("BEGIN.json","END.json","job.log","telemetry.jsonl")
PIN="055ae705f55e749162e58d2ab07390618b8314bcfb40c2a767649edf1f304dca"
ZONE=timezone(timedelta(hours=8))


def local(t):
    return datetime.fromtimestamp(t/1e9,ZONE).isoformat(timespec="seconds")


def bundle(files,out):
    require(files and len(set(files))==len(files) and all(re.fullmatch("[A-Za-z0-9_./-]+",n)
        and all(k not in ("",".","..") for k in n.split("/")) and "test" not in n.lower() for n in files),"Bad paths")
    group=shlex.join(files)
    probe=(f'cd {P7}; test "$PWD" = "$(pwd -P)"; for f in {group}; do test -f "$f" && '
           'test "$(readlink -f "$f")" = "$PWD/$f" || exit 1; done; ')
    before=remote.run(probe+"sha256sum "+group)
    refs={x[66:]:x[:64] for x in before.decode().splitlines()}
    require(list(refs)==files,"Remote membership")
    payload=remote.run(probe+"tar -cf - "+group)
    require(remote.run(probe+"sha256sum "+group)==before,"Remote activity")
    with tarfile.open(fileobj=io.BytesIO(payload),mode="r:") as tar:
        require(tar.getnames()==files,"Unexpected transfer")
        for m in tar:
            require(m.isfile() and 0<m.size<=128*2**20,"Invalid member")
            target=out/m.name
            target.parent.mkdir(parents=True,exist_ok=True)
            guarded(target.parent,True)
            raw=tar.extractfile(m).read()
            require(digest(raw)==refs[m.name],"Checksum")
            save_once(target,raw)
            require(digest(load_bytes(target))==refs[m.name],"Receipt")
    save_once(out/"SHA256SUMS",before)


def summarize(home):
    doc=[json.loads(load_bytes(home/x)) for x in LOGS[:2]]
    b,e=doc
    job=b["job"]
    require(home.name=="log_"+job and job==e["job"] and b["budget"]==PIN and
            e["begin"]==digest(load_bytes(home/LOGS[0])) and e["elapsed_ns"]>0 and
            e["total_ns"]==b["used_ns"]+e["elapsed_ns"] and b["utc_ns"]<e["utc_ns"],"Lease")
    samples=[json.loads(line) for line in load_bytes(home/"telemetry.jsonl").splitlines()]
    gpu=[tuple(float(x) for x in i["gpu_pct_used_mib_free_mib_power_w"].split(",")) for i in samples
         if i.get("gpu_pct_used_mib_free_mib_power_w") and i["gpu_pct_used_mib_free_mib_power_w"].count(",")==3]
    return dict(job=job,start=local(b["utc_ns"]),end=local(e["utc_ns"]),status=e["status"],
                exit=e["exit"],seed=b["seed"],seconds=round(e["elapsed_ns"]/1e9,6),elapsed_ns=e["elapsed_ns"],
                total_ns=e["total_ns"],limit=b["limit_s"],samples=len(samples),
                min_root_free=min(row["root_bytes_free"] for row in samples),
                min_data_free=min(row["data_bytes_free"] for row in samples),
                max_anon=max(row["anon_bytes"] for row in samples),
                max_mib=max((row[1] for row in gpu),default=None),max_power=max((r[3] for r in gpu),default=None),
                bundle=b["source"],begin=e["begin"],receipt=digest(load_bytes(home/"END.json")),
                log=digest(load_bytes(home/"job.log")),telemetry=digest(load_bytes(home/"telemetry.jsonl")))


def audit(folder):
    ordered=sorted((summarize(home) for home in folder.iterdir() if home.name.startswith("log_")),
                   key=lambda r:r["total_ns"])
    require(len(ordered)>0,"No jobs")
    return ordered


def report(root):
    rows=sorted((r for part in root.iterdir() if re.fullmatch("batch[0-9]{3}",part.name)
                 and (part/"SHA256SUMS").is_file() for r in audit(part)),key=lambda r:r["total_ns"])
    total=0
    require(len(rows)==len(set(r["job"] for r in rows)) and digest(load_bytes(PLAN))==PIN,"Missing accounting")
    for row in rows:
        total+=row["elapsed_ns"]
        require(total==row["total_ns"]<=162000*10**9,"Clock discontinuity")
    return rows


def collect(batch,jobs):
    require(re.fullmatch("batch[0-9]{3}",batch) and all(re.fullmatch("[a-z][a-z0-9_]{1,44}",j) for j in jobs),
            "Unrecognized batch")
    root=Path(os.environ["P7_ARCH"])/"logs"
    folder=root/batch
    bundle(["log_"+job+"/"+n for job in jobs for n in LOGS],folder)
    current=audit(folder)
    rows=report(root)
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(current)
    dest=OUT/"resources"
    dest.mkdir(parents=True,exist_ok=True)
    save_once(dest/(batch+".csv"),buf.getvalue().encode())
    seal("logs-"+batch,["logs/"+batch])
    print(batch,len(current),len(rows),rows[-1]["total_ns"]/1e9,"supervision seconds",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("batch")
    cli.add_argument("jobs",nargs="+")
    args=cli.parse_args()
    collect(args.batch,args.jobs)
