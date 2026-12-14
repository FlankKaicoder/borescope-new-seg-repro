"""Account separately for completed GPU process wall time, CPU jobs and telemetry."""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import re
import shlex
import tarfile

from tools.exp18.common import require, write_json_exclusive, sha256
from . import remote
from .p00.archive import guarded, RUN
from .rotation.scope import ROOT

TARGETS = re.compile(r"log_(?:b0[12456]_[a-z0-9_]+|rs_[a-z0-9_]+|monitor[0-9]+|[cde][0-9][a-z0-9_]+)")


def collect(folder):
    items = remote.run(f"cd {ROOT}; find . -mindepth 1 -maxdepth 1 -type d -name 'log_*' -printf '%f\\n'").decode().splitlines()
    require(items and all(TARGETS.fullmatch(k) for k in items),"Unknown supervisor")
    selected = remote.run(f"cd {ROOT}; for name in "+shlex.join(sorted(items))+
        '; do if test -s "$name/exit"; then echo "$name";fi;done').decode().splitlines()
    require(selected and set(selected)<=set(items),"No closed sessions")
    names = [f"{n}/{s}" for n in selected for s in ("start","end","exit","job.log","pid")]
    args = shlex.join(names)
    prefix = f"cd {ROOT}; "
    hashes = remote.run(prefix+"sha256sum "+args)
    data = remote.run(prefix+"tar -czf - "+args)
    require(hashes==remote.run(prefix+"sha256sum "+args),"Unstable log member")
    folder.mkdir()
    guarded(folder,True)
    with (folder/"logs.tar.gz").open("xb") as out:
        out.write(data)
    with (folder/"SHA256SUMS").open("xb") as out:
        out.write(hashes)
    return sorted(set(items)-set(selected))


def read(path):
    import hashlib
    sums = {row[66:]:row[:64] for row in (path/"SHA256SUMS").read_text("ascii").splitlines()}
    result = {}
    with tarfile.open(path/"logs.tar.gz","r:gz") as pack:
        require(pack.getnames()==list(sums),"Inventory mismatch")
        for entry in pack:
            name, leaf = entry.name.split("/")
            require(TARGETS.fullmatch(name) and entry.isfile() and entry.size<128*2**20,"Unexpected log")
            data = pack.extractfile(entry).read()
            require(len(data)==entry.size and hashlib.sha256(data).hexdigest()==sums[entry.name],"Remote log hash")
            result.setdefault(name[4:],{})[leaf] = data
    return result


def kind(name):
    if name.startswith(("rs_","b02_rep","b02_extra","b04_s","b06_export","b06_size","monitor")):
        return "monitor" if name.startswith("monitor") else "CPU"
    if name.startswith(("b01_","b02_gpu","b05_probe","b05_distill_smoke","b06_")):
        return "GPU_L1"
    if name.startswith("b05_distill_"):
        return "GPU_PRETRAIN"
    if re.fullmatch("[cde][0-9]{2}_(?:smoke|formal|resume)[0-9]+",name):
        return "GPU_SMOKE" if "smoke" in name else "GPU_DOWNSTREAM"
    raise ValueError("Classify job "+name)


def summarize(base,folder,out,pending):
    raw = read(folder)
    for file in sorted((base/"b01/run01").glob("*.tar.gz")):
        require(re.fullmatch("(j0|j1|pcss)_[0-9]+.tar.gz",file.name),"Capture identity")
        with tarfile.open(file,"r:gz") as pack:
            raw["b01_capture_"+file.name.split(".")[0]] = {k:pack.extractfile(k).read() for k in ("start","end","exit")}
    jobs, records = [], []
    for name,files in raw.items():
        start,end = [datetime.fromisoformat(files[k].decode().strip()) for k in ("start","end")]
        require(start.tzinfo and start<=end,"Clock")
        status = int(files["exit"])
        category=kind(name)
        jobs.append(dict(job=name,category=category,start=start.isoformat(),end=end.isoformat(),
                         exit_code=status,seconds=int((end-start).total_seconds())))
        if category=="monitor" and status==0:
            for line in files["job.log"].splitlines():
                o=json.loads(line)
                pct,used,free,power=map(float,o["gpu_pct_used_mib_free_mib_power_w"].split(","))
                records.append(dict(utc=o["utc"],monitor=name,pct=pct,used_mib=used,free_mib=free,power_w=power,
                                    **{k:o[k] for k in ("root_bytes_free","data_bytes_free","anon_bytes",
                                                        "memory_bytes","run_allocated_kib")}))
    out.mkdir(parents=True)
    for rows,filename,key in ((jobs,"sessions.csv","start"),(records,"telemetry.csv","utc")):
        if not rows:
            continue
        with (out/filename).open("x",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(sorted(rows,key=lambda x:x[key]))
    elapsed={k:sum(t["seconds"] for t in jobs if t["category"]==k) for k in sorted({r["category"] for r in jobs})}
    gpu = [r for r in jobs if r["category"].startswith("GPU")]
    intervals = sorted((datetime.fromisoformat(r["start"]),datetime.fromisoformat(r["end"])) for r in gpu)
    require(all(i[1]<=j[0] for i,j in zip(intervals,intervals[1:])), "Overlapping GPU jobs")
    data = dict(scope="closed supervisors including failures, full wall clock rather than active kernel time",
                seconds=elapsed, gpu_wall_hours=sum(r["seconds"] for r in gpu)/3600,closed=len(jobs),
                nonzero_exits=sum(r["exit_code"]!=0 for r in jobs),telemetry_samples=len(records),
                outstanding=pending,log_package_sha256=sha256(folder/"logs.tar.gz"))
    write_json_exclusive(out/"resources.json",data)
    print(json.dumps(data))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--index-root",type=Path,required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    require(re.fullmatch("[bcde][0-9]{2}_resources[0-9]+",args.tag),"Run tag")
    base=args.index_root/RUN
    folder=base/args.tag
    guarded(base,True)
    pending=collect(folder)
    write_json_exclusive(folder/"open.json",pending)
    summarize(base,folder,args.out,pending)
