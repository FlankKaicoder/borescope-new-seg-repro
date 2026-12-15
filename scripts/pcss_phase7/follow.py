"""Follow an active lease and optionally hand off to explicit diagnostic or L1 jobs, never formal training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
from .publish import launch,remote,P7,PY
from .preflight import require,PLAN

SPEC="a4e61894c98c3cf4d952ec0f0d5ee53c6c0b155cdf365eedd810d5e89bd7fd6b"
PINS={
    "src_cal01":"dc32edc20e891a2aac2c89b30a99d4ab05029e9f8dccec6a974007b7e2f266af",
    "src_u32_02":"3c2e15e9a49a7753b4e540ec56c996eee6f132d157a4f382ab440c45cf88aa38",
    "src_a01_03":"a0f85033565b027ab6cc370f44c5a53bac971f7188c0758ee596144b029fcfe2",
    "src_a01_02":"f90e05ac8f7b626a7c503e781f9c3e8df36131fa6ddb49e538f1102e7545a4c6",
    "src_a03_01":"4ff4e4367244417e89980e422d0e60347b25b57bffa26d6cafbe487dc2d3e590",
    "src_kd01":"0cabe46b7ee280d7aab82344e2c0895ed99aacc779e5a98fa901109c0daa36a6",
}
QUAL=P7+"/a03_input/QUALIFICATION.json"
QUEUE={
    "a02_cal142_01":("src_cal01",142,770,"stages.a02",
                     ["--spec",P7+"/a02_states/spec.json","--sha",SPEC,"--seed","142","--mode","calibration"]),
    "b02_l101":("src_u32_02",42,480,"engine.probe",["B02","1"]),
    "a01_probe_02":("src_a01_03",42,1400,"a01.probe",[]),
    "a01_probe_01":("src_a01_02",42,1400,"a01.probe",[]),
    "a03_spatial01":("src_a03_01",42,1800,"a03.spatial",["--qual",QUAL,"--states",P7+"/a02_states"]),
    "d03_cal_01":("src_a03_01",42,1250,"paired.calibrate",
                  ["--qual",QUAL,"--support",P7+"/a03_q2_01/SUPPORT.json"]),
    "b03_diag_01":("src_kd01",42,900,"kd.diagnose",[]),
    **{f"a02_hist{seed}_01":("src_cal01",seed,3200 if seed==42 else 1300,"stages.a02",
        ["--spec",P7+"/a02_states/spec.json","--sha",SPEC,"--seed",str(seed),"--mode","history"]) for seed in (42,142)}
}
SEAL=hashlib.sha256(PLAN.read_bytes()).hexdigest()


def remember(job,begin,data):
    """Cache only the last complete resource sample. Never infer completion or charge time here."""
    if not os.environ.get("P7_ARCH") or not data.endswith(b"\n"):
        return
    from scripts.pcss_phase6b.p00.archive import encoded,guarded,save_once
    sample=json.loads(data)
    fields=("utc","gpu_pct_used_mib_free_mib_power_w","memory_bytes","anon_bytes",
            "root_bytes_free","data_bytes_free","run_allocated_kib")
    require(re.fullmatch("[a-z][a-z0-9_]{1,44}",job) and set(sample)==set(fields)
            and all(type(sample[key]) is int and sample[key]>=0 for key in fields[2:]),
            "Unexpected observation")
    cache=Path(os.environ["P7_ARCH"])
    for component in ("observations",job):
        guarded(cache,True)
        cache=cache/component
        cache.mkdir(exist_ok=True)
    record=encoded(dict(job=job,begin=hashlib.sha256(begin).hexdigest(),sample=sample))
    save_once(cache/(hashlib.sha256(record).hexdigest()+".json"),record)


def query(job,*,snapshot=False):
    require(re.fullmatch("[a-z][a-z0-9_]{1,44}",job),"Lease name")
    folder=P7+"/log_"+job
    raw=remote(f"set -eu;cd {folder};test \"$PWD\" = \"$(pwd -P)\";cat BEGIN.json;echo '---';"
               "if test -f END.json;then cat END.json;else kill -0 $(cat pid);fi"+
               (";echo '---';if test -s telemetry.jsonl;then tail -1 telemetry.jsonl;fi" if snapshot else ""))
    raw,end,*sample=raw.split(b"---\n")
    first=json.loads(raw)
    require(first["budget"]==SEAL and first["job"]==job and first["command"][0]==PY,"Wrong lease")
    if end:
        last=json.loads(end)
        require(last["job"]==job and last["begin"]==hashlib.sha256(raw).hexdigest() and
                first["used_ns"]+last["elapsed_ns"]==last["total_ns"]<=162000*10**9,"Lease closure")
        return last
    if snapshot and len(sample)==1:
        remember(job,raw,sample[0])
    return None


def follow(job,seconds):
    deadline=time.monotonic()+seconds
    failures=0
    next_sample=0
    while True:
        try:
            sample=time.monotonic()>=next_sample
            last=query(job,snapshot=sample)
            if sample:
                next_sample=time.monotonic()+240
            failures=0
        except RuntimeError as exc:
            failures+=1
            transient=any(m in str(exc).lower() for m in (
                "timed out","connection closed","connection reset","broken pipe","connection refused",
                "could not resolve hostname","no route to host","connection aborted"))
            if not transient or time.monotonic()>=deadline:
                raise
            if failures in (1,5) or failures%20==0:
                print(job,"SSH unavailable, retry existing receipt only",failures,flush=True)
            time.sleep(min(120,6*2**min(failures-1,5),max(0,deadline-time.monotonic())))
            continue
        if last:
            print(job,last["status"],last["elapsed_ns"]/1e9,"total",last["total_ns"]/1e9,flush=True)
            return last
        if time.monotonic()>deadline:
            raise TimeoutError("Follow window expired, inspect existing job")
        time.sleep(60 if seconds>=1800 else 16)


def start(job):
    source,seed,limit,module,argv=QUEUE[job]
    if module!="engine.probe":
        argv=argv+["--out",P7+"/"+job]
    raw=remote(f"set -eu;cd {P7};test ! -e log_{job}; test ! -e {job};"
               f"test -z \"$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\";"
               f"sha256sum {source}/source.tgz;df -B1 --output=avail .|tail -1")
    require(raw.split()[0].decode()==PINS[source] and int(raw.split()[-1])>9*2**30,"Sources or disk")
    launch(source,job,seed,limit,module,argv)
    print("STARTED",job,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("job")
    cli.add_argument("--seconds",type=int,default=36000)
    cli.add_argument("--then",nargs="+",choices=QUEUE)
    args=cli.parse_args()
    job=args.job
    last=follow(job,args.seconds)
    for job in args.then or []:
        require(last["status"]=="PASS" and last["exit"]==0,"Inspect prior job first")
        time.sleep(3)
        start(job)
        time.sleep(5)
        last=follow(job,QUEUE[job][2]+90)
