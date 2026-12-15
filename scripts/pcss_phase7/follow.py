"""Follow an active lease and optionally hand off to explicit diagnostic or L1 jobs, never formal training."""
import argparse
import hashlib
import json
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


def query(job):
    require(re.fullmatch("[a-z][a-z0-9_]{1,44}",job),"Lease name")
    folder=P7+"/log_"+job
    raw=remote(f"set -eu;cd {folder};test \"$PWD\" = \"$(pwd -P)\";cat BEGIN.json;echo '---';"
               "if test -f END.json;then cat END.json;else kill -0 $(cat pid);fi")
    raw,end=raw.split(b"---\n")
    first=json.loads(raw)
    require(first["budget"]==SEAL and first["job"]==job and first["command"][0]==PY,"Wrong lease")
    if end:
        last=json.loads(end)
        require(last["job"]==job and last["begin"]==hashlib.sha256(raw).hexdigest() and
                first["used_ns"]+last["elapsed_ns"]==last["total_ns"]<=162000*10**9,"Lease closure")
        return last
    return None


def follow(job,seconds):
    deadline=time.monotonic()+seconds
    failures=0
    while True:
        try:
            last=query(job)
            failures=0
        except RuntimeError:
            failures+=1
            if failures>=5:
                raise
            time.sleep(6)
            continue
        if last:
            print(job,last["status"],last["elapsed_ns"]/1e9,"total",last["total_ns"]/1e9,flush=True)
            return last
        if time.monotonic()>deadline:
            raise TimeoutError("Follow window expired, inspect existing job")
        time.sleep(16)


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
