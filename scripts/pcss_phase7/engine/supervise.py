"""One GPU lease per process group. Never overlap, silently skip an unfinished lease or refund a failed run."""
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from scripts.pcss_phase6b.monitor import sample
from tools.exp18.common import sha256,require,write_json_exclusive

BASE=Path("/root/p7_20261215")
SRC=Path(__file__).resolve().parents[3]
PLAN=SRC/"configs/pcss_phase7/budget.json"
PIN="055ae705f55e749162e58d2ab07390618b8314bcfb40c2a767649edf1f304dca"
LIMIT=162000


def usage():
    used=0
    for folder in sorted(BASE.glob("log_*")):
        if (folder/"BEGIN.json").exists():
            start=json.loads((folder/"BEGIN.json").read_bytes())
            end=json.loads((folder/"END.json").read_bytes())
            require(start["budget"]==PIN and end["begin"]==sha256(folder/"BEGIN.json") and
                    end["elapsed_ns"]>0 and end["job"]==folder.name[4:],"Unaccounted lease")
            used+=end["elapsed_ns"]
    return used


def run(job,limit,module,argv):
    require(SRC.parent==BASE and SRC.resolve(strict=True)==SRC and sha256(PLAN)==PIN and
            re.fullmatch("[a-z][a-z0-9_]{1,44}",job) and re.fullmatch("[a-z0-9_]+[.][a-z0-9_]+",module),
            "Unbound task source")
    folder=BASE/("log_"+job)
    require(folder.resolve(strict=True)==folder and not (folder/"BEGIN.json").exists(),"Job identity")
    require(not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip(),
            "GPU already in use")
    used=usage()
    require(20<=limit<=36000 and used+(limit+30)*10**9<=LIMIT*10**9,"GPU wall time reservation")
    params=[sys.executable,"-u","-B","-m","scripts.pcss_phase7."+module,*argv]
    start=time.monotonic_ns()
    begin=write_json_exclusive(folder/"BEGIN.json",dict(job=job,budget=PIN,source=sha256(SRC/"source.tgz"),
        utc_ns=time.time_ns(),used_ns=used,limit_s=limit,command=params,seed=os.environ["PYTHONHASHSEED"]))
    status="FAILED"
    proc=None
    try:
        with (folder/"telemetry.jsonl").open("x") as f:
            proc=subprocess.Popen(params,stdin=subprocess.DEVNULL,start_new_session=True,
                                  env=dict(os.environ,P7_LEASE=str(folder),P7_TOKEN=begin["sha256"]))
            while True:
                stats=sample(BASE)
                print(json.dumps(stats),file=f,flush=True)
                left=limit-(time.monotonic_ns()-start)/1e9
                if left<=0 or stats["root_bytes_free"]<8*2**30:
                    status="TIMEOUT" if left<=0 else "CAPACITY_HOLD"
                    break
                try:
                    code=proc.wait(timeout=min(45,left))
                except subprocess.TimeoutExpired:
                    continue
                status="PASS" if code==0 else "HOLD"
                break
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=5)
        elapsed=time.monotonic_ns()-start
        entry=dict(job=job,begin=begin["sha256"],status=status,exit=proc.returncode if proc else None,
                   elapsed_ns=elapsed,total_ns=used+elapsed,utc_ns=time.time_ns())
        write_json_exclusive(folder/"END.json",entry)
        print("LEASE",entry,flush=True)
    require(status=="PASS","Job failed")


if __name__=="__main__":
    with (BASE/"gpu.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:])
