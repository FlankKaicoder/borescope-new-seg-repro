"""Publish immutable byte-verified source and launch a metered, SSH-independent process."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

from scripts.pcss_phase6b.remote import remote, run
from .preflight import HERE, P5,P6,P7,PY, require

COMMON = ["configs/pcss_phase7/budget.json","results/pcss_phase7/p00/dependencies.json"]
STORAGE = ["scripts/pcss_storage_r3/remote_exact_unlink.py","scripts/pcss_phase6b/p00/archive.py",
           *["scripts/pcss_phase6b/rotation/"+x+".py" for x in ("scope","transfer","server")]]


def normalize(name):
    path=(HERE/name).resolve(strict=True)
    require(path.relative_to(HERE).as_posix()==name and (name in COMMON+STORAGE or
            name.startswith(("scripts/pcss_phase7/","scripts/pcss_phase6b/","scripts/pcss_phase6/")))
            and path.suffix in (".py",".json"),"Publish source allowlist")
    raw=path.read_bytes().replace(b"\r\n",b"\n")
    if name.endswith(".py"):
        compile(raw,name,"exec")
    return raw


def version(tag):
    require(re.fullmatch("src_[a-z0-9_]{2,32}",tag), "Deployment name")
    return P7+"/"+tag


def publish(tag,files):
    root=version(tag)
    old=json.loads(remote(f"cat {P6}/T02/formal/j0/POLICY.json"))["implementation"]
    require(old["bundle"]=="e4faa9b127c22c156003e981040227be7aa417d3b77580acb93cabcc43b50604",
            "T02 engine source")
    names=sorted(set(COMMON+STORAGE+files+list(old["modules"])))
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w:gz") as tar:
        pins=[]
        for name in names:
            body=normalize(name)
            pin=hashlib.sha256(body).hexdigest()
            require(name not in old["modules"] or pin==old["modules"][name],"P6 runtime compatibility")
            pins.append(pin+"  "+name+"\n")
            info=tarfile.TarInfo(name)
            info.size,info.mode=len(body),0o600
            tar.addfile(info,io.BytesIO(body))
        table="".join(pins).encode()
        info=tarfile.TarInfo("SOURCE.SHA256")
        info.size,info.mode=len(table),0o600
        tar.addfile(info,io.BytesIO(table))
    data=buf.getvalue()
    pin=hashlib.sha256(data).hexdigest()
    cmd=(f"set -eu; umask 077; test ! -L {P7}; mkdir -p {P7}; mkdir {root}; cd {root}; "
         f"cat >source.tgz; echo '{pin}  source.tgz'|sha256sum -c -; tar -xzf source.tgz; "
         "sha256sum --quiet -c SOURCE.SHA256")
    print(remote(cmd,data).decode().strip(),tag,pin,len(names))


def env(tag):
    root=version(tag)
    return f"cd {root}; sha256sum --quiet -c SOURCE.SHA256; export PYTHONPATH={root}:{P5} PYTHONDONTWRITEBYTECODE=1"


def launch(tag,job,seed,timeout,module,argv):
    require(re.fullmatch("[a-z][a-z0-9_]{1,44}",job) and seed in (42,142) and
            re.fullmatch("[a-z0-9_]+[.][a-z0-9_]+",module) and 20<=timeout<=36000,"Invalid job")
    folder=P7+"/log_"+job
    cmd=shlex.join([PY,"-B","-u","-m","scripts.pcss_phase7.engine.supervise",job,str(timeout),module,*argv])
    print(run(f"""{env(tag)}
mkdir {folder}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED={seed}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
export XDG_CACHE_HOME={folder}/cache MPLCONFIGDIR={folder}/mpl YOLO_CONFIG_DIR={folder}/ultra
nohup {cmd} </dev/null >{folder}/job.log 2>&1 &
echo $! >{folder}/pid
cat {folder}/pid""").decode())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("files",nargs="+")
    a=cli.parse_args()
    publish(a.tag,a.files)
