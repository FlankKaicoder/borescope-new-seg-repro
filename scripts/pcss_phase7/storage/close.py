"""Pipeline for a completed formal arm. Never authorizes deletion or starts a new GPU job."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import re
from types import SimpleNamespace

from scripts.pcss_phase6b.p00.archive import require,load_bytes,digest,encoded,save_once,BATCHES
from scripts.pcss_phase6b.rotation.transfer import RECEIPT,PLAN
from ..preflight import OUT,HERE,P7
from ..publish import env,PY,remote
from ..receive import receive
from ..local_archive import seal
from . import client,scope


def collect(task,source,done,number,folder):
    arm=scope.TASKS[task]["arm"]
    base=scope.address(task,arm)
    stem=task.lower()+"_order"+number
    name=P7+"/"+stem
    cmd=(f'set -eu; umask 077; {env(source)}; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
         f'CUDA_VISIBLE_DEVICES=""; test "$(sha256sum {base}/DONE.json|cut -c1-64)" = {done}; '
         f'if ! test -e {name}; then {PY} -B -m scripts.pcss_phase7.a04.native_order --root {base} '
         f'--done-sha {done} --out {name} >&2; fi; test ! -L {name}; sha256sum {name}/orders.json')
    pin=remote(cmd).decode().split()[0]
    out=folder/("order"+number)
    receive(stem,out,["orders.json","orders.npz"],"orders.json",pin)
    require(json.loads(load_bytes(out/"orders.json"))["done"]==done,"Permutation identity")
    return out


def project(task,num,done,folder,out):
    inp=folder/("input"+num)
    private=folder/("summary"+num)
    orders=folder/("order"+num)
    gt=folder.parents[1]/"pcss-phase6a-audit-20261213"/"distribution"/"val_gt_instance_audit.csv"
    require(gt.resolve(strict=True)==gt and digest(load_bytes(inp/"DONE.json"))==done,"Formal input")
    if not (out/"REPLAY.json").exists():
        subprocess.run([sys.executable,"-B","-m","scripts.pcss_phase7.a04.run","--task",task,
                        "--arm",str(inp),"--done-sha",done,"--orders",str(orders),"--gt",str(gt),
                        "--private",str(private),"--out",str(out),"--workers","1"],cwd=HERE,check=True)
    require(private.is_dir(),"Missing private evidence")
    return inp


def close(args):
    require(scope.is_sha(args.done) and re.fullmatch("[0-9]{2}",args.number),"Identity")
    task,num=args.task,args.number
    folder=Path(os.environ["P7_ARCH"])/task
    out=OUT/task.lower()/("formal"+num)
    collect(task,args.source,args.done,num,folder)
    report=client.execute(SimpleNamespace(task=task,number=num,source=args.source,action="archive"))
    print("ARCHIVED",json.dumps(report),flush=True)
    if args.archive_only:
        return
    inp=project(task,num,args.done,folder,out)
    tag=task.lower()+"-formal"+num
    dest=folder.parent/BATCHES/tag
    receipt=load_bytes(dest/RECEIPT)
    plan=json.loads(load_bytes(dest/PLAN))
    require(digest(receipt)==report["receipt_sha256"],"Archive binding")
    evidence=client.replay_gate(task,plan,out,inp)
    seal(task.lower()+"-val"+num,[task+"/order"+num,task+"/summary"+num])
    meta=dict(status="PASS_FORMAL_ARCHIVE",task=task,receipt_sha256=digest(receipt),done_sha256=args.done,
              replay_sha256=evidence,archive_sha256=report["sha256"],protection=report["protection"],
              members=report["members"],archive_bytes=report["archived_bytes"],
              non_weight_readback=report["restored"],cpu_sample_epochs=plan["torch_cpu_epochs"])
    save_once(out/"ARCHIVE.json",encoded(meta))
    print("CLOSED",json.dumps(meta),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("task",choices=list(scope.TASKS))
    cli.add_argument("source")
    cli.add_argument("done")
    cli.add_argument("--number",default="01")
    cli.add_argument("--archive-only",action="store_true")
    close(cli.parse_args())
