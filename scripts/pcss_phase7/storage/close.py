"""Pipeline for a completed formal arm. Never authorizes deletion or starts a new GPU job."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import re
from types import SimpleNamespace

from scripts.pcss_phase6b.p00.archive import require,load_bytes,digest,encoded,save_once,BATCHES
from scripts.pcss_phase6b.rotation.transfer import RECEIPT,PLAN
from ..preflight import OUT,HERE,P7
from ..publish import env,PY,remote
from ..receive import receive
from ..account import bundle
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


def replay_pair(task,done,public,private):
    from ..a04.bootstrap import verify
    from ..replication.slots import SLOTS
    if task in SLOTS:
        from ..replication.eval import verify_replay
        verify_replay(task,done,public)
    require(verify(public)["done"]=={task:done},"Publication mismatch")
    with (public/"identities.csv").open(encoding="utf-8-sig",newline="") as f:
        items={f"{task}_{r['role']}_{int(r['epoch']):03d}.npz":r["sample"]
               for r in csv.DictReader(f) if r["task"]==task and r["sample"]}
    require(items and private.resolve(strict=True)==private and
            set(items)=={p.name for p in private.iterdir()} and
            all(digest(load_bytes(private/key))==pin for key,pin in items.items()),"Unverified private samples")
    return dict(replay=digest(load_bytes(public/"REPLAY.json")),samples=items)


def project(task,num,done,folder,out):
    inp=folder/("input"+num)
    private=folder/("summary"+num)
    orders=folder/("order"+num)
    gt=folder.parents[1]/"pcss-phase6a-audit-20261213"/"distribution"/"val_gt_instance_audit.csv"
    require(gt.resolve(strict=True)==gt and digest(load_bytes(inp/"DONE.json"))==done,"Formal input")
    if not (out/"REPLAY.json").exists():
        pending=folder/("publish_"+num+".json")
        if not pending.exists():
            attempt=uuid.uuid4().hex
            scratch=folder/("analysis_"+attempt)
            staging=out.parent/("stage_"+attempt)
            require(not out.exists() and not private.exists(),"Occupied output")
            from ..replication.slots import SLOTS
            module="replication.eval" if task in SLOTS else "a04.run"
            subprocess.run([sys.executable,"-B","-m","scripts.pcss_phase7."+module,"--task",task,
                            "--arm",str(inp),"--done-sha",done,"--orders",str(orders),"--gt",str(gt),
                            "--private",str(scratch),"--out",str(staging),"--workers","1"],cwd=HERE,check=True)
            save_once(pending,encoded(dict(task=task,done=done,attempt=attempt,
                                          pair=replay_pair(task,done,staging,scratch))))
        journal=json.loads(load_bytes(pending))
        attempt=journal["attempt"]
        require(journal["task"]==task and journal["done"]==done and re.fullmatch("[0-9a-f]{32}",attempt),
                "Invalid replay transaction")
        scratch=folder/("analysis_"+attempt)
        staging=out.parent/("stage_"+attempt)
        require(scratch.exists()!=private.exists() and journal["pair"]==
                replay_pair(task,done,staging,private if private.exists() else scratch),"Replay transaction mismatch")
        for source,destination in ((scratch,private),(staging,out)):
            if destination==private and private.exists():
                continue
            require(source.parent==destination.parent and source.resolve(strict=True)==source and
                    destination.resolve()==destination and not destination.exists() and
                    (source.is_relative_to(Path(os.environ["P7_ARCH"])/task) or
                     source.is_relative_to(OUT/task.lower())),"Invalid new publication")
            source.rename(destination)
    replay_pair(task,done,out,private)
    return inp


def sessions(task,num,folder,inp):
    arm=scope.TASKS[task]["arm"]
    stem=f"{task}/formal/{arm}/run/"
    names=remote(f"set -eu;cd {P7}/{stem};test \"$PWD\" = \"$(pwd -P)\";ls -1").decode().splitlines()
    require(names==[f"s{i:02d}" for i in range(1,len(names)+1)] and len(names)>0,"Session sequence")
    files=[task+"/CLAIM.json"]
    from scripts.pcss_phase7.architectures import dual
    for n in names:
        base=stem+n+"/"
        files.append(base+"ATTEMPT.json")
        if n==names[-1]:
            files.extend([base+"FINISHED.json",base+"in/POOL.json"])
            if task in ("D01","D03"):
                from ..paired.segments import segments
                path=P7+"/"+base+"in/POOL.json"
                doc=json.loads(remote(f'set -eu; test "$(readlink -f {path})" = {path}; cat {path}'))
                files.extend(base+"in/"+suffix for suffix in segments(task,doc,False))
        elif remote(f"if test -f {P7}/{base}HOLD.json;then echo HOLD;fi").strip()==b"HOLD":
            files.append(base+"HOLD.json")
        if dual.enabled(task):
            if n==names[-1] or remote(f"if test -f {P7}/{base}MOUNTS.json;then echo OK;fi").strip()==b"OK":
                files.append(base+"MOUNTS.json")
            else:
                require(base+"HOLD.json" in files,"Missing prior session mount and interruption evidence")
    dest=folder/("sessions"+num)
    bundle(files,dest)
    if task in ("D01","D03"):
        from ..paired.segments import check
        check(task,dest/stem/names[-1]/"in",False)
    result=json.loads(load_bytes(dest/stem/names[-1]/"FINISHED.json"))
    require(result["pool"]==digest(load_bytes(dest/stem/names[-1]/"in/POOL.json")) and
            json.loads(load_bytes(dest/task/"CLAIM.json"))["policy_sha256"]==
            json.loads(load_bytes(inp/"DONE.json"))["policy_sha256"],"Run log receipt")
    return digest(load_bytes(dest/"SHA256SUMS"))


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
    journal=sessions(task,num,folder,inp)
    seal(task.lower()+"-val"+num,[task+"/order"+num,task+"/summary"+num,task+"/sessions"+num])
    meta=dict(status="PASS_FORMAL_ARCHIVE",task=task,receipt_sha256=digest(receipt),done_sha256=args.done,
              replay_sha256=evidence,archive_sha256=report["sha256"],protection=report["protection"],
              sessions=journal,members=report["members"],archive_bytes=report["archived_bytes"],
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
