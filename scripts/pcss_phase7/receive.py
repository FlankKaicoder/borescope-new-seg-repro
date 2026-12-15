"""Transfer an explicit short run or a job receipt, check it twice, then seal it locally."""
import argparse
import io
import json
import os
from pathlib import Path
import re
import shlex
import tarfile
import zipfile

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.engine.receive import expected
from scripts.pcss_phase6b.p00.archive import guarded,save_once,encoded,require,load_bytes,digest
from .preflight import P7,PLAN
from .local_archive import seal

SLOTS={s["id"]:s for s in json.loads(PLAN.read_bytes())["slots"]}


def receive(folder,out,files,pin_name,pin):
    names=shlex.join(files)
    require(re.fullmatch("[A-Za-z0-9_/]+",folder) and re.fullmatch("[0-9a-f]{64}",pin)
            and out.is_relative_to(Path(os.environ["P7_ARCH"])) and out.resolve()==out
            and len(files)==len(set(files)) and pin_name in files,"Scope")
    out.mkdir(parents=True,exist_ok=True)
    guarded(out,True)
    check=(f'cd {P7}/{folder}; test "$PWD" = "$(pwd -P)"; test "$(sha256sum {pin_name} | cut -c1-64)" = {pin}; '
           f'for f in {names}; do test -f "$f" && test ! -L "$f" && test "$(readlink -f "$f")" = "$PWD/$f" || exit 1; done; ')
    inventory=remote.run(check+"sha256sum "+names)
    refs={r[66:]:r[:64] for r in inventory.decode().splitlines()}
    require(list(refs)==files and refs[pin_name]==pin,"Remote index mismatch")
    needed=[]
    for name in files:
        p=out/name
        p.parent.mkdir(parents=True,exist_ok=True)
        guarded(p.parent,True)
        if not p.exists():
            needed.append(name)
    if needed:
        raw=remote.run(check+"tar -cf - "+shlex.join(needed))
        with tarfile.open(fileobj=io.BytesIO(raw),mode="r:") as tar:
            require(tar.getnames()==needed,"Unexpected membership")
            for m in tar:
                require(m.isfile() and m.size<384*2**20,"Unexpected member")
                data=tar.extractfile(m).read()
                require(digest(data)==refs[m.name] and m.size==len(data),"Member SHA256")
                save_once(out/m.name,data)
    for name in files:
        require(digest(load_bytes(out/name))==refs[name],"Readback")
        if name.endswith((".pt",".npz")):
            with zipfile.ZipFile(out/name) as z:
                require(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),"Invalid archive")
    require(remote.run(check+"sha256sum "+names)==inventory,"Remote set changed")
    save_once(out/"SHA256SUMS",inventory)
    print("PASS",folder,len(files),digest(inventory),flush=True)
    return refs


def smoke(task,trial,pin):
    arm=SLOTS[task]["arm"]
    require(re.fullmatch("smoke[0-9]{2}",trial) and arm!="pre","Unknown trial")
    folder=f"{task}/{trial}/{arm}"
    dest=Path(os.environ["P7_ARCH"])/folder
    from .architectures import dual
    if dual.enabled(task):
        with dual.for_task(task):
            refs=dual.receive_smoke(folder,dest,expected(),"DONE.json",pin)
    else:
        refs=receive(folder,dest,expected(),"DONE.json",pin)
    d=json.loads(load_bytes(dest/"DONE.json"))
    require(d["status"]=="TRAIN_COMPLETE" and d["stage"]=="smoke" and d["arm"]==arm and
            d["effective_updates"]==105 and d["val_passes"]==4 and d["resume_sha256"]==refs["RESUME.json"] and
            d["start_sha256"]==refs["START.json"] and d["TEST"]==d["amp_skips"]==0,"Smoke gate failed")
    for e in (0,5):
        ck=f"checkpoints/E{e:03}"
        receipt=json.loads(load_bytes(dest/(ck+".receipt.json")))
        require(receipt["file"]==ck+".pt" and receipt["sha256"]==refs[ck+".pt"] and
                receipt["step"]==e*21 and receipt["bytes"]==(dest/(ck+".pt")).stat().st_size,"State")
    if task in ("D01","D03"):
        from .paired.segments import smoke_children
        smoke_children(task,folder,dest)
    seal(task.lower()+"-"+trial,[folder])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=SLOTS)
    p.add_argument("trial")
    p.add_argument("pin")
    args=p.parse_args()
    smoke(args.task,args.trial,args.pin)
