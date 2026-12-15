"""Receive closed, short engineering runs on Windows. Never gathers an experiment tree."""
import argparse
import io
import json
from pathlib import Path
import re
import shlex
import tarfile
import zipfile

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.p00.archive import RUN, guarded, save_once, encoded, require, load_bytes, digest
from scripts.pcss_phase6b.rotation.scope import ROOT, JOBS, ROLES


def expected():
    items = ["START.json","DONE.json","RESUME.json","POLICY.json","epochs.jsonl","steps.jsonl","val/epoch_005.json"]
    for epoch in (0,5):
        items.extend(f"checkpoints/E{epoch:03}.{s}" for s in ("pt","receipt.json"))
    for key in JOBS:
        items.extend(f"val/{s}_005_{key}.json" for s in ("begin","validation"))
    for role in ROLES:
        items.extend(f"predictions/005_{role}.{ext}" for ext in ("json","npz"))
    items += ["run/s01/ATTEMPT.json","run/s01/FINISHED.json","run/s01/in/POOL.json"]
    return sorted(items)


def fetch(root, task, trial, arm, name, pin, job):
    require(re.fullmatch("T0[1-8]",task) and re.fullmatch("smoke[0-9]{2}",trial)
            and arm in ("j0","j1","pcss") and re.fullmatch("[cde][a-z0-9_]+",job)
            and re.fullmatch("[cde][0-9]{2}",name) and re.fullmatch("[a-f0-9]{64}",pin),
            "Unknown short run")
    src = f"{ROOT}/{task}/{trial}/{arm}"
    log = f"{ROOT}/log_{job}"
    base = root/RUN
    guarded(base,True)
    out = base/name/trial/arm
    require(out.resolve()==out, "Untrusted destination")
    out.mkdir(parents=True,exist_ok=True)
    guarded(out,True)
    files = expected()
    names = shlex.join(files)
    check = f'cd {src}; test "$(cat {log}/exit)" = 0; test "$(sha256sum DONE.json | cut -c1-64)" = {pin}; '
    check += f'for f in {names}; do test -f "$f" && test ! -L "$f" && test "$(readlink -f "$f")" = "$PWD/$f" || exit 1; done; '
    index = remote.run(check+"sha256sum "+names)
    digests = {row[66:]:row[:64] for row in index.decode().splitlines()}
    require(list(digests)==files and digests["DONE.json"]==pin, "Inventory mismatch")
    for i in range(0,len(files),6):
        block = files[i:i+6]
        for file in block:
            path = out/file
            path.parent.mkdir(exist_ok=True,parents=True)
            guarded(path.parent,True)
        needed = [file for file in block if not (out/file).exists()]
        if needed:
            data = remote.run(check+"tar -cf - "+shlex.join(needed))
            with tarfile.open(fileobj=io.BytesIO(data),mode="r:") as tar:
                require(tar.getnames()==needed,"Unexpected membership")
                for member in tar:
                    require(member.isfile() and member.size<256*2**20, "Unexpected member type or size")
                    body = tar.extractfile(member).read()
                    require(digest(body)==digests[member.name] and len(body)==member.size,"Transfer identity")
                    save_once(out/member.name,body)
        for file in block:
            require(digest(load_bytes(out/file))==digests[file],"Received file differs")
            if file.endswith((".pt",".npz")):
                with zipfile.ZipFile(out/file) as pack:
                    require(pack.testzip() is None and len(set(pack.namelist()))==len(pack.namelist()),"ZIP integrity")
    require(remote.run(check+"sha256sum "+names)==index,"Closed trial changed")
    for e in (0,5):
        ck = f"checkpoints/E{e:03}"
        receipt = json.loads(load_bytes(out/(ck+".receipt.json")))
        require(receipt["file"]==ck+".pt" and receipt["sha256"]==digests[ck+".pt"]
                and receipt["step"]==e*21 and receipt["bytes"]==(out/(ck+".pt")).stat().st_size, "Checkpoint")
    gate = json.loads(load_bytes(out/"DONE.json"))
    require(gate["status"]=="TRAIN_COMPLETE" and gate["stage"]=="smoke" and gate["arm"]==arm
            and gate["effective_updates"]==105 and gate["val_passes"]==4 and gate["resume_sha256"]==digests["RESUME.json"]
            and gate["start_sha256"]==digests["START.json"] and gate["TEST"]==gate["amp_skips"]==0,"Not a passed trial")
    save_once(out/"SHA256SUMS",index)
    receipt = dict(task=task,stage=trial,arm=arm,files=len(files),inventory=digest(index),
                   done_sha256=pin,bytes=sum((out/x).stat().st_size for x in files),status="PASS")
    save_once(out/"RECEIVED.json",encoded(receipt))
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--index-root", type=Path,required=True)
    for arg in ("task","trial","arm","name","pin","job"):
        p.add_argument("--"+arg,required=True)
    opts = vars(p.parse_args())
    fetch(opts.pop("index_root"),**opts)
