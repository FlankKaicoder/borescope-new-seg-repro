"""Read-only checks. The live and archive stages can be run in parallel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.delivery import archives as audit, live
from scripts.pcss_phase6b.p00.archive import encoded, require, save_once, load_bytes, digest

HERE = Path(__file__).resolve().parents[2]
PLAN = HERE/"configs/pcss_phase7/budget.json"
OUT = HERE/"results/pcss_phase7"
P7 = "/root/p7_20261215"
P6 = "/root/p6final_20261214"
P5 = "/root/p5h200_y26_seed42_20261210_r3/source"
PY = "/root/p5env_y26_seed42_20261210/.venv/bin/python"
PINS = {
    "environment": ("../p5env_y26_seed42_20261210/ENVIRONMENT.json","7e123028b75832b5f4e29fa3a0c4af5ae2032d91f91f6cb87acbb597ddf7f272"),
    "nano": ("../p5env_y26_seed42_20261210/yolo26n-seg.pt","361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"),
    "small": ("model_inputs01/yolo26s-seg.pt","3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4"),
    "teacher": ("model_inputs01/dinov2_vits14_pretrain.pth","b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"),
    "B05": ("b05_distill_formal_01/prefix_final.pt","e485da55701013052c6a8c248e216355d73a5e4c7e1178510deb944eeb4baad6"),
    "Q0": ("../autodl-tmp/exp17_j2_engineering_20261122/data/j2_521_formal_trusted_pair_manifest.json","fe6a36601c6c8d90cfddfc19ab58335552c18653b66f3535e84c97b4c222dc22")}
TABLES = {"files.csv":"2831cd261ce1a4314935c6585d0dce7f051769fbc439c2f013a64cd88d49a606",
          "index.csv":"445a672589dc6dced23da678ada9799796aea4339cb38c6dd0701d51f5d4a185"}


def budget():
    b = json.loads(PLAN.read_bytes())
    slots = b["slots"]
    require(len({x["id"] for x in slots}) == len(slots) == 16 and
            {k:sum(x["kind"] == k for x in slots) for k in b["updates"]} ==
            {"H200":9,"F50":4,"P2000":3}, "Core identities")
    for key, steps in (("target",48000),("limit",69000)):
        require(sum(v*b[key][k] for k,v in b["updates"].items())==b[key]["updates"]==steps, "Total updates")
    require(b["limit"]==dict(H200=13,F50=8,P2000=3,updates=69000,seconds=162000), "Authorization")
    typ,low,high = [round(sum(s["hours"][i] for s in slots),3) for i in range(3)]
    return dict(sha256=digest(PLAN.read_bytes()),tasks=len(slots),target=b["target"],limit=b["limit"],
                typical_h=typ,range_h=[low,high],midpoint_h=round((low+high)/2,3))


def site():
    script = """
import hashlib,datetime,json,shutil,subprocess
from pathlib import Path
def query(k):
 return subprocess.check_output(['nvidia-smi','--query-'+k,'--format=csv,noheader,nounits'],text=True).splitlines()
gpu=query('gpu=name,memory.total,memory.used,utilization.gpu')
jobs=query('compute-apps=pid,used_gpu_memory')
if len(gpu)!=1 or jobs:raise RuntimeError('GPU busy or topology changed')
pins={}
for name,(rel,pin) in files.items():
 path=Path.cwd()/rel
 if path.resolve(strict=True)!=Path(__import__('os').path.abspath(path)) or not path.is_file():raise ValueError(name)
 with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
 if actual!=pin:raise ValueError(name)
 pins[name]=actual
print(json.dumps(dict(observed=datetime.datetime.now().astimezone().isoformat(),gpu=gpu,gpu_jobs=len(jobs),
 memory=int(Path('/sys/fs/cgroup/memory.max').read_text()),pins=pins,
 free=[shutil.disk_usage(s).free for s in ('/','/root/autodl-tmp','/dev/shm')])))
"""
    return json.loads(remote.remote(f"cd {P6} && CUDA_VISIBLE_DEVICES='' {PY} -B -",
                                    ("files="+repr(PINS)+"\n"+script).encode()))


def reverify(a,root,pins,anchor):
    folder=a/"_packages"
    start=audit.snapshot(folder,False)
    tbl=audit.indexes(root,start)
    rows=[]
    for i,name in enumerate(start,1):
        if name in audit.FORMAL:
            rows.append(audit.one(root,name,i,pins,False))
            print(name,rows[-1]["restored"],flush=True)
    require(audit.snapshot(folder,False)==start and TABLES==tbl==audit.indexes(root,start) and len(rows)==8,"Archive changed")
    return dict(rows=rows,tables=tbl,anchor=anchor)


def on_server(root,pins,anchor):
    history=live.historical(root)
    checks=[live.arm(root,name,ident,pins) for name,ident in live.FORMAL.items()]
    return dict(status="PASS_LIVE_PROTECTION",historical=history,arms=checks,pch=live.headers(root),
                train=live.replays(),evidence_sha256=anchor)


def freeze(a,local,root,pins,anchor):
    checked=json.loads(load_bytes(local/"P6_LIVE.json"))
    h=checked["historical"]
    require(checked["status"]=="PASS_LIVE_PROTECTION" and h["differences"]==0 and
            h["protected_file_count"]==19402 and checked["train"]["epochs_verified"]==800 and
            anchor==checked["evidence_sha256"],"Protection")
    keep={}
    for task in checked["arms"]:
        ident=task["task"]
        tag=("c" if int(ident[1:])<=3 else "d")+ident[1:]
        bundle=a/"_packages"/(tag+"-formal-01")
        raw=load_bytes(bundle/"REMOTE_INVENTORY.json")
        require(digest(load_bytes(bundle/"VERIFIED.json"))==pins[ident]==task["receipt"] and
                digest(raw)==json.loads(load_bytes(bundle/"VERIFIED.json"))["remote_inventory_sha256"],"Plan pin")
        inv=json.loads(raw)
        points=set(task["epochs"])|{5,40,50,80,100,120,150,175,180,185,190,195,200}
        info={r["relative"]:r["sha256"] for r in inv["members"] if r["relative"].startswith("checkpoints/")
              and r["relative"].endswith(".pt") and int(r["relative"][-6:-3]) in task["epochs"]}
        require(len(info)==len(task["epochs"]) and set(inv["protection"]["best"].values())<=points,"Role endpoints")
        keep[ident]=dict(inventory=digest(raw),checkpoints=info,prediction_epochs=sorted(points-{0}))
    require(sum(len(x["checkpoints"]) for x in keep.values())==39 and len(keep)==8,"Incomplete protection")
    require({k:audit.pin(root/k) for k in TABLES}==TABLES,"Indexes")
    return dict(status="PASS_DEPENDENCIES",budget=budget(),server=site(),windows_free=shutil.disk_usage(local).free,
                tables=TABLES,historical={k:h[k] for k in ("roots","protected_file_count","protected_endpoint_count",
                "differences","snapshot_sha256")},train=checked["train"],prior_arms=keep,validation_only=True,
                archived_reference=anchor,server_members=sum(x["members_hashed"] for x in checked["arms"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["server","windows","freeze","budget"])
    mode=parser.parse_args().mode
    if mode=="budget":
        print(budget())
    else:
        a,local=map(lambda k:Path(os.environ[k]),("P6_ARCH","P7_ARCH"))
        root=a.parent.parent
        pins,anchor=audit.anchors(False)
        if mode=="freeze":
            data=freeze(a,local,root,pins,anchor)
            dest=OUT/"p00"
            dest.mkdir(exist_ok=True,parents=True)
            save_once(dest/"dependencies.json",encoded(data))
            print(data["status"],data["server"]["free"],data["budget"])
        else:
            data=on_server(root,pins,anchor) if mode=="server" else reverify(a,root,pins,anchor)
            with (local/("P6_LIVE.json" if mode=="server" else "P6_REVERIFY.json")).open("x") as f:
                json.dump(data,f)
