"""Read-only acceptance of the R3 inventory, current formal retention and frozen TRAIN replays."""
import argparse
import base64
import json
from pathlib import Path
import re
from types import SimpleNamespace
import zlib

from scripts.pcss_storage_r3 import protect as r3
from scripts.pcss_phase6b import remote
from scripts.pcss_phase6b.analysis.common import read, safe, save_json
from scripts.pcss_phase6b.p00.archive import RUN, BATCHES, digest, load_bytes, require
from scripts.pcss_phase6b.rotation import pch, windows
from scripts.pcss_phase6b.rotation.report import report
from scripts.pcss_phase6b.rotation.scope import ROOT, retained
from .archives import FORMAL, OUTPUT, anchors
from .evidence import PREFIX, PUBLIC


def historical(root):
    source = root/"exp18/pcss-phase6a-storage-governance-20261214/final-protection"
    old = load_bytes(source/"PROTECTED_AFTER.json")
    require(digest(old)=="3b182134214d413794eec325c48084095a335b4c4e36f0454bde690c7cc8b877", "R3 anchor")
    prior = json.loads(old)
    raw = load_bytes(source/"PROTECTED_SNAPSHOT_BINDINGS.json")
    require(digest(raw)==prior["snapshot_bindings_sha256"], "R3 plan")
    spec = json.loads(raw)
    program = load_bytes(r3.REMOTE)
    require(digest(program)==spec["source_sha256"] and not set(spec["roots"].values()) & r3.OMIT,
            "Use the frozen R3 read-only verifier and exclusions")
    require(len(spec["files"])==19402 and len(spec["roots"])==93 and len(spec["endpoints"])==59,
            "Historical protection coverage")
    env, = [p for p,v in spec["roots"].items() if v=="active_venv_root_key_files"]
    require(env=="/root/autodl-tmp/borescope-new-seg-repro/.venv", "Historical interpreter")
    header = b"PAYLOAD = "+repr(base64.b64encode(zlib.compress(raw))).encode()+b"\n"
    out = remote.remote("CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 "+env+"/bin/python -B -", header+program)
    now = json.loads(zlib.decompress(base64.b64decode(out)))
    keys = ("files","protected_roots_stats","cpu_load","snapshot_sha256","environment_versions")
    require(now["status"]=="PASS" and all(now[k]==prior[k] for k in keys) and
            digest(r3.endpoint_bytes(spec["endpoints"],now["files"]))==prior["protected_endpoints_csv_sha256"],
            "Historical protection differs")
    fields = ("observed_at","protected_file_count","protected_file_bytes","protected_endpoint_count",
              "snapshot_sha256","category_counts","environment_versions","cpu_load")
    return dict(roots=len(spec["roots"]),differences=0,**{k:now[k] for k in fields})


def arm(root, tag, ident, pins):
    task, seed, branch = ident
    batch = root/RUN/BATCHES/tag
    proof = read(PUBLIC/tag[:3]/"rotation01.json")
    token = proof["retention"]["permit_sha256"]
    require(proof==report(batch,task,branch,token) and pins[task]==proof["verified_receipt"], "Archived retention")
    plan, permit = [read(batch/k) for k in ("REMOTE_INVENTORY.json","PERMIT.json")]
    arg = SimpleNamespace(task=task,arm=branch,index_root=root,source="rotation_src01",permit_sha256=token)
    event = windows.remote_check(arg,batch,plan,permit,False)
    require(event["status"]=="AUDITED" and len(event["protected"])==proof["retention"]["retained"],
            "Live arm audit failed")
    return dict(task=task,seed=seed,arm=branch,permit=token,confirmed_absent=len(event["deleted"]),
                members_hashed=len(event["protected"]),cpu_reloaded=sorted(retained(plan["protection"])),
                epochs=proof["retained_epochs"],receipt=pins[task])


def headers(root):
    prior = read(PUBLIC/"b04/pch_rotation01.json")
    raw = load_bytes(root/RUN/BATCHES/"d00-pch-01/PCH_PERMIT.json")
    require(prior["status"]=="CONFIRMED" and prior["permit"]==digest(raw), "PCH retention")
    permit = json.loads(raw)
    rows = pch.check(permit["frozen"])
    command = pch.command(SimpleNamespace(source="pch_src01",pin=prior["permit"]), "audit")
    event = json.loads(remote.remote(command,windows.line(dict(permit=permit))))["result"]
    require(event["status"]=="CONFIRMED" and event["permit_sha256"]==prior["permit"]
            and event["removed"]==[r["relative"] for r in rows]
            and event["logical_bytes"]==prior["logical_bytes"]
            and event["count"]==event["terminal_checks"]==len(rows)==10,"PCH audit failed")
    return dict(absent=len(rows),terminal_checks=event["terminal_checks"],permit=prior["permit"])


def replays():
    files = {"b05_distill_formal_01/prefix_final.pt":PREFIX}
    for seed in (42,142):
        held = read(PUBLIC/f"b04/strict_cpu_{seed}_01.json")
        audit = read(PUBLIC/("d05" if seed==42 else "d08")/"formal_replay01.json")
        require(held["checked"]==4200 and audit["status"]=="PASS_FORMAL_STEP_IDENTITIES" and
                all(audit[k]==held[k] for k in ("rows_sha256","seed","manifest","plan","shards")),
                "Replay evidence")
        files[f"rs_strict_a0_{seed}_01/VERIFIED.json"]=held["shards"][0]
        files[f"rs_a0_{seed}_merged01/SEALED.json"]=held["manifest"]
        files[f"rs_plan_a0_{seed}_01/SEALED.json"]=held["plan"]
    script = r"""
import hashlib,json
from pathlib import Path
def get(rel,pin):
    p=Path.cwd()/rel
    assert p.is_file() and p.resolve(strict=True)==p and p.stat().st_nlink==1
    data=p.read_bytes()
    assert hashlib.sha256(data).hexdigest()==pin
    return data
count=0
for name,pin in files.items():
    raw=get(name,pin)
    if not name.endswith("/SEALED.json"):continue
    rows=json.loads(raw)["epochs"]
    assert len(rows)==200
    for i,row in enumerate(rows,1):
        assert row["file"]==f"E{i:03}.jsonl.gz" and row["epoch"]==i
        assert len(get(Path(name).parent/"epochs"/row["file"],row["sha256"]))==row["bytes"]
        count+=1
print(count)
"""
    count = int(remote.remote(f"cd {ROOT} && CUDA_VISIBLE_DEVICES='' {windows.PYTHON} -B -",
                              ("files="+repr(files)+"\n"+script).encode()))
    require(count==800,"Incomplete TRAIN ledgers")
    return dict(epochs_verified=count,masters=len(files),prefix=PREFIX)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    root=safe(a.index_root)
    out=a.out.absolute()
    require(safe(out.parent)==OUTPUT and re.fullmatch(r"live[0-9]{2}\.json",out.name)
            and not out.exists() and not out.is_symlink(), "New public result required")
    pins,anchor=anchors(False)
    history=historical(root)
    print("Historical protection confirmed",history["protected_file_count"],flush=True)
    checks=[]
    for name,ident in FORMAL.items():
        checks.append(arm(root,name,ident,pins))
        print(name,checks[-1]["members_hashed"],flush=True)
    data=dict(status="PASS_LIVE_PROTECTION",historical=history,arms=checks,
              pch=headers(root),train=replays(),evidence_sha256=anchor,
              scope="Exact R3 references and Phase 6 formal arms. Raw data and TEST excluded.")
    require(anchors(False)==(pins,anchor), "Evidence changed")
    save_json(out,data)
    print(data["status"],sum(x["members_hashed"] for x in checks))


if __name__=="__main__":
    main()
