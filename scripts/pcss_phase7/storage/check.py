"""Isolated fault tests on a previously sealed TRAIN/VAL smoke. Never contact the server."""
import argparse
import csv
import io
import json
from pathlib import Path
import struct
import tempfile
from unittest.mock import patch

from scripts.pcss_phase6b.p00 import archive as p00
from scripts.pcss_phase6b.p00.archive import require,save_once,load_bytes,encoded,digest,sums
from scripts.pcss_phase6b.rotation import indexing,transfer
from ..local_archive import RUN
from . import member,scope,client


def fails(f,exc):
    try:
        f()
    except exc:
        return
    raise ValueError("Failure was not rejected")


def exercise(root,source,work):
    dest=work/RUN/p00.BATCHES/"b01-fixture"
    dest.mkdir(parents=True)
    base=scope.address("B01","j0")
    names=member.segment_names(0,5)
    segments=[member.segment_names(a,b) for a,b in [(0,50),(55,100),(105,150),(155,200)]]
    require(sorted(sum(segments,[])+list(scope.LOGS))==scope.names("B01"),"Segment gap or overlap")
    plan=dict(type="segment",task="B01",arm="j0",seed=42,budget=scope.PIN,lo=0,hi=5,torch_cpu_epochs=[],
              authorization=digest(b"fixture"),base=base,claim_sha256=digest(b"no real claim"),
              members=[scope.entry(source,name,base)[0] for name in names])
    member.expected(plan,"B01","j0")
    save_once(dest/member.PLAN,encoded(plan))
    save_once(dest/member.SUMS,sums(plan))
    rows=plan["members"]
    payload=io.BytesIO()
    transfer.send(payload,source,rows,0)
    first=16+struct.unpack("!QQ",payload.getbuffer()[:16])[1]
    fails(lambda:transfer.receive(io.BytesIO(payload.getbuffer()[:first+40]),dest,rows,0),EOFError)
    require(transfer.progress(dest)==1,"Missing first intact frame")
    altered=[{**r,"sha256":digest(b"wrong")} for r in rows]
    fails(lambda:transfer.receive(io.BytesIO(payload.getbuffer()[first:]),dest,altered,1),ValueError)
    require(transfer.progress(dest)==1,"Accepted corrupt frame")
    replay=io.BytesIO()
    transfer.send(replay,source,rows,1)
    replay.seek(0)
    footer=transfer.receive(replay,dest,rows,1)
    transfer.finish(dest,rows,footer)
    fails(lambda:transfer.finish(dest,rows,footer),(ValueError,FileNotFoundError))
    receipt=member.verify(dest,plan,"B01","j0")
    pin=digest(encoded(receipt))
    save_once(dest/member.RECEIPT,encoded(receipt))
    recovered=member.recover(dest,plan,receipt,work/"readback",set(names))
    require(recovered=={m["relative"]:m["sha256"] for m in rows},"Incomplete readback")
    for name in ("index.csv","files.csv"):
        with (root/name).open("rb") as f:
            save_once(work/name,f.readline())
    original=p00.replace_if_stable
    def disconnect(path,before,after):
        if path.name=="index.csv":
            raise OSError("Simulated index interruption")
        original(path,before,after)
    with patch.object(indexing,"RUN",RUN),patch.object(p00,"RUN",RUN):
        with patch.object(p00,"replace_if_stable",disconnect):
            fails(lambda:client.publish(work,dest,plan,receipt,pin),OSError)
        require(not (dest/p00.COMMITTED).exists(),"Partial index acknowledged")
        for _ in range(2):
            client.publish(work,dest,plan,receipt,pin)
        for name,total in (("index.csv",1),("files.csv",len(rows))):
            with (work/name).open(encoding="utf-8-sig",newline="") as f:
                require(len(list(csv.DictReader(f)))==total,"Duplicate or absent rows")
    for task in ("B01","S01"):
        stop=scope.horizon(task)
        p=dict(recovery=[stop-5,stop],initial=0,last={r:stop for r in scope.ROLES},best={"MASTER":15,"EMA":20})
        whole=dict(type="complete",budget=scope.PIN,task=task,arm="j0",base=scope.address(task,"j0"),protection=p)
        eligible=scope.choices(whole,[10])
        for e in (0,10,15,20,stop-5,stop):
            require(scope.weight(e) not in eligible and all(f"predictions/{e:03d}_{r}.npz" not in eligible
                    for r in scope.ROLES),"Protected member nominated")
        require(len(eligible)==3*(stop//5+1-6),"Incorrect candidate count")
    return dict(status="PASS_ISOLATED_TRANSFER",source="B01_SMOKE01",real_arm_claims=0,
                original_bytes=receipt["uncompressed_bytes"],archive_bytes=receipt["archive_bytes"],
                files=len(rows),checkpoint_pt_members=receipt["checkpoint_pt_members"],
                npz_crc_checked=receipt["npz_crc_checked"],all_recovered=len(recovered),
                h200_members=len(scope.names("B01")),f50_members=len(scope.names("S01")),
                passed=["disconnect_after_frame_1","bad_sha_rejected","resume_at_frame_2",
                        "double_finish_rejected","every_member_restore","interrupted_index_retry",
                        "duplicate_index_idempotent","endpoint_and_extra_keep_exclusion"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    require(a.source.as_posix().endswith("/"+RUN+"/B01/smoke01/j0"),"Use sealed B01 smoke")
    with tempfile.TemporaryDirectory(prefix="p7_isolated_") as folder:
        result=exercise(a.source.parents[4],a.source,Path(folder).resolve())
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        save_once(a.out.absolute(),encoded(result))
    print(result)
