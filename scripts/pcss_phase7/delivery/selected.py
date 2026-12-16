"""Extract only the documented endpoint union to a private, separate Windows directory."""
import csv
import io
import os
from pathlib import Path
import zipfile

from ..architectures import dual
from ..storage import member
from .archives import OUT, local, pin, read, require, save_once, scope, tx

CHOICES={"F01":"primary","F03":"replication","F02":"operating","F04":"operating",
         "B02":"single_stage","R01":"single_stage"}
ROOT=Path(os.environ["P7_ARCH"])
DEST=ROOT/"selected_01"


def recover(task,kind):
    public=OUT/task.lower()/"formal01"
    doc=read(public/"ARCHIVE.json")
    folder=ROOT/local.BATCHES/(task.lower()+"-formal01")
    plan,receipt=read(folder/tx.PLAN),read(folder/tx.RECEIPT)
    held=doc["protection"]
    require(held==plan["protection"] and pin(folder/tx.RECEIPT)==doc["receipt_sha256"] and
            pin(ROOT/task/"input01/DONE.json")==doc["done_sha256"] and plan["task"]==task and
            doc["archive_sha256"]==receipt["sha256"],"Selection pins")
    points=sorted(set(held["best"].values())|set(held["last"].values()))
    keep=[scope.weight(i) for i in points]
    out=DEST/task
    def restore():
        return member.recover(folder,plan,receipt,out,selected=keep)
    if dual.enabled(task):
        with dual.for_task(task),dual.storage():
            recovered=restore()
    else:
        recovered=restore()
    for i,rel in zip(points,keep,strict=True):
        state=out/rel
        with zipfile.ZipFile(state) as z:
            require(z.testzip() is None and member.pt_zip(z)>0,"State CRC")
        identity=read(ROOT/task/"input01"/rel.replace(".pt",".receipt.json"))
        require(identity["sha256"]==recovered[rel]==pin(state) and identity["epoch"]==i
                and i in doc["cpu_sample_epochs"],"Checkpoint identity")
        for role in ("MASTER","EMA"):
            for which in ("best","last"):
                if held[which][role]==i:
                    yield dict(task=task,seed=scope.TASKS[task]["seed"],purpose=kind,role=role,endpoint=which,
                               epoch=i,checkpoint=task+"/"+rel,bytes=state.stat().st_size,sha256=pin(state),
                               role_sha256=identity["role_state_sha256"][role],archive_sha256=receipt["sha256"])


def main():
    require(ROOT.resolve(strict=True)==ROOT and DEST.resolve()==DEST,"Unexpected destination")
    rows=[row for task,kind in CHOICES.items() for row in recover(task,kind)]
    require(len(rows)==4*len(CHOICES),"Role coverage")
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    actual={p.relative_to(DEST).as_posix() for p in DEST.rglob("*") if p.is_file()}
    require(actual-{"ENDPOINTS.csv"}=={r["checkpoint"] for r in rows},"Unexpected recovery file")
    for folder in (DEST,OUT/"delivery01"):
        folder.mkdir(exist_ok=True)
        save_once(folder/"ENDPOINTS.csv",buf.getvalue().encode())
    print("PASS_SELECTED",len({r["checkpoint"] for r in rows}),len(rows),pin(DEST/"ENDPOINTS.csv"))


if __name__=="__main__":
    main()
