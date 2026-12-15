"""Read four specific J0 snapshots from indexed archives without executing pickle."""
import argparse
import csv
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
import zipfile

from scripts.pcss_phase6b.p00.archive import (RUN, BATCHES, digest, guarded, load_bytes, require,
                                              save_once, stable, encoded)
from scripts.pcss_phase6b.rotation import transfer
from scripts.pcss_phase6b.rotation.scope import ARCHIVE, weight, inventory_check
from .archives import EVIDENCE, anchors
from .evidence import PREFIX


def recover(root, target):
    pins, evidence = anchors(False)
    base = root/RUN
    guarded(base, True)
    require(target.parent == base and re.fullmatch(r"selected_[0-9]{2}",target.name)
            and not target.exists() and not target.is_symlink(), "Use a fresh output")
    table = load_bytes(EVIDENCE.parent/"weights.csv")
    require(digest(table)==json.loads(load_bytes(EVIDENCE))["tables"]["weights.csv"],"Unsealed weights")
    rows = list(csv.DictReader(table.decode("utf-8-sig").splitlines(), strict=True))
    target.mkdir(exist_ok=False)
    guarded(target, True)
    results = []
    for tag,task,seed in (("c02-formal-01","T02",42),("d06-formal-01","T06",142)):
        batch = base/BATCHES/tag
        raw = load_bytes(batch/transfer.RECEIPT)
        stamp = json.loads(raw)
        require(digest(raw)==pins[task] and stamp["status"]=="VERIFIED", "Wrong package")
        inventory = load_bytes(batch/transfer.PLAN)
        require(digest(inventory)==stamp["remote_inventory_sha256"], "Inventory changed")
        plan = json.loads(inventory)
        inventory_check(plan,task,"j0")
        frames = [json.loads(line) for line in load_bytes(batch/transfer.FRAMES).splitlines()]
        require(len(plan["members"])==len(frames)==607 and plan["seed"]==seed and
                all(f["position"]==i and 0<f["size"]<transfer.LIMIT for i,f in enumerate(frames)), "Frame count")
        with stable(batch/ARCHIVE) as (stream, attributes):
            require(attributes["bytes"]==stamp["archive_bytes"], "Archive length")
            for span in ("BEST","LAST"):
                role, = [x for x in rows if (x["task"],x["span"],x["role"])==(task,span,"MASTER")]
                e = int(role["epoch"])
                require(e==(175 if task=="T02" else 180) if span=="BEST" else e==200, "Unexpected epoch")
                i, = [j for j,x in enumerate(plan["members"]) if x["relative"]==weight(e)]
                row,frame = plan["members"][i],frames[i]
                require(row["sha256"]==role["checkpoint"] and row["bytes"]<64*1024**2, "Checkpoint mismatch")
                stream.seek(sum(r["size"] for r in frames[:i]))
                data=transfer.take(stream,frame["size"])
                require(digest(data)==frame["sha256"], "Frame SHA")
                with gzip.GzipFile(fileobj=BytesIO(data)) as part:
                    require(transfer.take(part,512)==transfer.header(row),"Member identity")
                    payload=transfer.take(part,row["bytes"])
                    require(digest(payload)==role["checkpoint"] and
                            part.read(512)==bytes(transfer.padded(row["bytes"])), "Bad gzip member")
                with zipfile.ZipFile(BytesIO(payload)) as z:
                    count=transfer.pt_zip(z)
                    require(count==stamp["storage_counts"][weight(e)] and z.testzip() is None, "PT structure")
                name=f"{task}_seed{seed}_MASTER_{span}_E{e:03d}.pt"
                save_once(target/name,payload)
                require(digest(load_bytes(target/name))==role["checkpoint"], "Recovery SHA")
                results.append(dict(file=name,bytes=len(payload),package=tag,archive_sha=stamp["sha256"],
                                    **{k:role[k] for k in ("arm","task","role","seed","span","epoch","checkpoint","state")}))
    require(anchors(False)==(pins,evidence), "Archive anchors changed")
    report=dict(status="RESTORED_4_FULL_STATES",evidence=evidence,prefix=PREFIX,members=results,
                format="PCSS_PHASE5_FULL_CHECKPOINT_V1", role="Use the MASTER state. Each full file also contains EMA.")
    save_once(target/"RESTORED.json",encoded(report))
    print(json.dumps(report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-root",type=Path,required=True)
    p.add_argument("--target",type=Path,required=True)
    a=p.parse_args()
    recover(a.index_root,a.target)
