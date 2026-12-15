"""Disposable TRAIN replay. No formal writes, VAL or model selection."""
import argparse
from pathlib import Path
from tools.exp18.common import digest, require, sha256
from scripts.pcss_phase7.engine.native import check_lease
from . import forensic as f

TRACE="456cf4a81d6c125b30ddd5064272ae20ac6b13cc765fc41b1bc19533f66ce369"


def guarded(update,adapter,packet,arm,cfg,step,selected,**kwargs):
    from .finite_semantic import protect
    require(arm=="j0" and not kwargs["smoke"] and step>=f.TARGET,"Only the original B04 J0 suffix")
    with protect(adapter.model,step) as info:
        row=update(adapter,packet,arm,cfg,step,selected,**kwargs)
    require(row["adamw_calls"]==1 and row["ema_updates"]==step and not row["amp_skips"],"Update clock")
    row["semantic_repair"]=info
    return row


def identity(adapter,row):
    require(row["step"]==f.TARGET and row["semantic_repair"]["bad"]==3
            and row["semantic_repair"]["applied"] and row["semantic_repair"]["bn_updates"]==1,
            "Repair must fire once on the known failure")
    return dict(update=digest(f.worker.row_identity(row)),state=f.worker.snapshot(adapter,146),
                repair=row["semantic_repair"],parts=row["native_loss_parts"],
                batch=row["native_batch_sha256"],trace=row["trace_sha256"],
                yolo=row["yolo_loss"],preclip=row["preclip"],postclip=row["postclip"])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out
    check_lease()
    source=f.BASE/"b04_trace03/TRACE.json"
    require(source.resolve(strict=True)==source and sha256(source)==TRACE and out!=source.parent,
            "Pinned nonfinite trace required")
    ref=f.io.json_read(source)
    losses={v["key"][5:]:v["lo"] for v in ref["observations"] if v["key"].startswith("loss.") and v["bad"]==0}
    require(len(losses)==14 and ref["first_bad"]=="model.23.proto.semseg.1.conv" and
            ref["status"]=="REPRODUCED" and ref["identity"]==f.BOUND,"Prior failure changed")

    def verify(adapter,packet,selected,cfg,hold):
        row=guarded(f.rt.update,adapter,packet,"j0",cfg,f.TARGET,selected,progress={},smoke=False)
        result=identity(adapter,row)
        require(all(result["parts"][k]==v for k,v in losses.items()),"Unrelated losses changed")
        return dict(status="PASS_REPAIR_U3072",first_bad=ref["first_bad"],native_matches=len(losses),
                    reference=TRACE,result=result)

    f.run(out,verify)


if __name__=="__main__":
    main()
