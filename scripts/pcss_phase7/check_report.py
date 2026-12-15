"""Validate the report reader against six sealed, mixed-arm historical VAL tables."""
from .a04 import contrast
from .report import endpoints, OUT
from scripts.pcss_phase6b.p00.archive import require
import os
from pathlib import Path
from statistics import fmean


def check(private):
    count=0
    for task in ("T02","T04","T05","T06","T07","T08"):
        z=contrast.trajectory(private,task,contrast.frozen(private,task))
        metrics=endpoints(OUT/"a04/replay01",task,z["best"],200)
        for m in metrics:
            actual=[z["values"][m["role"],e] for e in range(m["first"],m["last"]+1,5)]
            for h,k in (("mask_tp","mask_tp"),("mask_fp","mask_fp"),("mask_ap50_95","ap50_95"),
                        ("box_ap50_95","box"),("no_tip_mask_ap50_95","no_tip"),
                        ("burn_mask_ap50_95","burn"),("corrosion_mask_ap50_95","corrosion")):
                scale=1 if h in ("mask_tp","mask_fp") else 100
                require(abs(m[k]-fmean(i[h] for i in actual)*scale)<1e-9,"Mismatched VAL evidence")
                count+=1
    require(count==252,"Role or metric coverage")
    return count


if __name__=="__main__":
    print("PASS historical VAL tables",check(Path(os.environ["P7_ARCH"])))
