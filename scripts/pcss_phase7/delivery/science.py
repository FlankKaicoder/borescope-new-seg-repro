"""Consolidate only existing VAL receipts. No new scoring or model selection."""
import csv
import io
from statistics import fmean

from .archives import OUT,read,pin,require,save_once,scope
from ..matrix import LABELS

DEST=OUT/"delivery01"
HIST=("T02","T04","T05","T06","T07","T08")
GROUPS={"A0_J0":("T02","T06"),"A0_J1":("T04","T07"),"A0_J2":("T05","T08"),
        "A0_cont":("S01","S03"),"A0_stage":("S02","S04"),"A_only":("D02A","R03"),
        "AN":("D02N","R04"),"U32":("B02","R01"),"U32_cont":("F01","F03"),"U32_stage":("F02","F04")}
THRESHOLDS=tuple("ap"+str(i) for i in range(50,100,5))


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f,strict=True))


def write(name,items):
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf,list(items[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    save_once(DEST/name,buf.getvalue().encode())


def best(task):
    history=task in HIST
    home=OUT/("a04/replay01" if history else task.lower()+"/formal01")
    receipt=read(home/"REPLAY.json")
    def table(name):
        path=home/(name+".csv")
        require(pin(path)==receipt["tables"][name] and receipt["split"]=="VAL","Frozen tables")
        return [r for r in rows(path) if r["role"]=="MASTER" and r["task"]==task and r["best"]=="True"]
    metrics=table("aps")
    ap={(r["domain"],r["label"]):r for r in metrics}
    require(len(metrics)==len(ap)==18 and len({r["epoch"] for r in metrics})==1,"Best epoch")
    mask=ap["mask","macro7"]
    best_ap=float(mask["ap50_95"])*100
    if history:
        p=OUT/"a04/audit01"
        require(pin(p/"endpoints.csv")==read(p/"AUDIT.json")["endpoints"],"A04 changed")
        spans={r["span"]:float(r["ap50_95"])*100 for r in rows(p/"endpoints.csv")
               if r["task"]==task and r["domain"]=="mask" and r["role"]=="MASTER" and r["label"]=="macro7"}
        last,tail=spans["last"],spans["tail"]
    else:
        require(pin(home/"endpoints.csv")==read(home/"RESULT.json")["endpoints"],"Arm changed")
        spans={r["span"].lower():float(r["ap50_95"]) for r in rows(home/"endpoints.csv") if r["role"]=="MASTER"}
        last,tail=spans["last"],spans["tail6"]
    require(abs(spans["best"]-best_ap)<1e-9,"Joint Best identity")
    data=dict(task=task,seed=int(mask["seed"]),best_epoch=int(mask["epoch"]),best=best_ap,last=last,tail6=tail,
              no_tip=float(ap["mask","macro6_without_tip"]["ap50_95"])*100)
    for domain in ("mask","box"):
        for key in ("ap50_95",*THRESHOLDS):
            data[domain+"_"+key]=100*float(ap[domain,"macro7"][key])
        for label,short in LABELS.items():
            data[domain+"_"+short]=100*float(ap[domain,label]["ap50_95"])
    points={r["point"]:r for r in table("points")}
    fixed=points["fixed"]
    require(int(fixed["gt"])==296 and float(fixed["conf_ge"])==.25,"Frozen operating point")
    for key in ("mask_tp","mask_fp","mask_fn","burn_fp","corrosion_fp"):
        data[key]=int(fixed[key])
    for key in ("precision","recall"):
        data[key]=100*float(fixed[key])
    for key in ("nearest_125","max_tp_fp_le_93","max_tp_fp_le_70"):
        r=points[key]
        if key=="nearest_125":
            require(int(r["mask_tp"])==125,"Inexact TP target")
        else:
            require(int(r["mask_fp"])<=int(key.split("_")[-1]),"FP cap")
        for field in ("mask_tp","mask_fp","conf_ge"):
            data[key+"_"+field]=float(r[field])
    for r in table("strata"):
        if r["point"]=="fixed" and r["size"]=="all":
            label=r["label"]
            name=LABELS.get(label,label)
            data[name+"_tp"]=int(r["tp"])
            data[name+"_groups"]=int(r["groups_hit"])
    require(data["all_tp"]==data["mask_tp"]==sum(data[k+"_tp"] for k in LABELS.values()),"TP total")
    return data


def main():
    DEST.mkdir(exist_ok=True)
    stats={k:best(k) for k in (*HIST,*scope.TASKS)}
    columns=tuple(k for k in stats["T02"] if k not in ("task","seed","best_epoch"))
    means=[]
    for name,(a,b) in GROUPS.items():
        require((stats[a]["seed"],stats[b]["seed"])==(42,142),"Mismatched seeds")
        means.append(dict(method=name,seed42=a,seed142=b,
                          **{k:fmean((stats[a][k],stats[b][k])) for k in columns}))
    write("BEST.csv",list(stats.values()))
    write("PAIRED_MEANS.csv",means)
    print("PASS_MASTER_VAL",len(stats),len(means),len(columns))


if __name__=="__main__":
    main()
