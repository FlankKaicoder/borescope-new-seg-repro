"""A04 complete-arm, VAL-only contrasts and numeric review flags. No inference or follow-up authorization."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256 as raw_sha
import os
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts.pcss_phase6b.analysis import common as c
from . import bootstrap as bs,check,report,run,stats

PUBLIC=c.BASE/"results/pcss_phase7"
PLAN=c.BASE/"configs/pcss_phase7/budget.json"
PINS=dict(budget="055ae705f55e749162e58d2ab07390618b8314bcfb40c2a767649edf1f304dca",
          replay="192569ef508090e689938a7c0312cbbced0520d7615c1475dbd65081b7b2fe04",
          bootstrap="1ec7db1d6645591bcf1b2849e3e5b35feb421be3c096a3e6b3443d3c25678664")
TASKS={r["id"]:r for r in c.read(PLAN)["slots"] if r["kind"] in ("H200","F50")}
HIST=set(run.P6)|set(run.P5)
HEAD={"macro7":"","macro6_without_tip":"no_tip_","Burn":"burn_","corrosion":"corrosion_","Tip curl":"tip_"}
MEASURES=("mask_ap50_95","no_tip_mask_ap50_95","mask_ap50","mask_ap75","box_ap50_95","tip_mask_ap50_95",
          "burn_mask_ap50_95","corrosion_mask_ap50_95")
OPS=("fixed","nearest_125","max_tp_fp_le_93","max_tp_fp_le_70")


def design(task,refs):
    c.require(task in TASKS or task in HIST,"Unknown or upstream-only candidate")
    if refs:
        c.require(len(set(refs))==len(refs) and all(t in HIST or t in TASKS for t in refs),"Unknown reference")
        out=refs
    else:
        c.require(task in TASKS,"Historical checks need explicit references")
        out=[k.replace("P5-J0","P5J0").split("-")[0] for k in TASKS[task]["control"].split("/")]
    c.require(task not in out and all(t in TASKS or t in HIST for t in out),"Invalid control definition")
    return out


def archive_paths(private,task):
    if task in HIST:
        return PUBLIC/"a04/replay01",private/"a04/replay01"
    return PUBLIC/task.lower()/"formal01",private/task/"summary01"


def frozen(private,task):
    pub,src=archive_paths(private,task)
    seal=bs.verify(pub)
    pin=c.sha256(pub/"REPLAY.json")
    c.require(seal["split"]=="VAL" and seal["evaluator"]==run.val.EVALUATOR_SHA256 and
              seal["val"]==run.val.VAL_FILES_SHA and seal["numpy"]==np.__version__,
              "Different VAL or NumPy replay")
    if task in HIST:
        c.require(pin==PINS["replay"] and set(seal["inputs"])==HIST,"Historical A04 identity")
        return dict(pin=pin,done=seal["done"].get(task),horizon=200,seed=142 if task in ("T06","T07","T08") else 42)
    spec=TASKS[task]
    root=private/task/"input01"
    n=50 if spec["kind"]=="F50" else 200
    done=c.read(root/"DONE.json")
    donepin=c.sha256(root/"DONE.json")
    c.require(seal["inputs"]==[task] and seal["done"]=={task:donepin} and done["status"]=="TRAIN_COMPLETE"
              and done["seed"]==spec["seed"] and done["arm"]==spec["arm"] and done["stage"]=="formal"
              and done["effective_updates"]==21*n and done["val_passes"]==4*n//5
              and done["TEST"]==done["amp_skips"]==0 and seal["sizes"]["identities"]==2*n//5
              and seal["sizes"]["native"]==4*n//5 and seal["sizes"]["aps"]==36*n//5,"Incomplete arm")
    ordering=run.native_order.validate(c.safe(private/task/'order01'),donepin,n//5)
    c.require(c.sha256(c.safe(root/'epochs.jsonl'))==done['epochs_sha256'],'Epoch receipt changed')
    return dict(pin=pin,done=donepin,horizon=n,seed=spec['seed'],order=ordering['orders_sha256'],
                sealed_best={role:done['endpoint']['best'][role]['epoch'] for role in c.ROLES})


def p5(task):
    # P5 retained full native short tables, but only selected MASTER NPZ with full threshold vectors.
    path=c.HIST/"val_overall_by_epoch.csv"
    c.require(raw_sha(c.safe(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==report.p6.REF_PIN,
              "P5 trajectory")
    for row in run.csv_rows(path):
        if row["architecture"]!="yolo26" or row["arm"]!=run.P5[task]:
            continue
        c.require(row["prediction_view"]=="one_to_many" and row["evaluator_sha256"]==run.val.EVALUATOR_SHA256
                  and row["val_files_sha256"]==run.val.VAL_FILES_SHA,"P5 evaluation protocol")
        names={"macro7":"native_","macro6_without_tip":"macro6_without_tip_curl_",
               "Burn":"burn_","corrosion":"corrosion_","Tip curl":"tip_curl_"}
        metrics={prefix+key:float(row[names[label]+key]) for label,prefix in HEAD.items() for key in c.AP}
        yield dict(task=task,seed=42,role=row["role"],epoch=int(row["epoch"]),mode=row["mode"],
                   **{key:int(row["fixed_"+key]) for key in c.COUNTS},**metrics)


def trajectory(private,task,proof):
    pub,_=archive_paths(private,task)
    n=proof["horizon"]
    values=defaultdict(dict)
    fixed={}
    native=p5(task) if task in run.P5 else (r for r in run.csv_rows(pub/"native.csv") if r["task"]==task)
    for r in native:
        key=r["role"],int(r["epoch"])
        c.require(int(r["seed"])==proof["seed"] and r["mode"] in c.MODES,"Trajectory seed or job")
        if r["mode"]=="FIXED":
            c.require(key not in fixed and int(r["gt"])==296,"Fixed scope")
            fixed[key]={k:int(r[k]) for k in ("mask_tp","mask_fp","mask_fn","box_tp","box_fp","box_fn")}
        else:
            c.require(key not in values,"Duplicate standard point")
            values[key]={h+k:float(r[h+k]) for h in HEAD.values() for k in c.AP}
    keys={(role,i) for role in c.ROLES for i in range(5,n+1,5)}
    c.require(values.keys()==fixed.keys()==keys,"Incomplete role schedule")
    best={role:max((values[role,i]["mask_ap50_95"]+values[role,i]["box_ap50_95"],i)
                   for i in range(5,n+1,5))[1] for role in c.ROLES}
    c.require(best==proof.get('sealed_best',best),'Sealed joint endpoint mismatch')
    seen=set()
    for r in run.csv_rows(pub/"aps.csv"):
        if r["task"]!=task:
            continue
        role,i=r["role"],int(r["epoch"])
        k=(role,i,r["domain"],r["label"])
        c.require(k not in seen and r["domain"] in stats.DOMAINS and r["label"] in stats.LABELS
                  and int(r["seed"])==proof["seed"] and (r["best"]=="True")== (i==best[role])
                  and (r["last"]=="True")== (i==n) and (task in run.P5 or (r["tail"]=="True")== (i>=n-25)),
                  "Wrong role, threshold or joint Best")
        seen.add(k)
        prefix=HEAD.get(r["label"],r["label"].replace(" ","_").lower()+"_")+r["domain"]+"_"
        v=values[role,i]
        for metric in report.FIELDS:
            name=prefix+metric
            x=float(r[metric])
            c.require(0<=x<=1 and abs(v.get(name,x)-x)<=1e-12,"Native AP mismatch")
            v[name]=x
        c.require(abs(v[prefix+"ap50_95"]-fmean(v[prefix+z] for z in report.FIELDS[1:]))<=1e-12,
                  "Ten-threshold mean mismatch")
    c.require(len(seen)==(18 if task in run.P5 else len(keys)*18),"Missing AP grids")
    points={}
    for r in run.csv_rows(pub/"points.csv"):
        if r["task"]==task:
            key=(r["role"],int(r["epoch"]),r["point"])
            c.require(key not in points and int(r["gt"])==296,"Duplicate operating point")
            points[key]=r
    for k in keys:
        values[k].update(fixed[k])
        row=points.get((*k,'fixed'))
        if row:
            c.require(all(int(row[f])==fixed[k][f] for f in ('mask_tp','mask_fp','mask_fn')),
                      'Fixed and standard-operating counts disagree')
    return dict(task=task,best=best,values=values,points=points,**proof)

def group_projection(item):
    """No intermediate writes, one cached or newly computed VAL draw sequence per unique endpoint."""
    key,sample,gt,stored=item
    table=c.load_gt_rows(gt)
    data=bs.read_sample(*sample)
    check.repeat_identity(data,table)
    if stored:
        cache=bs.read_sample(*stored)
        values,reverse=cache["values"],cache["reversed_ties"]
    else:
        values=bs.resample(*bs.prepare(data,table))
        reverse=bs.resample(*bs.prepare(data,table,reverse=True),limit=1)[0]
    c.require(values.shape==(bs.N+90,2,9,3) and reverse.shape==(2,9,3),"Unexpected draw count")
    return key,(values,reverse),{k:data[k] for k in ("hits","contours","fp")}


def paired(private,gt,refs,task,workers):
    check.geometry()
    table=c.load_gt_rows(gt)
    hist=PUBLIC/"a04/paired01/BOOTSTRAP.json"
    c.require(c.sha256(c.safe(hist))==PINS["bootstrap"],"Historical paired pin")
    prior=c.read(hist)
    c.require(prior["seed"]==bs.SEED and prior["draws"]==bs.N and prior["groups"]==89 and
              prior["gt"]==c.GT_SHA and prior["split"]=="VAL","Historical paired scheme")
    folders=list(dict.fromkeys(archive_paths(private,t) for t in [*refs,task]))
    _,jobs,aliases,aps=bs.read_plan(*zip(*folders,strict=True))
    pairs=[]
    for ref in refs:
        for role in c.ROLES:
            for span in ("best","last"):
                if (ref,role,span) in aliases and (task,role,span) in aliases:
                    pairs.append((aliases[ref,role,span],aliases[task,role,span],span))
                else:
                    c.require(ref in run.P5 or task in run.P5,"Missing matching endpoint")
    keys=sorted({k for a,b,_ in pairs for k in (a,b)})
    c.require(len(keys)>=2,"No paired samples")
    plans=[]
    for k in keys:
        cached=(private/"a04/paired01"/(k+".npz"),prior["samples"][k]) if k in prior["samples"] else None
        plans.append((k,jobs[k],gt,cached))
    results,samples={},{}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k,out,sample in pool.map(group_projection,plans):
            c.require(np.allclose(out[0][0],aps[k],atol=1e-12,rtol=0),"Paired AP baseline")
            results[k],samples[k]=out,sample
            print(k,"paired VAL verified",flush=True)
    intervals,changes=bs.make_contrasts(pairs,samples,results,table,aliases,False)
    return intervals,changes,samples,aliases,table


def contrasts(base,new):
    rows=[]
    compare=[]
    for role in c.ROLES:
        a,b=base["best"][role],new["best"][role]
        left,right=base["horizon"],new["horizon"]
        plan=[("best",[a],[b]),("last",[left],[right]),
              ("tail6",list(range(left-25,left+1,5)),list(range(right-25,right+1,5)))]
        if left==right:
            plan.extend(("same_epoch",[u],[u]) for u in range(5,left+1,5))
        for span,ac,bc in plan:
            head=dict(reference=base["task"],candidate=new["task"],role=role,span=span,
                      ref_first=ac[0],ref_final=ac[-1],new_first=bc[0],new_final=bc[-1],points=len(ac),
                      at_ref_best=span=="same_epoch" and a==ac[-1],at_candidate_best=span=="same_epoch" and b==bc[-1])
            groups=[[m["values"][role,i] for i in seq] for m,seq in ((base,ac),(new,bc))]
            fields=sorted(set.union(*(set(r) for g in groups for r in g)))
            short=dict(head)
            for metric in fields:
                x,y=(fmean(r[metric] for r in g) if all(metric in r for r in g) else None for g in groups)
                unit="count" if metric in c.COUNTS else "pp"
                delta=None if None in (x,y) else (y-x)*(1 if unit=="count" else 100)
                rows.append(dict(**head,metric=metric,reference_value=x,candidate_value=y,change=delta,unit=unit))
                if metric in MEASURES or metric in c.COUNTS:
                    short[metric]=delta
            for metric in (*MEASURES,*("mask_tp","mask_fp","mask_fn","box_tp","box_fp","box_fn")):
                short.setdefault(metric,None)
            compare.append({**head,**{k:short[k] for k in [*MEASURES,"mask_tp","mask_fp","mask_fn","box_tp","box_fp","box_fn"]}})
    return rows,compare


def points(base,new,samples,aliases,table):
    outputs=[]
    for role in c.ROLES:
        for span in ("best","last"):
            a,b=(aliases.get((m["task"],role,span)) for m in (base,new))
            if not a or not b:
                continue
            epochs=[m["best"][role] if span=="best" else m["horizon"] for m in (base,new)]
            for idx,op in enumerate(OPS):
                c.require(op==stats.POINTS[idx],"Operating order changed")
                cells=[]
                for task,alias,epoch in zip((base,new),(a,b),epochs,strict=True):
                    p=task["points"][role,epoch,op]
                    hits=samples[alias]["hits"][idx].astype(bool)
                    fp=samples[alias]["fp"][idx]
                    c.require(int(p["mask_tp"])==hits.sum() and int(p["mask_fp"])==fp.sum() and
                              (op!="fixed" or float(p["conf_ge"])==.25),"Operating identity")
                    cells.append((p,hits,fp))
                matched=op!="nearest_125" or all(int(p["mask_tp"])==125 for p,_,_ in cells)
                for label,size in c.SUBSETS:
                    members=c.membership(table,label,size)
                    groups=[table[1][table[3][k][0]] for k in members]
                    row=dict(reference=base["task"],candidate=new["task"],role=role,span=span,point=op,
                             ref_epoch=epochs[0],new_epoch=epochs[1],comparable=matched,label=label,size=size,
                             gt=len(members),groups=len(set(groups)))
                    for prefix,(p,hits,fp) in zip(("ref","new"),cells,strict=True):
                        selector=slice(None) if label=="all" else c.LABELS.index(label)
                        row.update({prefix+"_threshold":float(p["conf_ge"]),
                                    prefix+"_tp":int(hits[members].sum()),
                                    prefix+"_fp":int(fp[:,selector].sum()) if size=="all" else None,
                                    prefix+"_groups_hit":len({g for k,g in zip(members,groups,strict=True) if hits[k]})})
                    for field in ("tp","fp","groups_hit"):
                        row[field+"_change"]=(row["new_"+field]-row["ref_"+field]
                                              if matched and row["ref_"+field] is not None else None)
                    outputs.append(row)
    return outputs


def plain(row):
    return {k:(v.item() if isinstance(v,np.generic) else v) for k,v in row.items()}


def review(base,new,short,operating,intervals,changes,aliases):
    ref,cand=base["task"],new["task"]
    key=lambda r:r["reference"]==ref and r["candidate"]==cand and r["role"]=="MASTER"
    rows={r["span"]:r for r in short if key(r) and r["span"]!="same_epoch"}
    best,last,tail=(rows[k] for k in ("best","last","tail6"))
    # Absorb subtraction noise at the preregistered decimal thresholds, never round the reported scores.
    eps=1e-10
    below=best["mask_ap50_95"]<-.5-eps
    limit=1. if cand in ("B04","B05") else .5
    positive=best["mask_ap50_95"]>=limit-eps
    supported=max(last["mask_ap50_95"],tail["mask_ap50_95"])>eps
    no_tip=best["no_tip_mask_ap50_95"]
    ops={r["point"]:r for r in operating if key(r) and r["span"]=="best" and r["label"]=="all"}
    recall,fp93=ops["nearest_125"],ops["max_tp_fp_le_93"]
    reduction=(100*(recall["ref_fp"]-recall["new_fp"])/recall["ref_fp"]
               if recall["comparable"] and recall["ref_fp"] else None)
    practical=not below and best["mask_ap50"]>=1.5-eps and (
        (reduction is not None and reduction>=10.) or fp93["tp_change"]>=5)
    a,b=(aliases[m["task"],"MASTER","best"] for m in (base,new))
    def group(label):
        found,=[plain(r) for r in intervals if (r["reference"],r["candidate"],r["span"],
                 r["domain"],r["metric"],r["label"])==(a,b,"best","mask","AP50_95",label)]
        return found
    def point(label):
        found,=[r for r in changes if (r["reference"],r["candidate"],r["span"],r["point"],
                r["label"],r["size"])==(a,b,"best","fixed",label,"all")]
        return found
    main=group("macro7")
    flags=[]
    if no_tip < -eps:
        flags.append("WITHOUT_TIP_DOWN_REVIEW_MATERIALITY")
    if best['mask_ap50_95']>eps and not supported:
        flags.append("BEST_ONLY")
    if not recall["comparable"]:
        flags.append("NO_EXACT_TP125_CONTRAST")
    if main["q025_pp"]<=0<=main["q975_pp"]:
        flags.append("GROUP_INTERVAL_INCLUDES_ZERO")
    if main["loo_min_pp"]<=0<=main["loo_max_pp"]:
        flags.append("LEAVE_ONE_GROUP_SIGN_CHANGE")
    if main["valid"]<main["draws"]:
        flags.append("MISSING_CLASSES_IN_SOME_DRAWS")
    if base["seed"]!=new["seed"]:
        flags.append("SEED_MISMATCH")
    if base["horizon"]!=new["horizon"]:
        flags.append("EXTRA_FINETUNING_NO_COMMON_CLOCK")
    if ref in run.P5 or cand in run.P5:
        flags.append("P5_ONLY_MASTER_BEST_HAS_SAMPLES")
    if ref in run.P5 and cand=="B04":
        flags.append("P5_COCO_REFERENCE_CHECK_TRAINING_RECIPE")
    if cand in TASKS and ref not in design(cand,None):
        flags.append("NONPRIMARY_REFERENCE")
    if best["mask_ap50_95"]*next(r["mask_ap50_95"] for r in short if r["reference"]==ref and
            r["candidate"]==cand and r["role"]=="EMA" and r["span"]=="best")<0:
        flags.append("MASTER_EMA_DIRECTION_DIFFERS")
    if base["horizon"]==new["horizon"] and best["mask_ap50_95"]>0 and any(
            r["mask_ap50_95"]<=0 for r in short if key(r) and (r["at_ref_best"] or r["at_candidate_best"])):
        flags.append("POSITIVE_BEST_NOT_AT_BOTH_COMMON_EPOCHS")
    critical={}
    for name in ("Burn","corrosion"):
        value=best[name.lower()+"_mask_ap50_95"]
        fixed=point(name)
        critical[name]=dict(best_pp=value,up_three_pp=value>=3-eps,passes_main_floor=not below,
                            needs_proxy_group_review=value>=3-eps,group_interval=group(name),
                            fixed=plain(fixed),last_pp=last[name.lower()+"_mask_ap50_95"],
                            tail6_pp=tail[name.lower()+"_mask_ap50_95"])
        if value<0 or fixed["lost"]>fixed["won"]:
            flags.append(name.upper()+"_AP_OR_FIXED_TP_DOWN")
    critical_up=any(r["up_three_pp"] for r in critical.values())
    if critical_up:
        flags.append("CRITICAL_GROUP_SUPPORT_REQUIRES_REVIEW")
    focus=positive and supported
    descriptive=any(x in flags for x in ("NONPRIMARY_REFERENCE","SEED_MISMATCH","EXTRA_FINETUNING_NO_COMMON_CLOCK"))
    status=("DESCRIPTIVE_ONLY" if descriptive or cand in HIST else "REVIEW_NUMERIC_SIGNAL" if
            focus or practical or (not below and critical_up) else "NO_NUMERIC_SIGNAL")
    return dict(reference=ref,candidate=cand,role="MASTER",status=status,replication_authorized=False,
                best_pp=best["mask_ap50_95"],last_pp=last["mask_ap50_95"],tail6_pp=tail["mask_ap50_95"],
                best_no_tip_pp=no_tip,best_ap50_pp=best["mask_ap50"],best_ap75_pp=best["mask_ap75"],
                best_threshold_pp=limit,best_met=positive,positive_last_or_tail=supported,
                main_numeric=focus,nonnegative_without_tip=no_tip>=-eps,application_floor=not below,
                comparable_125=recall["comparable"],fp_reduction_125_pct=reduction,
                tp_change_93=fp93["tp_change"],tp_change_70=ops["max_tp_fp_le_70"]["tp_change"],
                practical_numeric=practical,critical_numeric=not below and critical_up,
                critical_any_without_floor=critical_up,critical=critical,group_interval=main,
                fixed=plain(point("all")),flags=flags)

def execute(task,refs,out,private,workers):
    c.require(c.sha256(c.safe(PLAN))==PINS["budget"],"Phase 7 protocol changed")
    refs=design(task,refs)
    gt=private.parent/"pcss-phase6a-audit-20261213/distribution/val_gt_instance_audit.csv"
    c.require(not out.exists() and all(not out.resolve().is_relative_to(folder.resolve())
              for t in [task,*refs] for folder in archive_paths(private,t)),"Output must be new and separate")
    c.require(not out.resolve().is_relative_to(private.parent.resolve()),'No contrast output under private archives')
    arms={t:trajectory(private,t,frozen(private,t)) for t in [task,*refs]}
    intervals,changes,samples,aliases,table=paired(private,gt,refs,task,workers)
    expanded,short,operating,checks=[],[],[],[]
    for ref in refs:
        a,b=arms[ref],arms[task]
        rows,summary=contrasts(a,b)
        points_=points(a,b,samples,aliases,table)
        expanded.extend(rows)
        short.extend(summary)
        operating.extend(points_)
        checks.append(review(a,b,summary,points_,intervals,changes,aliases))
    results={"metrics":expanded,"summary":short,"operating":operating,"paired":intervals,"changes":changes}
    for t,v in arms.items():
        c.require(all(v[k]==value for k,value in frozen(private,t).items()),'Upstream evidence changed during analysis')
    out=c.outdir(out)
    pins={}
    for name,rows in results.items():
        path=out/(name+".csv")
        c.csv_out(path,rows)
        pins[name]=dict(rows=len(rows),sha256=c.sha256(path))
    receipt=dict(status="PASS_CONTRAST",task=task,protocol="1.1",split="VAL",schedule=arms[task]["horizon"],
                 gt=c.GT_SHA,groups=89,draws=bs.N,bootstrap_seed=bs.SEED,TEST=0,replication_authorized=False,
                 historical_check=task in HIST,references=refs,tables=pins,numpy=np.__version__,
                 sources={k:{f:a.get(f) for f in ("pin","done","best","horizon","seed","order")} for k,a in arms.items()},
                 code={p.name:c.sha256(p) for p in map(Path,(__file__,bs.__file__,stats.__file__,check.__file__,
                       run.__file__,c.__file__))},pins=PINS,review=checks,
                 caveats=["VAL_SELECTED_JOINT_BEST","CORRELATED_CHECKPOINTS","PROXY_GROUPS_NOT_EQUIPMENT",
                          "CONDITIONAL_GROUP_INTERVALS","MULTIPLE_COMPARISONS","HUMAN_PRIORITY_REVIEW"])
    c.save_json(out/"CONTRAST.json",receipt)
    c.require(all(c.sha256(out/(k+".csv"))==p["sha256"] and len(run.csv_rows(out/(k+".csv")))==p["rows"]
                  for k,p in pins.items()) and c.read(out/"CONTRAST.json")==receipt,"Output re-read")
    for v in checks:
        print(v["reference"],"->",task,v["status"],"Best/Last/Tail6 pp",
              *(round(v[k],4) for k in ("best_pp","last_pp","tail6_pp")),flush=True)
    print("PASS_CONTRAST",c.sha256(out/"CONTRAST.json"),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",required=True,choices=sorted(set(TASKS)|HIST))
    parser.add_argument("--reference",action="append",choices=sorted(set(TASKS)|HIST))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,choices=range(1,5),default=2)
    args=parser.parse_args()
    private=c.safe(Path(os.environ["P7_ARCH"]))
    c.require(private.parts[-2:]==("exp18","pcss-phase7-20261215"),"Use the Phase 7 private archive")
    execute(args.task,args.reference,args.out,private,args.workers)


if __name__=="__main__":
    main()
