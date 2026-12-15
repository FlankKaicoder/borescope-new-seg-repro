"""Publish paired VAL tables after a complete verified archive. Never opens training data."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
from statistics import fmean

from scripts.pcss_phase6b.p00.archive import digest,encoded,load_bytes,require,save_once
from .account import report as usage
from .preflight import HERE,OUT
from .storage.scope import TASKS,ROLES,horizon


def read(path):
    return json.loads(load_bytes(path))


def rows(path):
    return list(csv.DictReader(io.StringIO(load_bytes(path).decode("utf-8-sig"))))


def verify_public(folder,task):
    archive=read(folder/"ARCHIVE.json")
    from .a04.bootstrap import verify
    replay=verify(folder)
    require(archive["status"]=="PASS_FORMAL_ARCHIVE" and archive["task"]==task and
            archive["replay_sha256"]==digest(load_bytes(folder/"REPLAY.json")) and
            replay["status"]=="PASS" and replay["done"]=={task:archive["done_sha256"]},"Replay binding")
    return archive


def endpoints(folder,task,best,n):
    table=rows(folder/"aps.csv")
    result=[]
    fixed={(r["role"],int(r["epoch"])):r for r in rows(folder/"native.csv") if r["task"]==task and r["mode"]=="FIXED"}
    for role in ROLES:
        for span,epochs in (("Best",[best[role]]),("Last",[n]),("Tail6",list(range(n-25,n+1,5)))):
            def avg(domain,label,field):
                selected=[float(r[field]) for r in table if r["role"]==role and int(r["epoch"]) in epochs
                          and r["task"]==task and r["domain"]==domain and r["label"]==label]
                require(len(selected)==len(epochs),"Incomplete strata")
                return 100*fmean(selected)
            ap={h:avg("mask","macro7",h) for h in ["ap50_95",*(f"ap{x}" for x in range(50,100,5))]}
            count={name:fmean(float(fixed[role,e][name]) for e in epochs)
                   for name in ("mask_tp","mask_fp","mask_fn","box_tp","box_fp","box_fn")}
            result.append(dict(task=task,role=role,span=span,first=epochs[0],last=epochs[-1],**ap,
                  box=avg("box","macro7","ap50_95"),no_tip=avg("mask","macro6_without_tip","ap50_95"),
                  burn=avg("mask","Burn","ap50_95"),crack=avg("mask","Crack","ap50_95"),
                  corrosion=avg("mask","corrosion","ap50_95"),**count))
    return result


def format_endpoints(items):
    cols=("ap50_95","ap50","ap75","box","no_tip","burn","crack","corrosion")
    render=["|角色|位置|轮次|Mask AP|AP50|AP75|Box AP|去 Tip|Burn|Crack|Corrosion|TP|FP|",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in items:
        point=str(row["first"]) if row["first"]==row["last"] else f'{row["first"]}～{row["last"]}'
        render.append("|"+"|".join([row["role"],row["span"],point,*[f'{row[c]:.3f}' for c in cols],
                                 f'{row["mask_tp"]:g}',f'{row["mask_fp"]:g}'])+"|")
    return "\n".join(render)


def increment(contrast):
    lines=["|对照|Best|Last|末六点|去 Tip|Burn|Corrosion|Best 分组区间|",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    notes=[]
    for item in contrast["review"]:
        a=item["reference"]
        ci=item["group_interval"]
        interval=f'[{ci["q025_pp"]:+.2f}, {ci["q975_pp"]:+.2f}]'
        keys=("best_pp","last_pp","tail6_pp","best_no_tip_pp")
        vals=[item[k] for k in keys]+[item["critical"][k]["best_pp"] for k in ("Burn","corrosion")]
        lines.append("|"+"|".join([a,*[f"{v:+.3f}" for v in vals],interval])+"|")
        delta=item["fp_reduction_125_pct"]
        ops=f'在同为 125 个 TP 时，误报降幅为 {delta:+.2f}%' if delta is not None else "未取得可比较的精确 125 TP 点"
        notes.append(f'相对 {a}，{ops}。限制在 93、70 个误报内，最多可检出的 TP 分别变化 '
                     f'{item["tp_change_93"]:+g} 和 {item["tp_change_70"]:+g}。')
    return "\n".join(lines)+"\n\n"+"\n\n".join(notes)


def write(task,conclusion):
    from .replication.slots import SLOTS
    if task in SLOTS:
        from .replication.eval import activate
        with activate(SLOTS[task]):
            return _write(task,conclusion)
    return _write(task,conclusion)


def _write(task,conclusion):
    num=task.lower()
    folder=OUT/num/"formal01"
    comparison=OUT/num/"contrast01"
    home=Path(os.environ["P7_ARCH"])
    private=home/task/"input01"
    archive=verify_public(folder,task)
    pin=archive["done_sha256"]
    done=read(private/"DONE.json")
    n=horizon(task)
    require(pin==digest(load_bytes(private/"DONE.json")) and done["effective_updates"]==n*21 and done["TEST"]==0,
            "Unexpected arm")
    contrast=read(comparison/"CONTRAST.json")
    require(contrast["task"]==task and contrast["status"]=="PASS_CONTRAST" and not contrast["historical_check"]
            and contrast["TEST"]==0 and not contrast["replication_authorized"],"Contrast gate")
    for key,p in contrast["tables"].items():
        require(digest(load_bytes(comparison/(key+".csv")))==p["sha256"],"Changed contrast")
    items=endpoints(folder,task,archive["protection"]["best"],n)
    spec=TASKS[task]
    perf=io.StringIO(newline="")
    writer=csv.DictWriter(perf,list(items[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    jobs=[j for j in usage(home/"logs") if j["job"].startswith((num+"_formal",num+"_resume"))]
    require(jobs and jobs[-1]["status"]=="PASS" and len({j["bundle"] for j in jobs})==1,"Incomplete GPU accounting")
    policy=read(private/"POLICY.json")
    require(policy["implementation"]["bundle"]==jobs[0]["bundle"] and policy["task"]==task,"Package identity")
    elapsed=sum(j["elapsed_ns"] for j in jobs)/1e9
    save_once(folder/"endpoints.csv",perf.getvalue().encode())
    row=dict(task=task,assignment=spec,status="COMPLETE",done=pin,source_commit=policy["code_commit"],
             source=jobs[0]["bundle"],policy=done["policy_sha256"],jobs=[j["job"] for j in jobs],
             supervision_s=elapsed,logged_s=done["seconds"],training_step_s=done["train_seconds"],
             effective_updates=done["effective_updates"],val_passes=done["val_passes"],
             peak_allocated_bytes=done["peak_allocated_bytes"],peak_reserved_bytes=done["peak_reserved_bytes"],
             predictions_bytes=done["prediction_bytes"],amp_skips=done["amp_skips"],TEST=0,
             archive=archive["archive_sha256"],endpoints=digest(load_bytes(folder/"endpoints.csv")),
             contrast=digest(load_bytes(comparison/"CONTRAST.json")))
    save_once(folder/"RESULT.json",encoded(row))
    link="../../results/pcss_phase7/"+num
    body=f"""# {task} · {spec['name']} · Seed{spec['seed']}

{conclusion}

## 完整 VAL 轨迹

V1 VAL 154 图、296 个实例。每五轮独立记录 MASTER 与 EMA 的 STANDARD 和 FIXED。Best 由各角色自身的七类 Box 与 Mask AP50–95 之和最大确定，同分取后。Last 为预算末轮，Tail6 为末六个时点的算术均值。AP 均为百分数，TP 与 FP 使用同一 0.25 固定阈值下的 Mask 计数。

{format_endpoints(items)}

## 配对比较

各臂各自的联合 Best、末点与末六点分别对齐。下表使用 MASTER，单位为百分点。分组区间基于 89 个代理来源组的 2,000 次重抽，条件为当前 VAL 和已选端点。不能据此推断跨种子稳定性或独立设备泛化。

{increment(contrast)}

[同轮与各自最佳]({link}/contrast01/summary.csv) · [操作点]({link}/contrast01/operating.csv) · [配对组]({link}/contrast01/paired.csv) · [分类及全阈值]({link}/formal01/aps.csv) · [原生指标]({link}/formal01/native.csv)

## 执行与验真

有效更新 {row['effective_updates']:,} 次，优化器跳步 {row['amp_skips']}，共 {row['val_passes']} 次评价。正式监督及续训合计 {elapsed:.3f} 秒，步内计时合计 {row['training_step_s']:.3f} 秒。模型内分配峰值 {row['peak_allocated_bytes']/2**30:.3f} GiB。已归档 {archive['members']} 件，压缩后 {archive['archive_bytes']/2**30:.3f} GiB。未访问 TEST。

[运行回执]({link}/formal01/RESULT.json) · [恢复和保护点]({link}/formal01/ARCHIVE.json) · [复算]({link}/formal01/REPLAY.json) · [复验资格核查]({link}/contrast01/CONTRAST.json)
"""
    save_once(HERE/"docs/pcss_phase7"/(task+"_RESULT.md"),body.encode())
    print(format_endpoints(items),increment(contrast),sep="\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=TASKS)
    p.add_argument("conclusion")
    args=p.parse_args()
    write(args.task,args.conclusion)
