"""Write an individual, reproducible closed-arm report without making a method choice."""
import argparse
from pathlib import Path

from .evidence import PUBLIC, RUN, arm
from scripts.pcss_phase6b.analysis.common import ROLES, SPANS, read, safe, require, sha256
from scripts.pcss_phase6b.rotation.report import report


def contrast(directory, url, task, branch, pin):
    if branch=="j0":
        return []
    import csv
    ref = directory/"reference01"
    identity = read(ref/"verification.json")
    selected = [t for t in identity["pairs"] if t[2]==task]
    expected = ["supcon"] if branch=="j1" else ["pcss","full"]
    require([p[0] for p in selected]==expected and identity["references"][task]["binding_sha256"]==pin,
            "Reference differs")
    def rows(file):
        with (ref/(file+".csv")).open(encoding="utf-8-sig") as f:
            return [item for item in csv.DictReader(f, strict=True) if item["after"]==task]
    sp, op, gr = map(rows, ("paired_spans","paired_operating","paired_groups"))
    output = ["","## 同种子配对比较","",
              "增量用百分点表示，各臂选取各自的联合 Best。前六列数值是 MASTER Mask AP50–95。","",
              "| 差值 | Best | Last | 末六点 | 去 Tip Best | Burn Best | corrosion Best | EMA Best |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    details = []
    for kind,base,target in selected:
        def delta(endpoint="BEST",prefix="",role="MASTER"):
            row, = [v for v in sp if v["kind"]==kind and v["mode"]=="STANDARD" and v["role"]==role and v["span"]==endpoint]
            require(row["before"]==base and row["alignment"]=="SAME_NATIVE_BATCHES_AND_STATE","Mixed controls")
            return f'{float(row[prefix+"mask_ap50_95_delta_pp"]):+.3f}'
        order = [delta(),delta("LAST"),delta("TAIL6"),delta(prefix="no_tip_"),delta(prefix="burn_"),
                 delta(prefix="corrosion_"),delta(role="EMA")]
        output.append(f'| {target} − {base} | '+" | ".join(order)+" |")
        for pt,label in (("nearest_125","125 TP"),("max_tp_fp_le_93","FP ≤ 93")):
            def correct(v):
                return v["kind"]==kind and v["endpoint"]=="MASTER_BEST" and v["point"]==pt
            point, = [v for v in op if correct(v)]
            if pt=="nearest_125" and point["eligible_for_pool"]!="True":
                label="最近可达点"
            def movement(cl, size="all"):
                v, = [g for g in gr if correct(g) and (g["label"],g["size"])==(cl,size)]
                return (f'{v["before_tp"]}→{v["after_tp"]}',f'{v["groups_net_better"]} / {v["groups_net_worse"]}',
                        f'{float(v["group_recall_mean_delta_pp"]):+.2f}')
            tot = movement("all")
            burn,corr = movement("Burn"),movement("corrosion")
            details.append(f'| {base}→{target} | {label} | {tot[0]} | {point["control_mask_fp"]}→{point["candidate_mask_fp"]} | '
                           f'{burn[0]} · {movement("Burn","tiny")[0]} | {corr[0]} · {movement("corrosion","large")[0]} | '
                           f'{tot[1]} | {burn[2]} / {corr[2]} |')
    output += ["","| 对照→候选 | 条件 | TP | FP | Burn · tiny | corrosion · large | 总体净增 / 净减组数 | 两类等组召回变化 |",
               "|---|---|---:|---:|---:|---:|---:|---:|",*details,"",
               "仅用 MASTER Best。右列为 Burn、corrosion 在各自有标注的组内等权平均召回变化，单位为百分点。"
               "上限相同仍可能出现不同的实际误报数。不同工作点的检测结果不能合并。",
               "",f'[角色和端点]({url}/reference01/paired_spans.csv) · [实际工作点]({url}/reference01/paired_operating.csv) · '
               f'[配对得失]({url}/reference01/paired_groups.csv)']
    return output


def record(base, task, pin):
    budget, _, tables = arm(base,task,pin)
    branch = budget["arm"]
    label = ("c" if int(task[1:]) < 4 else "d")+task[1:]
    source = base/label/"input01"
    done = read(source/"DONE.json")
    sub = base/"_packages"/(label+"-formal-01")
    audit = base/"_packages"/(label+"-audit-01")
    checked = read(audit/"VERIFIED.json")
    receipt = read(audit/"INDEX_UPDATE.json")
    require(checked["status"]=="VERIFIED" and checked["member_count"]==35 and
            sha256(audit/"VERIFIED.json")==receipt["verified_receipt_sha256"] and receipt["status"]=="PUBLISHED",
            "Incomplete log preservation")
    rotation = read(PUBLIC/label/"rotation01.json")
    require(rotation==report(sub,task,branch,sha256(sub/"PERMIT.json"))
            and rotation["verified_receipt"]==pin and rotation["status"]=="CONFIRMED","Rotation mismatch")
    role = {"j0":"J0 基础","j1":"J1 SupCon","pcss":"J2 SupCon + PCSS"}[branch]
    url = "../../results/pcss_phase6b/"+label
    lines = [f'# {task} · Seed{budget["seed"]} · {role}',"",
        f'{budget["start"]} 至 {budget["end"]}。本轮第 {int(task[1:])}/8 次正式下游训练。'
        f'[冻结方案](FINAL_BASIS.md)与[工程准入]({task}_SMOKE01.md)均已核对。'
        '原生 YOLO26n-seg、A0、B05、V1 TRAIN 668，VAL 154 图 296 实例。两角色独立选模。',"",
        "## 完整评价","",
        "| 角色 | 端点 | 轮次 | Mask AP50–95 | 去 Tip | Box AP50–95 | Burn | corrosion |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    peaks = []
    for r in ROLES:
        for name in SPANS:
            x, = [v for v in tables["endpoints"] if v["role"]==r and v["span"]==name]
            vals = [x[k] for k in ("mask_ap50_95","no_tip_mask_ap50_95","box_ap50_95",
                                    "burn_mask_ap50_95","corrosion_mask_ap50_95")]
            lines.append(f'| {r} | {name} | {x["epoch"] or "175～200"} | '+
                         " | ".join(f"{k:.3%}" for k in vals)+" |")
            if name=="BEST":
                peaks.append(f'{r} 单独按 Mask 达峰在 E{x["mask_peak_epoch"]:03}，为 {x["mask_peak_ap"]:.3%}')
    lines += ["","。".join(peaks)+"。主表按 Standard 的 Box 与 Mask AP50–95 之和取 Best，平局取后。"
              "TAIL6 为每五轮一次的末六点均值。若 Best 为 E200，则与 Last 仅是同一份结果。","",
              "## MASTER 工作点","",
              "| 端点 | 条件 | TP / FP / FN | Burn TP / FP | tiny Burn TP | corrosion TP / FP | large corrosion TP | 命中组 |",
              "|---|---|---|---|---:|---|---:|---:|"]
    for name in ("BEST","LAST"):
        for pt,caption in (("fixed","0.25"),("nearest_125","125 TP"),("max_tp_fp_le_93","FP ≤ 93"),
                           ("max_tp_fp_le_70","FP ≤ 70")):
            def match(v):
                return v["role"]=="MASTER" and v["span"]==name and v["point"]==pt
            def subset(cl,size="all"):
                item, = [v for v in tables["subsets"] if match(v) and v["label"]==cl and v["size"]==size]
                return item
            def hits(cl,size="all"):
                row = subset(cl,size)
                return f'{row["tp"]}/{row["gt"]}'
            x, = [v for v in tables["operating"] if match(v)]
            if pt=="nearest_125" and not x["exact_target"]:
                caption="最近可达点"
            lines.append(f'| {name} | {caption} | {x["mask_tp"]} / {x["mask_fp"]} / {x["mask_fn"]} | '
                         f'{subset("Burn")["tp"]} / {x["burn_fp"]} | {hits("Burn","tiny")} | '
                         f'{subset("corrosion")["tp"]} / {x["corrosion_fp"]} | {hits("corrosion","large")} | '
                         f'{subset("all")["groups_hit"]}/89 |')
    lines += ["","同分整体进入并重匹配。预算和等召回是 VAL 上的可达点，只供比较。固定点 TP/FP 以 Mask IoU 0.5 为准。"
              "组为视觉代理，不能当作独立工件。","",
              f'[全程]({url}/formal01/trajectory.csv) · [七类]({url}/formal01/classes.csv) · '
              f'[阈值与实际计数]({url}/formal01/points.csv) · [尺度]({url}/formal01/strata.csv) · '
              f'[角色与回执]({url}/formal01/receipts.csv) · [深验]({url}/formal01/verification.json)',"",
              "## 训练与验收","",
              f'有效更新 4,200，零跳步。监督进程 {budget["wall_seconds"]:,.0f} 秒，'
              f'训练段 {budget["train_seconds"]:,.2f} 秒，评价段 {budget["val_seconds"]:,.2f} 秒。'
              f'显存峰值分配 {budget["allocated"]:,} B、保留 {budget["reserved"]:,} B。'
              f'160 份评价、80 份预测包均已核对，逐图预测 {budget["predictions"]:,} B。']
    if branch=="pcss":
        replay = read(PUBLIC/label/"formal_replay01.json")
        require(replay["receipt"]==pin and replay["done"]==budget["done_sha256"] and
                replay["status"]=="PASS_FORMAL_STEP_IDENTITIES" and replay["checked"]==4200 and
                all(replay[k]==budget[k] for k in ("seed","manifest","plan","roi","slots","active")), "Unmatched PCSS")
        lines += ["",f'独立 CPU 供包与正式日志[逐步一致]({url}/formal_replay01.json)。'
                  f'实际 {budget["active"]:,} 个活跃步，{budget["roi"]:,} 个 ROI，{budget["slots"]:,} 个 N 图像槽位。'
                  f'六类曝光顺序为去掉 Tip 后的原始类别顺序，各类为 {done["actual_class_exposures"]}。'
                  '对照估计完整 J2 相对 J1 的增量，不能单独量化曝光重分配的效果。']
    lines += contrast(PUBLIC/label,url,task,branch,budget['done_sha256'])
    kept = "、".join(f"E{i:03}" for i in rotation["retained_epochs"])
    retention = rotation["retention"]
    lines += ["","## 归档与恢复","",f'Windows 包 {label}-formal-01 共 607 件，{budget["members_bytes"]:,} B，'
              f'压缩 {budget["archive_bytes"]:,} B，SHA256 `{budget["archive_sha256"]}`。'
              f'41 份状态与 80 份预测压缩件通过 CRC，CPU 抽恢复轮次 {rotation["restored_cpu"]}。'
              'Windows 独立恢复 525 件供分析。'
              f'补充包 {label}-audit-01 共 35 件，SHA256 `{checked["sha256"]}`。',"",
              f'[轮转回查]({url}/rotation01.json)通过。服务器保留 {kept}，'
              f'共保留 {retention["retained"]} 件。仅移除已验证冗余中间状态 {retention["removed"]} 份、'
              f'{retention["logical_bytes"]:,} B。完整历史状态仍可从独立归档恢复。']
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-root",type=Path,required=True)
    p.add_argument("--task",choices=[f"T0{n}" for n in range(4,9)],required=True)
    p.add_argument("--receipt",required=True)
    a=p.parse_args()
    body=record(safe(a.index_root/RUN),a.task,a.receipt)
    path=PUBLIC.parents[1]/"docs/pcss_phase6b"/(a.task+"_RESULT.md")
    with path.open("x",encoding="utf8",newline="\n") as f:
        f.write(body)
    print(path.name, sha256(path))
