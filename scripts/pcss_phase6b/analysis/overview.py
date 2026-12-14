"""Compact MASTER comparison from verified private summaries, with optional B01 reference arms."""
import argparse
from html import escape
import json
from pathlib import Path

from .common import ARMS, GT_SHA, csv_out, digest, label, load_gt_rows, outdir, require, safe, save_json
from .compare import architecture, load_summary, reference


def build_row(alias, item):
    p = item["proof"]
    main = {r["span"]:r for r in item["spans"] if r["role"]=="MASTER" and r["mode"]=="STANDARD"}
    case = item["cases"]["MASTER_BEST"]
    points = {x["point"]:x for x in case["points"]}
    fixed, matched, limited = (points[k] for k in ("fixed","nearest_125","max_tp_fp_le_93"))
    require(all(fixed[k]==main["BEST"][k] for k in ("mask_tp","mask_fp","box_tp","box_fp")),
            "Native MASTER fixed counts differ")
    require(limited["mask_fp"]<=93 and matched["exact_target"]==(matched["mask_tp"]==125),
            "Budget point mismatch")
    r = dict(alias=label(alias), seed=int(p["seed"]), arm=label(p["arm"]),recipe=label(p["recipe"]),
             architecture=architecture(p),init=label(p["init"]), historical=bool(p.get("legacy")),best_epoch=main["BEST"]["epoch"],
             mask_peak_epoch=main["BEST"]["mask_peak_epoch"],mask_peak_ap=main["BEST"]["mask_peak_ap"])
    for name in ("BEST","LAST","TAIL6"):
        for metric in ("mask_ap50_95","no_tip_mask_ap50_95","box_ap50_95","mask_ap50","burn_mask_ap50_95",
                       "corrosion_mask_ap50_95","tip_mask_ap50_95","mask_precision","mask_recall"):
            r[name.lower()+"_"+metric] = main[name][metric]
    r.update(fixed_tp=fixed["mask_tp"],fixed_fp=fixed["mask_fp"],
             fp_at_125=matched["mask_fp"] if matched["exact_target"] else None,
             nearest_tp=matched["mask_tp"],nearest_fp=matched["mask_fp"],nearest_threshold=matched["conf_ge"],
             tp_budget_93=limited["mask_tp"],fp_budget_93=limited["mask_fp"],budget_threshold=limited["conf_ge"])
    for pt,short in (("fixed","fixed"),("nearest_125","nearest"),("max_tp_fp_le_93","budget")):
        for cl,sz,name in (("Burn","all","burn"),("Burn","tiny","tiny_burn"),
                           ("corrosion","all","corrosion"),("corrosion","large","large_corrosion")):
            o, = [x for x in case["subsets"] if x["point"]==pt and x["label"]==cl and x["size"]==sz]
            r[short+"_"+name+"_tp"] = o["tp"]
            r[short+"_"+name+"_hit_groups"] = o["groups_hit"]
    return r


def render(rows):
    doc = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>七类孔探缺陷 · MASTER 验证汇总</title>
<style>
body{font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;color:#173245;background:#f4f7fa;margin:2vw}
main{max-width:1420px;margin:auto}section{background:white;padding:1rem 1.25rem;border-radius:12px;margin:1rem 0;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:.55rem .7rem;border-bottom:1px solid #e2e8ef}
th:first-child,td:first-child{text-align:left}thead{color:#34576a}tbody tr:hover{background:#f0f9fa}
b{color:#08645e}h2{font-size:1.1rem}p,footer{color:#436275}td.bar{min-width:110px;padding-right:0}
span{display:block;padding:3px 7px;border-radius:3px}h1{font-size:1.5rem}
</style><main><h1>七类孔探缺陷 · MASTER 验证汇总</h1>
<p>V1 VAL 共 154 图、296 个实例。仅展示正式结果和已封存历史参考。所有阈值曲线均来自同一验证集，只用于描述。</p>"""]
    def table(title, desc, columns, content):
        doc.append(f"<section><h2>{escape(title)}</h2><p>{escape(desc)}</p><table><thead><tr>")
        doc.extend(f"<th>{escape(c)}</th>" for c in columns)
        doc.append("</tr></thead><tbody>")
        for r in rows:
            doc.append("<tr><td><b>"+escape(r["alias"])+"</b></td>")
            doc.extend(content(r))
            doc.append("</tr>")
        doc.append("</tbody></table></section>")
    def cells(*values):
        return ["<td>"+escape(str(v))+"</td>" for v in values]
    def bar(v):
        require(0<=v<=1,"AP outside range")
        return f'<td class="bar"><span style="background:linear-gradient(to right,#bce9e1 {100*v:.3f}%,transparent 0)">{100*v:.2f}%</span></td>'
    table("主指标与稳定性","Mask AP50–95。所有条形从 0 到 100%。Best 按 Box 与 Mask AP 之和选择，同分取更晚轮次。末六点取 E175～E200。",
          ("标识","种子","实验臂","训练头","配方","初始化","Best 轮","Best","Last","末六点","Best 去 Tip curl"),
          lambda r:cells(r["seed"],r["arm"],"Dense-only" if r["architecture"].endswith("-dense") else "原生双头",r["recipe"],r["init"],r["best_epoch"])+
          [bar(r[k]) for k in ("best_mask_ap50_95","last_mask_ap50_95","tail6_mask_ap50_95","best_no_tip_mask_ap50_95")])
    table("Best 的工作点","固定置信度 0.25。无法恰好获得 125 TP 时该列留空，另列最近点的实际 TP / FP。93 FP 为上限。",
          ("标识","固定 TP","固定 FP","FP @ 125 TP","最近 TP / FP","TP @ ≤ 93 FP","实际 FP"),
          lambda r:cells(r["fixed_tp"],r["fixed_fp"],r["fp_at_125"] if r["fp_at_125"] is not None else "—",
                         f'{r["nearest_tp"]} / {r["nearest_fp"]}',r["tp_budget_93"],r["fp_budget_93"]))
    table("关键缺陷","Best 固定点。每格为命中实例数及涉及的视觉组数，分组无法证明工件独立。",
          ("标识","Burn / 81","tiny Burn / 31","corrosion / 109","large corrosion / 19"),
          lambda r:cells(*(f'{r["fixed_"+k+"_tp"]}  ({r["fixed_"+k+"_hit_groups"]} 组)'
                           for k in ("burn","tiny_burn","corrosion","large_corrosion"))))
    doc.append("<footer>历史臂以 ref_ 开头。阈值、其他工作点及完整精度见同目录 overview.csv。跨种子结论另见配对表。</footer></main></html>")
    return "\n".join(doc)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summary",action="append",default=[])
    cli.add_argument("--b01",type=Path)
    cli.add_argument("--gt",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    require(not a.out.exists(),"New destination required")
    table = load_gt_rows(a.gt)
    items = {}
    if a.b01:
        for arm in ARMS:
            items["ref_"+arm] = reference(safe(a.b01),table,arm)
    for text in a.summary:
        key, folder = text.split("=",1)
        require(key not in items and not key.startswith("ref_"), "Duplicate or reserved alias")
        items[label(key)] = load_summary(Path(folder))
    require(items and len({v["proof"]["done_sha256"] for v in items.values()})==len(items), "Missing or duplicated source")
    rows = [build_row(k,v) for k,v in items.items()]
    html = render(rows)
    out = outdir(a.out)
    csv_out(out/"overview.csv",rows)
    save_json(out/"verification.json",dict(gt_sha256=GT_SHA,arms=len(rows),rows_sha256=digest(rows),
              sources={k:v["proof"]["done_sha256"] for k,v in items.items()}))
    with (out/"overview.html").open("x",encoding="utf8") as f:
        f.write(html)
    print("VERIFIED",len(rows),"MASTER summaries")


if __name__=="__main__":
    main()

