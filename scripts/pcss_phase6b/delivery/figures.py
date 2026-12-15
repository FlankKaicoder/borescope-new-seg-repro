"""Generate two standalone thesis figures from sealed public aggregate tables only."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from scripts.pcss_phase6b.analysis.common import outdir, require, save_json, sha256
from .archives import EVIDENCE

BLUE, GREEN = "#23548c", "#007867"
GRAY, DARK, GRID = "#62707c", "#132d40", "#dce3e8"
LINKS = ("supcon", "pcss", "full")
MARKERS = (("42","o",BLUE),("142","s",GREEN))


def read_rows():
    doc = json.loads(EVIDENCE.read_bytes())
    base = EVIDENCE.parent
    require(doc["status"]=="PASS_8_FORMAL_6_PAIRED" and
            all(sha256(base/k)==v for k,v in doc["tables"].items()), "Unsealed input")
    def load(name, **select):
        with (base/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
            return [x for x in csv.DictReader(f) if all(x[k]==v for k,v in select.items())]
    contrasts = load("contrasts/paired_spans",role="MASTER",mode="STANDARD")
    points = load("operating",role="MASTER",span="BEST")
    tasks = ("T02","T04","T05","T06","T07","T08")
    require(set(doc["final"])==set(tasks) and len(contrasts)==18, "Paired matrix incomplete")
    return contrasts,points,tasks


def clean(ax):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both",length=0,labelcolor=GRAY,pad=7)
    ax.grid(axis="x",color=GRID,lw=.75)


def effects(rows):
    fig, axes=plt.subplots(1,3,figsize=(11.2,4.18),sharey=True)
    fig.subplots_adjust(left=.124,right=.98,top=.72,bottom=.19,wspace=.07)
    fig.text(.015,.91,"辅助监督对分割精度的影响",fontsize=16,weight="bold")
    fig.text(.016,.827,"V1 VAL   /   MASTER  ·  Mask AP50–95 变化（百分点）",fontsize=10,color=GRAY)
    for ax,span,title in zip(axes,("BEST","LAST","TAIL6"),("联合 Best","E200 Last","E175–200 末六点均值")):
        clean(ax)
        ax.set_xlim(-6.35,2.1)
        ax.set_ylim(-.52,2.55)
        ax.set_xticks([-6,-4,-2,0,2])
        ax.axvline(0,color=GRAY,lw=1.25)
        ax.set_title(title,loc="left",fontsize=11,pad=8)
        for y,kind in zip([2,1,0],LINKS):
            for i,(seed,sym,color) in enumerate(MARKERS):
                r, = [x for x in rows if (x["kind"],x["span"],x["seed"])==(kind,span,seed)]
                v=float(r["mask_ap50_95_delta_pp"])
                off=y+(.165 if i==0 else -.165)
                ax.plot([0,v],[off,off],color=color,lw=2,alpha=.75)
                ax.plot(v,off,sym,ms=6,color=color,label="Seed "+seed if y==2 else None)
                ax.annotate(f"{v:+.2f}",(v,off),xytext=((-6 if v<0 else 6),0),textcoords="offset points",
                            va="center",ha="right" if v<0 else "left",color=color,fontsize=9)
        ax.set_yticks([2,1,0],["J1 − J0","J2 − J1","J2 − J0"],fontsize=11)
    axes[0].tick_params(axis="y",colors=DARK)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,ncol=2,bbox_to_anchor=(.99,.976),loc="upper right")
    fig.text(.016,.025,"J0 基础模型     J1 增加 SupCon     J2 再增加 PCSS     ·     两种子共用一次 TRAIN 内蒸馏初始化",fontsize=9,color=GRAY)
    return fig


def budgets(points,tasks):
    fig, axes=plt.subplots(1,2,figsize=(10.6,4.28),sharey=True)
    fig.subplots_adjust(left=.082,right=.97,top=.72,bottom=.19,wspace=.12)
    fig.text(.015,.91,"相同检出量与误报约束下的三臂表现",fontsize=16,weight="bold")
    fig.text(.016,.827,"V1 VAL   /   MASTER 联合 Best   ·   154 张图，296 个实例   ·   同类 Mask IoU ≥ 0.50",fontsize=10,color=GRAY)
    for j,(ax,key,axis,title) in enumerate(zip(axes,("nearest_125","max_tp_fp_le_93"),("mask_fp","mask_tp"),
                ("恰好检出 125 个时的误报数  ·  越少越好","误报最多 93 个时的检出数  ·  越多越好"))):
        clean(ax)
        ax.set_xlim((0,145) if not j else (0,162))
        ax.set_xticks([0,30,60,90,120]+([150] if j else []))
        ax.set_ylim(-.52,2.55)
        ax.set_title(title,loc="left",pad=8,fontsize=11)
        for i,(seed,sym,color) in enumerate(MARKERS):
            for k,y in enumerate([2,1,0]):
                row, = [x for x in points if (x["task"],x["point"])==(tasks[3*i+k],key)]
                tp,fp=int(row["mask_tp"]),int(row["mask_fp"])
                require(row["seed"]==seed and (tp==125 if not j else fp<=93),"Inexact comparison")
                val=int(row[axis])
                off=y+(.17 if i==0 else -.17)
                ax.barh(off,val,height=.26,color=color,label="Seed "+seed if y==2 else None)
                ax.text(val+1.6,off,str(val),va="center",color=color,fontsize=10)
        ax.set_yticks([2,1,0],["J0","J1","J2"],fontsize=11)
    axes[0].tick_params(axis="y",colors=DARK)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,ncol=2,bbox_to_anchor=(.99,.976),loc="upper right")
    fig.text(.016,.025,"各模型分别在 VAL 上选取可达工作点。误报上限相同，实际误报数可不同。",fontsize=9,color=GRAY)
    return fig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--font",required=True,type=Path)
    a=p.parse_args()
    font_manager.fontManager.addfont(a.font)
    name=font_manager.FontProperties(fname=a.font).get_name()
    mpl.rcParams.update({"font.family":name,"font.size":10,"text.color":DARK,"axes.titleweight":"bold",
                         "svg.fonttype":"path","svg.hashsalt":"pcss-phase6","axes.unicode_minus":True})
    rows,points,tasks=read_rows()
    dest=outdir(a.out)
    assets={}
    for title,fig in (("mask_deltas",effects(rows)),("operating_points",budgets(points,tasks))):
        for ext in ("svg","png"):
            target=dest/(title+"."+ext)
            options={"metadata":{"Date":None}} if ext=="svg" else {"dpi":240}
            fig.savefig(target,**options)
            if ext=="svg":
                # Matplotlib emits trailing spaces in multiline path attributes.
                target.write_bytes(b"".join(row.rstrip()+b"\n" for row in target.read_bytes().splitlines()))
            assets[target.name]=sha256(target)
        plt.close(fig)
    save_json(dest/"figures.json",dict(evidence=sha256(EVIDENCE),font=name,matplotlib=mpl.__version__,assets=assets))
    print("Verified inputs",len(rows),len(points),len(assets))


if __name__=="__main__":
    main()
