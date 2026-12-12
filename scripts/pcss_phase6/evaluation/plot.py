"""Render aggregate Phase 6A evaluation figures only. No data or model access."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def draw(root):
    def read(file):
        with (root / (file + ".csv")).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False, "pdf.fonttype":42, "axes.labelcolor":"#25384b",
                         "text.color":"#192c3e", "xtick.color":"#30485e", "ytick.color":"#30485e",
                         "axes.edgecolor":"#c6d0d9"})
    def save(fig, name):
        for ext in ("png", "pdf"):
            with (root / (name + "." + ext)).open("xb") as f:
                fig.savefig(f, format=ext, dpi=230, bbox_inches="tight", pad_inches=.13,
                            metadata={} if ext=="png" else {"CreationDate": None, "ModDate": None})
        plt.close(fig)

    def keep(r):
        return r["model"]=="26-42-PCSS" and r["reference"]=="26-42-J0" and r["point"]=="best"

    classes = [r for r in read("class_sensitivity") if keep(r)]
    labels = [r["label"] for r in classes]
    ys = np.arange(len(classes))
    fig, axes = plt.subplots(1, 2, figsize=(10.8,4.1), gridspec_kw={"width_ratios":[1.2,1]}, layout="constrained")
    ax=axes[0]
    ax.set_title("a   Contribution to seven-class Mask AP change", loc="left", fontsize=11, weight="bold", pad=16)
    data = [float(r["contribution_macro_pp"]) for r in classes]
    ax.axvline(0,color="#7791a0",lw=1)
    ax.barh(ys, data, color=["#007f80" if x>0 else "#c4512d" for x in data],height=.53)
    for i,x in enumerate(data):
        ax.text(x+(.03 if x>=0 else -.03), i, f"{x:+.2f}" if abs(x)>.005 else "<0.01",
                ha="left" if x>=0 else "right", va="center", fontsize=9)
    ax.set(xlim=(-1.12,1.12), yticks=ys,
           yticklabels=[f"{r['label']}  ({r['gt']})" for r in classes], ylim=(6.5,-.5),
           xlabel="Class AP difference / 7  (percentage points)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax=axes[1]
    ax.set_title("b   PCSS recall at confidence 0.25 and IoU 0.50", loc="left", fontsize=11, weight="bold", pad=16)
    heat = np.full((7,4),np.nan)
    text = {}
    for r in read("size_sensitivity"):
        if keep(r):
            i,j = labels.index(r["label"]), ["tiny","small","medium","large"].index(r["size"])
            if int(r["gt"]):
                heat[i,j]=float(r["model_recall"])
                text[i,j]=f"{r['model_tp']}/{r['gt']}"
    cmap=LinearSegmentedColormap.from_list("val", ["#f5f8fa","#b4dbd7","#056261"])
    cmap.set_bad("#eeeeee")
    ax.imshow(heat,vmin=0,vmax=1,cmap=cmap,aspect="auto")
    for i,j in np.ndindex(heat.shape):
        ax.text(j,i,text.get((i,j),"—"),ha="center",va="center",color="white" if heat[i,j]>.77 else "#142f43")
    ax.set(xticks=range(4),xticklabels=["Tiny","Small","Medium","Large"],yticks=[],
           xlabel="TP / GT by relative area    ·    —  no GT")
    ax.set_xticks(np.arange(-.5,4,1),minor=True)
    ax.set_yticks(np.arange(-.5,7,1),minor=True)
    ax.grid(which="minor",color="white",lw=2)
    ax.tick_params(which="both",length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle("YOLO26 Seed 42   |   PCSS + SupCon vs native at E200", x=.01, ha="left", fontsize=14, weight="bold")
    save(fig, "class_size")

    fig,axes=plt.subplots(1,2,figsize=(10.8,3.9),sharey=True,layout="constrained")
    colors=["#10649b","#c4512d","#007f80"]
    for i,ref in enumerate(("J0","J1")):
        ax=axes[i]
        ax.axhline(0, lw=.9, color="#546573")
        ax.grid(axis="y",alpha=.22)
        for j,(prefix,label) in enumerate(zip(("11-42-","11-142-","26-42-"),
                                             ("YOLO11 · 42","YOLO11 · 142","YOLO26 · 42"))):
            r, = [r for r in read("late_trajectory") if r["model"]==prefix+"PCSS" and r["reference"]==prefix+ref]
            x=list(range(175,201,5))
            values=[float(r[f"E{t}_pp"]) for t in x]
            ax.plot(x,values,marker=("o","s","^")[j],ms=5,color=colors[j],label=label,linewidth=1.9)
        ax.set(xticks=x,xlabel="Epoch",ylim=(-3.45,5.85),yticks=range(-3,6))
        ax.set_title(("a   Relative to native J0","b   Relative to SupCon J1")[i], fontsize=11, loc="left",weight="bold")
    axes[0].set_ylabel("Mask AP difference (percentage points)")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="outside lower center",frameon=False)
    fig.suptitle("Full method at the six scheduled late checkpoints   |   MASTER Standard", x=.01, ha="left",
                 fontsize=14, weight="bold")
    save(fig,"late_steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    draw(parser.parse_args().results)
