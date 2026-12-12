"""Aggregate plots for the Phase 6A report. No image or group identifier is plotted."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

BLUE, RUST, INK = "#185784", "#bb4e19", "#172d3f"
MUTED, RULE, PALE = "#485d6b", "#d5dfe5", "#eff4f6"
COLORS = (BLUE, RUST)


def style():
    installed = {font.name for font in fontManager.ttflist}
    cjk = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei") if n in installed), None)
    if not cjk:
        raise RuntimeError("A Simplified Chinese font is required")
    plt.rcParams.update({"font.family": [cjk], "font.size": 10.5, "axes.titleweight": "bold",
                         "axes.titlesize": 12, "axes.titlepad": 12, "axes.labelpad": 6, "axes.labelcolor": MUTED,
                         "text.color": INK, "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "grid.color": RULE,
                         "grid.linewidth": .65, "figure.facecolor": "white", "pdf.fonttype": 42})


def key(fig, handles=None):
    handles = handles or [Patch(facecolor=c, label=l) for c, l in zip(COLORS, ("TRAIN", "VAL"))]
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(.53, 1),
               borderaxespad=0, frameon=False, handlelength=1.45, columnspacing=2.5)


def save(fig, output, name, note):
    fig.text(.5, .015, note, ha="center", va="bottom", color=MUTED, fontsize=9.5)
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else None
        fig.savefig(output / f"{name}.{ext}", dpi=240, bbox_inches="tight", pad_inches=.13, metadata=meta)
    plt.close(fig)


def horizontal(ax, title, names, show_labels=True):
    ax.set_title(title, loc="left")
    ax.set_yticks(range(len(names)), names if show_labels else [])
    ax.set_ylim(len(names)-.4, -.6)
    ax.grid(axis="x")
    ax.tick_params(axis="x", pad=5)
    ax.tick_params(axis="y", pad=8)
    for i in range(1, len(names), 2):
        ax.axhspan(i-.49, i+.49, color=PALE, zorder=-2)


def support(results, output, classes, splits):
    lookup = {(x["split"], x["class_name"]): x for x in results["class_support"]}
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 5.65))
    fig.subplots_adjust(left=.155, right=.99, bottom=.145, top=.825, wspace=.15)
    key(fig)
    for j, (ax, label, rate, field, limit) in enumerate(zip(
            axes, ("(a)  各类实例占比", "(b)  阳性图像覆盖率", "(c)  视觉组覆盖率"),
            ("instance_fraction", "image_coverage", "group_coverage"), ("instances", "images", "groups"), (.48, .36, .40))):
        horizontal(ax, label, classes, j == 0)
        for i, split in enumerate(splits):
            values = [lookup[split, cls] for cls in classes]
            bars = ax.barh(np.arange(len(classes)) + (i-.5)*.34, [v[rate] for v in values],
                           color=COLORS[i], height=.265)
            ax.bar_label(bars, [str(v[field]) for v in values], fontsize=9, color=COLORS[i], padding=3)
        ax.set_xlim(0, limit)
        ax.set_xticks(np.arange(0, limit+.001, .10))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    save(fig, output, "coverage",
         "条长为各划分内的比例，条末为计数。TRAIN 与 VAL 分别有 1,266 / 296 个实例、668 / 154 张图像、632 / 89 个视觉组。")


def density(results, output, classes, splits):
    fig, (ax, right) = plt.subplots(1, 2, figsize=(11.2, 5.2), gridspec_kw={"width_ratios": (1.03, 1)})
    fig.subplots_adjust(left=.055, right=.975, bottom=.18, top=.81, wspace=.52)
    key(fig)
    ax.set_title("(a)  每张图像包含的实例数", loc="left")
    ax.grid(axis="y")
    ax.set_ylim(0, .8)
    ax.set_yticks(np.arange(0, .81, .2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_ylabel("图像占比")
    ax.set_xticks(range(5), ("1", "2", "3–4", "5–9", "≥10"))
    ax.tick_params(axis="x", pad=7)
    horizontal(right, "(b)  实例最多的三张图合计占比", classes)
    right.set_xlim(0, 1.05)
    right.set_xticks(np.arange(0, 1.01, .25))
    right.xaxis.set_major_formatter(PercentFormatter(1, 0))
    for i, split in enumerate(splits):
        freq = {x["instance_count"]: x["units"] for x in results["density"]
                if x["unit"] == "image" and x["split"] == split}
        bins = (1, 2, 3, 5, 10, 100)
        values = [sum(n for k, n in freq.items() if a <= k < b) for a, b in zip(bins, bins[1:])]
        bars = ax.bar(np.arange(5)+(i-.5)*.39, np.array(values)/sum(values), width=.345, color=COLORS[i])
        ax.bar_label(bars, [str(n) for n in values], color=COLORS[i], padding=3, fontsize=9.4)
        top = {x["class_name"]: x["image_top3_share"] for x in results["class_support"] if x["split"] == split}
        right.barh(np.arange(len(classes))+(i-.5)*.33, [top[k] for k in classes], height=.255, color=COLORS[i])
    save(fig, output, "density_concentration",
         "左图数字为图像数。右图在各类别内独立排序，Tip curl 的 VAL 只有三张图。")


def geometry(results, output, classes, splits):
    data = {(x["split"], x["class_name"], x["feature"]): x for x in results["geometry_quantiles"]}
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 5.6))
    fig.subplots_adjust(left=.155, right=.99, bottom=.14, top=.815, wspace=.18)
    key(fig, [Line2D([], [], marker=m, color=c, linewidth=2, label=l)
              for m, c, l in zip(("o", "D"), COLORS, ("TRAIN", "VAL"))])
    for j, (ax, label, variable) in enumerate(zip(axes,
            ("(a)  多边形面积（px²）", "(b)  轴对齐框短边（px）", "(c)  框内目标填充率"),
            ("area640_px2", "short640_px", "fill"))):
        horizontal(ax, label, classes, j == 0)
        if j < 2:
            ax.set_xscale("log")
            ax.set_xlim((40, 56000) if j == 0 else (4, 300))
            ticks = [100, 1000, 10000] if j == 0 else [4, 8, 16, 32, 64, 128, 256]
            ax.set_xticks(ticks, [str(n) for n in ticks])
            ax.minorticks_off()
        else:
            ax.set_xlim(0, .8)
            ax.set_xticks(np.arange(0, .81, .2))
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        for i, split in enumerate(splits):
            for k, name in enumerate(classes):
                d = data[split, name, variable]
                y = k + .32*(i-.5)
                ax.plot([d["q25"], d["q75"]], [y, y], color=COLORS[i], lw=2.4, solid_capstyle="round")
                ax.plot(d["q50"], y, marker=("o", "D")[i], color=COLORS[i], ms=6,
                        markeredgewidth=.65, markeredgecolor="white")
    save(fig, output, "scale_shape",
         "点为中位数，线为四分位区间。面积与短边按 640 × 640 等比例缩放和填充计算，横轴为对数刻度。")


def bounds(results, output):
    rows = [x for x in results["val_fixed_bounds"] if x["arm"] == "pcss" and x["unit"] == "group"
            and x["gt"] >= 8 and x["class_name"] != "Overall"]
    labels = [r["class_name"] + "   " + r["size_bin"] for r in rows]
    fig, ax = plt.subplots(figsize=(10.8, .35*len(rows)+1.85))
    fig.subplots_adjust(left=.245, right=.78, bottom=.155, top=.88)
    horizontal(ax, "", labels)
    key(fig, [Line2D([], [], color=BLUE, lw=3, label="各组等权召回率的可行范围"),
              Line2D([], [], marker="o", color=RUST, lw=0, label="实测实例召回率")])
    for j, (text, offset) in enumerate((("TP / GT", 1.1), ("视觉组数", 1.27))):
        ax.text(offset, 1.02, text, ha="center", va="bottom", transform=ax.transAxes, weight="bold", fontsize=10)
        for k, r in enumerate(rows):
            ax.text(offset, k, f'{r["tp"]} / {r["gt"]}' if not j else str(r["units"]), va="center", ha="center",
                    transform=ax.get_yaxis_transform(), fontsize=10)
    for i, item in enumerate(rows):
        lo, hi = item["equal_weight_recall_min"], item["equal_weight_recall_max"]
        ax.plot([lo, hi], [i, i], marker="|", markersize=9, color=BLUE, lw=2.5, markeredgewidth=1.5, zorder=2)
        ax.plot(item["tp"]/item["gt"], i, "o", color=RUST, ms=7, markeredgecolor="white", markeredgewidth=.8)
    ax.set_xlim(-.02, 1.02)
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    save(fig, output, "group_bounds",
         "YOLO26 PCSS λ24，VAL 固定点。图示 GT ≥ 8 的类别与尺度组合。蓝线由组容量及 TP 总数约束，无置信区间含义。")


def plot(results, output, classes, splits):
    style()
    support(results, output, classes, splits)
    density(results, output, classes, splits)
    geometry(results, output, classes, splits)
    bounds(results, output)
