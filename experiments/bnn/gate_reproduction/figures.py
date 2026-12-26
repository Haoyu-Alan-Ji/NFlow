"""Regenerate the two Chinese primary-study figures from compact CSVs only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT/"results/bnn/gate_reproduction"
OUT = ROOT/"figures/bnn/gate_reproduction"
INK, MID, LINE, ZERO = "#142D40", "#425D73", "#DBE4EB", "#8194A5"
ORANGE, TEAL, BLUE, REF = "#B74707", "#00796E", "#26558B", "#5C6573"
FONTS = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "PingFang SC", "SimHei")
# Display factor, minimum axis span and decimal places for the printed mean.
METRICS = {"r2": ("测试信号 R²", 1, .1, 3), "fp": ("误选数", 1, 2, 2),
           "fn": ("漏选数", 1, 1, 2), "path_density": ("路径密度", 100, .1, 3)}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/(name+".png"), dpi=240, facecolor="white")
    fig.savefig(OUT/(name+".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def limits(values, minimum, zero=True):
    a = np.asarray(values, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if zero or not len(a):
        a = np.r_[a, 0.]
    lo, hi = a.min(), a.max()
    pad = max(.10*(hi-lo), (minimum-hi+lo)/2)
    return lo-pad, hi+pad


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MID, length=0, labelsize=10, pad=5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(color=LINE, lw=.7)


def matched(pairs, contrasts, width):
    """One row per width. A point is a paired seed, with no posterior-draw replication."""
    valid = pairs[pairs.valid == 1]
    scales = sorted(pairs.gate_scale.unique())
    nr = len(scales)
    ci = contrasts.set_index(["gate_scale", "metric"]).sort_index()
    ranges = {}
    for metric, (_, scale, minimum, _) in METRICS.items():
        vals = valid["d_"+metric].to_numpy()
        bars = ci.xs(metric, level=1)[["lo", "hi"]].to_numpy().ravel()
        ranges[metric] = limits(scale*np.r_[vals, bars], minimum)
    fig, axes = plt.subplots(nr, 3, figsize=(15.2, 3.12*nr+2.85), squeeze=False)
    fig.subplots_adjust(left=.186, right=.971, top=.796, bottom=.151, hspace=.53, wspace=.23)
    fig.text(.035, .934, "正弦和式交互组的恢复、选择与路径密度    /    同种子配对差",
             weight="bold", color=INK, fontsize=20)
    fig.text(.035, .885, "所有差值均为 Smooth Step 减 Normalized ReQU（ρ = 1）    ·    "
             "纵轴向上表示测试信号 R² 提高，横轴向左表示该项减少", color=MID, fontsize=12)
    fig.text(.035, .833, "Smooth Step 宽度", weight="bold", fontsize=12, color=INK)
    for j, metric in enumerate(("fp", "fn", "path_density")):
        start = axes[0, j].get_position().x0
        title = METRICS[metric][0]+"之差"+("（百分点）" if j == 2 else "")
        fig.text(start, .833, title, fontsize=13, color=INK, weight="bold")
    for i, delta in enumerate(scales):
        block = valid[valid.gate_scale == delta]
        y = block.d_r2
        ry = ci.loc[(delta, "r2")]
        box = axes[i, 0].get_position()
        if int(ry.n_valid) != len(block):
            raise ValueError("Paired counts disagree between tables")
        fig.text(.035, box.y1-.05*box.height, f"δ = {delta:g}", fontsize=15, weight="bold", color=INK)
        if delta == width:
            fig.text(.035, box.y1-.21*box.height, "锁定迁移宽度", color=TEAL, fontsize=11)
        fig.text(.035, box.y1-.38*box.height, f"有效 {len(y)} / {ry.n_total:.0f}", color=MID, fontsize=11)
        if len(y):
            fig.text(.035, box.y1-.58*box.height, "平均 R² 差", fontsize=11, color=MID)
            fig.text(.035, box.y1-.76*box.height, f"{ry['mean']:+.3f}", weight="bold", fontsize=15, color=ORANGE)
            if len(y) > 1:
                fig.text(.035, box.y1-.92*box.height, f"[{ry.lo:.3f}, {ry.hi:.3f}]", color=MID, fontsize=10)
        for j, metric in enumerate(("fp", "fn", "path_density")):
            ax = axes[i, j]
            if not len(y):
                ax.set_axis_off()
                ax.text(.5, .5, "无有效配对", ha="center", transform=ax.transAxes, color=MID)
                continue
            _, scale, _, digits = METRICS[metric]
            x, rx = scale*block["d_"+metric], ci.loc[(delta, metric)]
            ax.set(xlim=ranges[metric], ylim=ranges["r2"])
            style(ax)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.axvline(0, color=ZERO, lw=1)
            ax.axhline(0, color=ZERO, lw=1)
            ax.scatter(x, y, s=42, color=TEAL, edgecolors="white", linewidth=.5, alpha=.65, zorder=3)
            mx, my = scale*rx["mean"], ry["mean"]
            ax.text(0, 1.035, f"平均差 {mx:+.{digits}f}", color=MID, fontsize=10.8, transform=ax.transAxes)
            if len(y) > 1:
                ax.plot([scale*rx.lo, scale*rx.hi], [my, my], color=ORANGE, lw=2.3, zorder=4)
                ax.plot([mx, mx], [ry.lo, ry.hi], color=ORANGE, lw=2.3, zorder=4)
            ax.scatter(mx, my, marker="D", s=70, color=ORANGE, edgecolors="white", linewidth=1, zorder=5)
    fig.text(.035, .065, "圆点为单个种子的配对差，部分点可重合。菱形为配对均值，橙线为横纵两项均值各自的 95% 配对 t 区间。",
             color=MID, fontsize=11.3)
    fig.text(.035, .027, "只比较同一 GPU 环境下的两种门。路径密度降低可能伴随整层断路，需结合恢复和断路比例解释。",
             color=MID, fontsize=11.3)
    save(fig, "paired")


def compare(history, cpu, gpu, width):
    """Absolute scores. Separate archived means from the matched GPU experiments."""
    original = gpu[gpu.gate_type == "normalized_requ"]
    smooth = gpu[gpu.gate_type == "smooth_step"].sort_values("gate_scale")
    if len(history) != 1 or len(cpu) != 1 or len(original) != 1:
        raise ValueError("Expected one historical, one restored CPU and one matched GPU reference")
    material = pd.concat([history, cpu, original, smooth], ignore_index=True)
    n = len(material)
    labels = ["原稿参照", "还原环境 CPU", "配对环境 GPU"] + ["配对环境 GPU"]*len(smooth)
    gates = ["Normalized ReQU   ρ = 1"]*3 + [f"Smooth Step   δ = {w:g}" for w in smooth.gate_scale]
    colors = [REF, BLUE, BLUE] + [ORANGE if w == width else TEAL for w in smooth.gate_scale]
    fig, axes = plt.subplots(1, 4, figsize=(16, 1.05*n+2.9))
    fig.subplots_adjust(left=.213, right=.94, top=.776, bottom=.18, wspace=.56)
    fig.text(.033, .923, "正弦和式交互组    /    原门复现与相同预算下的换门结果",
             fontsize=20, color=INK, weight="bold")
    fig.text(.033, .866, "横线为按数据种子计算的 95% t 区间    ·    右侧为均值    ·    "
             "橙色标记锁定的迁移宽度    ·    有效次数 / 计划次数", fontsize=12, color=MID)
    fig.text(.033, .806, "来源与结构门", weight="bold", color=INK, fontsize=13)
    y = np.arange(n, dtype=float)
    y[2:] += .23
    for ax, (metric, (title, scale, minimum, digits)) in zip(axes, METRICS.items()):
        vals = scale*material[[metric+"_mean", metric+"_lo", metric+"_hi"]].to_numpy(float)
        ax.set(xlim=limits(vals, minimum, zero=False), ylim=(y[-1]+.55, -.55))
        style(ax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_yticks([])
        ax.axhline(1.615, color=ZERO, lw=1)
        if ax.get_xlim()[0] < 0 < ax.get_xlim()[1]:
            ax.axvline(0, color=ZERO, lw=.9)
        fig.text(ax.get_position().x0, .806, title+("（%）" if metric == "path_density" else ""),
                 fontsize=13, weight="bold", color=INK)
        for i, (mean, lo, hi) in enumerate(vals):
            if np.isfinite(mean):
                ax.plot([lo, hi], [y[i], y[i]], lw=2.5, color=colors[i], solid_capstyle="round")
                ax.scatter(mean, y[i], s=65, color=colors[i], edgecolors="white", linewidth=.85, zorder=3)
            value = f"{mean:.{digits}f}" if np.isfinite(mean) else "缺失"
            ax.text(1.03, y[i], value, va="center", ha="left", fontsize=11, color=colors[i],
                    transform=ax.get_yaxis_transform())
    for i, row in material.iterrows():
        transform = axes[0].get_yaxis_transform()
        axes[0].text(-1.39, y[i]-.135, labels[i], color=INK, va="center",
                     weight="bold", fontsize=11.5, transform=transform)
        axes[0].text(-.33, y[i]-.135, f"{row.n_valid:.0f}/{row.n_total:.0f}", color=MID, va="center",
                     ha="right", fontsize=10.5, transform=transform)
        axes[0].text(-1.39, y[i]+.163, gates[i], va="center", color=colors[i], fontsize=11.2, transform=transform)
    fig.text(.033, .076, "原稿参照取自固定提交的历史汇总。CPU 行使用归档软件版本重跑，原稿逐次状态不完整。分隔线以下为本轮 GPU 配对实验。",
             fontsize=11.2, color=MID)
    fig.text(.033, .032, "恢复用测试集无噪信号评分。误选和漏选按输入 PIP 严格大于 0.5 计算。未设非劣界，区间重叠不表示等价。",
             fontsize=11.2, color=MID)
    save(fig, "comparison")


def main():
    def read(name):
        return pd.read_csv(SOURCE/(name+".csv"), float_precision="round_trip")

    def primary(frame):
        return frame[(frame.stage == "main") & (frame.dgp == "sine")]

    fits, gpu = primary(read("fits")), primary(read("summary"))
    paired, contrasts = primary(read("paired")), primary(read("contrasts"))
    locked = fits.loc[fits.locked == 1, "gate_scale"].unique()
    if len(locked) != 1:
        raise ValueError("Expected one locked Smooth Step width")
    widths = set(gpu.loc[gpu.gate_type == "smooth_step", "gate_scale"])
    if widths != {1., 2., locked[0]} or set(paired.gate_scale) != widths:
        raise ValueError("Check the locked and prespecified comparisons")
    history, cpu = read("history"), read("archive_summary")
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in FONTS if f in available), None)
    if not font:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC")
    with plt.rc_context({"font.family": font, "pdf.fonttype": 42, "axes.unicode_minus": False}):
        matched(paired, contrasts, locked[0])
        compare(history[history.dgp == "sine"], cpu[cpu.dgp == "sine"], gpu, locked[0])


if __name__ == "__main__":
    main()
