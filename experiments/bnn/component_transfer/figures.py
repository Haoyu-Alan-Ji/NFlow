"""Render only formal results from three locally generated CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT/"results/bnn/component_transfer"
OUT = ROOT/"figures/bnn/component_transfer"
FONTS = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei")
INK, MID, LINE, PALE = "#182E40", "#486071", "#DAE3E9", "#F2F6F9"
SLATE, OCHRE, BLUE, TEAL = "#565471", "#B45B18", "#2F61A1", "#007269"
COLORS = (SLATE, OCHRE, BLUE, TEAL)
MARKS = ("s", "o", "^", "D")
METHODS = ("直接 MFVB 多项式", "普通 M50 网络全程放开末轮", "固定分量监督合并起点", "固定分量监督先保护末轮")
SHAPES = dict(linear="线性", square="平方", sine="加性正弦", product="乘积",
              sin_product="正弦交互", mixed="混合")
SIZES = (100, 2000)


def formal(name):
    table = pd.read_csv(SOURCE/(name+".csv"), low_memory=False)
    frame = table[table.study == "formal"].copy()
    if frame.empty:
        raise ValueError(f"No formal rows in {name}.csv")
    return frame


def save(fig, name):
    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT/(name+".png"), dpi=180, bbox_inches="tight", pad_inches=.20,
                facecolor="white")
    plt.close(fig)
    print(OUT/(name+".png"), flush=True)


def paired(frame, width, metric):
    """Match the shared teacher, same-width baseline and two snapshots by seed."""
    def column(method, w, field):
        return frame[(frame.method == method) & (frame.width == w)].set_index("seed")[field]
    series = (column("teacher", 0, metric), column("plain", width, metric),
              column("component_hold", width, "start_"+metric),
              column("component_hold", width, metric))
    return pd.concat(series, axis=1, keys=METHODS).sort_index()


def heading(fig, title, note):
    fig.text(.018, .975, title, va="top", fontsize=19, weight="bold", color=INK)
    fig.text(.018, .975-.46/fig.get_figheight(), note, va="top", fontsize=11, color=MID)


def denominators(values):
    low, high = int(np.min(values)), int(np.max(values))
    return f"每项 {high} 个种子" if low == high else f"各项有效种子数为 {low} 至 {high}，见原表"


def recovery(fits, widths):
    height = 2.36 + len(widths)*3.65
    fig, axes = plt.subplots(len(widths), 2, figsize=(16.3, height),
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=.068, right=.987, top=1-1.84/height, bottom=.94/height,
                        hspace=.37, wspace=.065)
    heading(fig, "从固定多项式分量到单个网络的总体信号恢复",
            "两个隐藏层等宽。结构起点经固定分量监督后合并，取第 0 步的实际随机网络。先保护路径在第 201 步放开全部参数，末轮均为第 1,000 步。")
    handles = [Line2D([], [], linestyle="none", marker=mark, ms=8, color=color, label=label)
               for mark, color, label in zip(MARKS, COLORS, METHODS)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.013, 1-1.04/height),
               ncol=4, frameon=False, labelcolor=INK, fontsize=11, handletextpad=.3, columnspacing=2.1)
    counts = []
    for row, w in enumerate(widths):
        for col, n in enumerate(SIZES):
            ax = axes[row, col]
            part = fits[fits.n == n]
            for i, shape in enumerate(SHAPES):
                if i % 2 == 0:
                    ax.axvspan(i-.5, i+.5, color=PALE, zorder=-3)
                a = paired(part[part["shape"] == shape], w, "population_r2")
                counts.extend(a.count())
                offset = np.linspace(-.045, .045, len(a))
                centers = i+np.array([-.30, -.10, .10, .30])
                # Only the two snapshots are stages of the same network.
                ax.plot(centers[2:, None]+offset, a.to_numpy()[:, 2:].T,
                        color="#96AAB7", alpha=.66, lw=.8, zorder=1)
                for x, color, marker, label in zip(centers, COLORS, MARKS, METHODS):
                    ax.scatter(x+offset, a[label], s=14, lw=0, color=color, alpha=.38, zorder=2)
                    ax.scatter(x, a[label].mean(), s=62, marker=marker, color=color,
                               edgecolor="white", lw=.85, zorder=3)
            ax.set_title(f"训练 {n:,} 行    ·    每层 {w} 个节点", loc="left",
                         color=INK, fontsize=12, weight="bold", pad=9)
            ax.set_xlim(-.5, len(SHAPES)-.5)
            ax.set_xticks(range(len(SHAPES)), list(SHAPES.values()))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=LINE, lw=.65)
            ax.axhline(0, color="#889BA9", lw=.9, zorder=0)
            ax.tick_params(length=0, pad=6, labelcolor=MID, labelsize=10)
            ax.spines[:].set_visible(False)
            if col == 0:
                ax.set_ylabel("总体信号 R²", color=MID, fontsize=11)
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    fig.text(.018, .11/height, "大符号为均值，浅色点为各数据种子。灰线连接同一种子下的合并起点和先保护末轮。"
             + denominators(counts)+"，含纯截距回退。", fontsize=10, color=MID)
    save(fig, "recovery")


def component_cells(fits, parts, widths, n):
    """Keep degree gains relative to F and mixed component gains relative to F/8."""
    def line(frame, metric):
        by_width = [paired(frame, w, metric) for w in widths]
        return pd.concat([by_width[0]]+[b.iloc[:, 1:] for b in by_width[1:]], axis=1)
    sin = fits[(fits.n == n) & (fits["shape"] == "sin_product")]
    records = [line(sin, k) for k in ("g2_pair", "g4_pair", "g6_pair", "g_true_ge7_pair")]
    mixed = parts[(parts.n == n) & (parts["shape"] == "mixed")]
    for j in range(1, 9):
        records.append(line(mixed[mixed.component == j], "normalized_gain"))
    return np.stack([a.mean() for a in records]), np.stack([a.count() for a in records])


def components(fits, parts, widths):
    nc = 1+3*len(widths)
    fig, axes = plt.subplots(1, 2, figsize=(16.3 if nc == 7 else 13.6, 9.8))
    fig.subplots_adjust(left=.112, right=.987, top=.835, bottom=.105, wspace=.265 if nc == 7 else .33)
    heading(fig, "正弦交互的分阶传递与混合函数的八个真实分量",
            "各格为跨种子的净贡献均值。普通网络从 M50 开始，固定分量监督从结构起点预拟合并合并，随后先保护再联合更新。")
    colors = LinearSegmentedColormap.from_list("net", ["#AD4823", "#F6F8F9", "#006C64"])
    labels = ["二阶", "四阶", "六阶", "七至十阶", "线性 1", "线性 2", "平方 3",
              "平方 4", "加性正弦 5", "加性正弦 6", "乘积 7", "正弦交互 8"]
    ticks = np.r_[np.arange(4)+1.5, np.arange(8)+6.65]
    counts = []
    for ax, n in zip(axes, SIZES):
        cells, valid = component_cells(fits, parts, widths, n)
        counts.extend(valid.ravel())
        ax.set(xlim=(0, nc), ylim=(14.2, -1.9))
        ax.set_title(f"训练 {n:,} 行", color=INK, fontsize=13, weight="bold", loc="left", pad=9)
        ax.set_yticks(ticks, labels, color=INK, fontsize=10.5)
        ax.set_xticks([])
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.text(.5, -1.38, "直接估计", ha="center", va="center", color=INK, fontsize=10)
        for i, w in enumerate(widths):
            left = 1+3*i
            ax.text(left+1.5, -1.38, f"每层 {w} 个节点", ha="center", va="center",
                    color=INK, fontsize=10.5, weight="bold")
            ax.plot([left+.06, left+2.94], [-.99]*2, color=LINE, lw=1.3)
        names = ["MFVB 多项式"]+["普通末轮", "合并起点", "保护末轮"]*len(widths)
        for col, label in enumerate(names):
            ax.text(col+.5, -.5, label, va="center", ha="center",
                    fontsize=10, color=SLATE if col == 0 else COLORS[(col-1)%3+1])
        for pos, text in ((.52, "正弦交互    ·    真配对净贡献占总体信号方差的比例"),
                          (5.60, "混合函数    ·    净贡献占各自分量方差的比例")):
            ax.text(0, pos, text, va="center", color=INK, fontsize=10.5, weight="bold")
        for (i, j), v in np.ndenumerate(cells):
            scale = .5 if i < 4 else 1.
            face = colors(Normalize(-scale, scale, clip=True)(v)) if np.isfinite(v) else LINE
            y = ticks[i]
            ax.add_patch(plt.Rectangle((j+.016, y-.476), .968, .952, color=face, lw=0))
            digits = 3 if i < 4 else 2
            rounded = round(float(v), digits) or 0.
            txt = "—" if not np.isfinite(v) else f"{rounded:.{digits}f}"
            ax.text(j+.5, y, txt, color="white" if abs(v) > .62*scale else INK,
                    ha="center", va="center", fontsize=10.1)
        for j in range(1, nc, 3):
            ax.vlines([j,j], [1., 6.15], [5., 14.15], colors="white", lw=3)
    fig.text(.018, .059, "青色为正，橙色为负。上部按总体方差 2.25 归一，色阶止于 ±0.5。"
             "下部按各分量方差 2.25/8 归一，色阶止于 ±1，1 表示完整恢复。", color=MID, fontsize=10)
    fig.text(.018, .021, "混合函数只累计对应主效应或真配对十阶以内的项。截距、错误配对和未覆盖误差另计。"
             + denominators(counts)+"。", color=MID, fontsize=10)
    save(fig, "components")


def width(contrasts, widths):
    columns = [(20, "component_hold-plain", "每层 20 个节点", "先保护末轮减普通网络", TEAL)]
    if 64 in widths:
        columns.extend([
            (64, "component_hold-plain", "每层 64 个节点", "先保护末轮减普通网络", TEAL),
            (64, "plain_w64-plain_w20", "普通网络扩宽", "64 节点减 20 节点", OCHRE),
            (64, "component_hold_w64-component_hold_w20", "先保护网络扩宽", "64 节点减 20 节点", BLUE),
            (64, "component_hold_w64-plain_w64-component_hold_w20+plain_w20",
             "同宽差的变化", "第二列减第一列", SLATE),
        ])
        title = "同宽方法差异与增加隐藏层宽度的收益"
        detail = "先保护网络用结构起点与固定分量监督。普通网络从 M50 开始，全程放开。最后一列衡量先保护网络比普通网络多获得多少扩宽收益。"
    else:
        columns.extend([
            (20, "component_hold-total_hold", "同样先保护", "固定分量减逐抽总函数", BLUE),
            (20, "component_hold-component", "同样固定分量监督", "先保护减立即放开", SLATE),
        ])
        title = "每层 20 个节点时的同宽差异与保护收益"
        detail = "普通网络从 M50 开始，全程放开。两种监督共享结构起点，第一列的先保护末轮使用固定分量监督。"
    ncols = len(columns)
    fig, axes = plt.subplots(1, ncols, figsize=(17.0 if ncols == 5 else 13.8, 9.0), sharey=True)
    fig.subplots_adjust(left=.128, right=.948, top=.76, bottom=.158, wspace=.48)
    heading(fig, title, detail)
    grid = [(s, n) for n in SIZES for s in (*SHAPES, "all")]+[("all", 0)]
    labels = dict(SHAPES, all="六形状平均")
    names = [f"{n:,}    {labels[s]}" if n else "十二条件平均" for s, n in grid]
    data = contrasts[contrasts["sample"] == "all"].set_index(["width", "contrast", "shape", "n"])
    fields = ["population_r2_mean", "population_r2_lo", "population_r2_hi", "n_seeds"]
    arrays = [data.loc[[(w, key, s, n) for s, n in grid], fields].to_numpy(float)
              for w, key, *_ in columns]
    limit = max(.05, np.nanmax(np.abs(np.stack(arrays)[:, :, :3]))*1.06)
    for ax, (_, _, label, sign, color), rows in zip(axes, columns, arrays):
        ax.set(xlim=(-limit, limit), ylim=(len(grid)-.5, -.5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True, steps=[1, 2, 2.5, 5, 10]))
        ax.spines[:].set_visible(False)
        ax.tick_params(labelcolor=MID, length=0, pad=7, labelsize=10)
        ax.set_title(label, color=color, fontsize=12, weight="bold", pad=31)
        ax.text(.5, 1.022, sign, transform=ax.transAxes, ha="center", va="bottom",
                color=MID, fontsize=10.3)
        ax.axvline(0., color="#657988", lw=1)
        for i, (mean, lo, hi, _) in enumerate(rows):
            pooled = grid[i][0] == "all"
            if pooled or i % 2 == 0:
                ax.axhspan(i-.48, i+.48, xmin=0, xmax=1.28, clip_on=False, zorder=-1,
                           color="#E0EBF0" if pooled else PALE, lw=0)
            if np.isfinite(mean):
                ax.hlines(i, lo, hi, color=color, linewidth=1.8)
                ax.scatter(mean, i, marker="D" if pooled else "o", color=color,
                           edgecolor="white", lw=.75, s=46, zorder=3)
            txt = f"{mean:+.2f}" if abs(mean) >= .005 else "0.00"
            ax.text(1.246, i, txt if np.isfinite(mean) else "—", transform=ax.get_yaxis_transform(),
                    color=INK if pooled else MID, weight="bold" if pooled else "normal",
                    ha="right", va="center", fontsize=9.1)
    axes[0].set_yticks(range(len(names)), names)
    for i, label in enumerate(axes[0].get_yticklabels()):
        if grid[i][0] == "all":
            label.set_weight("bold")
            label.set_color(INK)
    counts = np.stack(arrays)[:, :, 3]
    fig.text(.018, .066, "第 1,000 步总体信号 R² 的配对差。点与右侧数字为均值，横线为按数据种子整组重采样 10,000 次的 95% 百分位区间。",
             fontsize=10.3, color=MID)
    fig.text(.018, .025, "行首为训练样本量。菱形先在每个种子内对相应条件等权平均，再跨种子汇总。"
             + denominators(counts)+"，含纯截距回退。", fontsize=10.3, color=MID)
    save(fig, "width")


def main():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in FONTS if f in available), None)
    if font is None:
        raise RuntimeError("A Chinese font is required, e.g. Noto Sans CJK SC")
    fits, parts, contrasts = map(formal, ("fits", "components", "contrasts"))
    widths = sorted(set(fits.width)-{0})
    if widths not in ([20], [20, 64]):
        raise ValueError(f"Unexpected widths {widths}")
    counts = fits.groupby(["shape", "n", "width", "method"]).seed.nunique()
    for shape in SHAPES:
        for n in SIZES:
            for w in (0, *widths):
                for m in (("teacher",) if not w else ("plain", "component_hold")):
                    if counts.get((shape, n, w, m), 0) != 10:
                        raise ValueError(f"Incomplete formal data: {shape}, {n}, {w}, {m}")
    with plt.rc_context({"font.family": font, "axes.unicode_minus": False}):
        recovery(fits, widths)
        components(fits, parts, widths)
        width(contrasts, widths)


if __name__ == "__main__":
    main()
