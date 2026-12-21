"""Draw three paired comparisons from the per-seed results, with no model dependency."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "results/bnn/poly_input/fits.csv"
OUT = ROOT / "figures/bnn/poly_input"
FONTS = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "Noto Sans SC",
         "PingFang SC", "SimHei")
ENVS = {"sin_product": ("正弦交互", 2000, 20), "mixed": ("混合函数", 2000, 20),
        "product": ("普通乘积", 100, 20), "square": ("平方函数", 2000, 64)}
SEEDS = range(32001, 32020, 2)
SERIES = (("teacher", 0), ("plain", 1000), ("plain", 2000),
          ("assisted", 1000), ("assisted", 2000))
LABELS = ("直接 MFVB", "普通 1,000 步", "普通 2,000 步", "辅助 1,000 步", "辅助 2,000 步")
INK, MID, RULE, PAIR = "#172F41", "#496173", "#DBE4E8", "#A4B4BF"
TEACHER, PLAIN, ASSIST, HIDDEN = "#665591", "#B45414", "#00756B", "#355D93"
COLORS = (TEACHER, PLAIN, PLAIN, ASSIST, ASSIST)


def read(path):
    """All 5 x 10 arrays share a single method/budget and seed order, including failures."""
    frame = pd.read_csv(path)
    expected = pd.MultiIndex.from_tuples([(m, t, s) for m, t in SERIES for s in SEEDS],
                                         names=["method", "step", "seed"])
    data = {}
    for shape, (_, n, w) in ENVS.items():
        part = frame[(frame["shape"] == shape) & (frame.n == n) & (frame.width == w)]
        part = part.set_index(expected.names)
        if not part.index.is_unique or not expected.isin(part.index).all():
            raise ValueError(f"Duplicate or absent per-seed rows in {shape}")
        part = part.loc[expected]
        failed = part.failed.astype(bool)
        fields = ["population_r2", "active", "hidden_r2"]
        if shape == "sin_product":
            fields += ["g4_pair", "g6_pair"]
        if shape == "mixed":
            fields.append("mixed8")
        group = {}
        for field in fields:
            values = part[field].mask(failed).to_numpy(float)
            start = {"active": 1, "hidden_r2": 3}.get(field, 0) * len(SEEDS)
            if not np.isfinite(values[start:][~failed.to_numpy()[start:]]).all():
                raise ValueError(f"Missing {field} on successful fits in {shape}")
            group[field] = values.reshape(len(SERIES), len(SEEDS))
        data[shape] = group
    return data


def limits(values, minimum=.05, zero=False):
    finite = values[np.isfinite(values)]
    if zero or not finite.size:
        finite = np.r_[0., finite]
    lo, hi = finite.min(), finite.max()
    pad = max((hi-lo)*.085, (minimum-(hi-lo))/2)
    return lo-pad, hi+pad


def mean_text(a, digits=3, signed=False):
    valid = a[np.isfinite(a)]
    if not len(valid):
        return "—"
    value = round(float(valid.mean()), digits) or 0.
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    if len(valid) != len(SEEDS):
        text += f" ({len(valid)})"
    return text.replace("-", "−")


def save(fig, stem):
    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / (stem+".png"), dpi=260, facecolor="white")
    fig.savefig(OUT / (stem+".pdf"), metadata={"CreationDate": None}, facecolor="white")
    plt.close(fig)


def grid(ax, axis):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelcolor=MID, labelsize=10.3)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=RULE, lw=.75)
    if axis in ("y", "both") and ax.get_ylim()[0] < 0 < ax.get_ylim()[1]:
        ax.axhline(0, color=PAIR, lw=1., zorder=1)
    if axis == "x" and ax.get_xlim()[0] < 0 < ax.get_xlim()[1]:
        ax.axvline(0, color=PAIR, lw=1., zorder=1)


def header(fig, title, subtitle):
    fig.text(.035, .967, title, va="top", fontsize=19, weight="bold", color=INK)
    fig.text(.035, .913, subtitle, va="top", fontsize=11, color=MID)


def panels(title, subtitle, legend=False):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    fig.subplots_adjust(left=.088, right=.965, bottom=.155, top=.779 if legend else .824,
                        hspace=.62, wspace=.225)
    header(fig, title, subtitle)
    for letter, ax, (name, n, width) in zip("ABCD", axes.flat, ENVS.values()):
        ax.set_title(f"{letter}    {name}", loc="left", fontsize=13, weight="bold",
                     color=INK, pad=12)
        ax.set_title(f"训练样本 {n:,}   ·   每层 {width} 个节点", loc="right",
                     fontsize=10.5, color=MID, pad=12)
        ax.set_ylabel("总体信号 R²", fontsize=10.8, color=MID, labelpad=8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    return fig, axes.flat


def counts(data, start=0):
    n = sum(np.count_nonzero(~np.isfinite(d["population_r2"][start:])) for d in data.values())
    return f"共 {n} 条缺失评分，括号内为可用种子数。" if n else "每个环境含 10 个配对种子。"


def recovery(data):
    fig, axes = panels("持续多项式输入与总体函数恢复",
                       "普通网络只接收原始输入。辅助网络在两层隐藏层和输出层持续接收固定多项式分量。直接 MFVB 使用同一多项式教师。")
    # The horizontal offsets only separate seeds and never change the R² coordinate.
    x = np.arange(5)[:, None] + np.linspace(-.22, .22, len(SEEDS))
    for ax, d in zip(axes, data.values()):
        y = d["population_r2"]
        ax.set(xlim=(-.51, 4.51), ylim=limits(y))
        grid(ax, "y")
        ax.plot(x, y, color=PAIR, lw=.82, alpha=.63, zorder=2)
        ax.set_xticks(range(5), LABELS)
        for i, color in enumerate(COLORS):
            ax.scatter(x[i], y[i], s=19, color=color, edgecolor="white",
                       lw=.5, alpha=.85, zorder=3)
            if np.isfinite(y[i]).any():
                avg = np.nanmean(y[i])
                # Keep mean bars outside the swarm so coincident seeds are visible.
                ax.scatter([i-.32, i+.32], [avg]*2, marker="_", s=78, lw=2, color=INK, zorder=4)
            ax.text(i, -.145, mean_text(y[i], digits=4), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=11, weight="bold", color=color)
    fig.text(.035, .03, "每个点对应一个数据种子，灰线连接同一种子的五个结果。两侧深色短线和下方数字为均值。各图纵轴范围不同。"
             + counts(data), fontsize=10.4, color=MID)
    save(fig, "recovery")


def zoom(ax, x, y, bottom):
    # Small counts otherwise coincide on the common plain/assisted axes.
    pos = [.16, .145, .395, .33] if bottom else [.55, .57, .397, .29]
    inset = ax.inset_axes(pos)
    inset.set_facecolor("#F2F9F8")
    inset.set(xlim=limits(x, minimum=.012, zero=True), ylim=limits(y, minimum=.001))
    inset.tick_params(length=0, labelsize=8, labelcolor=MID, pad=3)
    for spine in inset.spines.values():
        spine.set_edgecolor("#BCDCD8")
    inset.xaxis.set_major_locator(MaxNLocator(nbins=4))
    inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
    inset.set_title("辅助网络局部放大", fontsize=9, color=ASSIST, loc="left", pad=4)
    inset.plot(x, y, color=ASSIST, lw=1, alpha=.62)
    inset.scatter(x[0], y[0], s=23, color="white", edgecolor=ASSIST, lw=1, zorder=3)
    inset.scatter(x[1], y[1], s=22, color=ASSIST, marker="D", edgecolor="white", lw=.45, zorder=4)


def sparsity(data):
    fig, axes = panels("函数恢复与隐藏节点稀疏性",
                       "每个点汇总同一检查点的 500 抽。向左表示开启节点减少，向上表示恢复改善。彩线连接同一种子、同一方法的两个训练时点。",
                       legend=True)
    keys = [Line2D([], [], color=c, lw=2.5, label=name)
            for c, name in ((PLAIN, "普通网络"), (ASSIST, "多项式辅助网络"))]
    keys.extend([Line2D([], [], marker="o", mfc="white", mec=INK, lw=0, label="1,000 步"),
                 Line2D([], [], marker="D", color=INK, lw=0, label="2,000 步"),
                 Line2D([], [], color=PAIR, ls="--", label="同一种子下两种网络的 2,000 步结果")])
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(.029, .874), ncol=5,
               frameon=False, labelcolor=INK, fontsize=10.6, columnspacing=2, handletextpad=.55)
    for ax, d, (_, n, width) in zip(axes, data.values(), ENVS.values()):
        x, y = d["active"], d["population_r2"]
        ax.set(xlim=limits(x[1:], minimum=.1), ylim=limits(y[1:]))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.set_xticks([v for v in ax.get_xticks() if 0 <= v <= 2*width and
                       ax.get_xlim()[0] <= v <= ax.get_xlim()[1]])
        ax.set_xlabel("两层后验平均开启节点数", fontsize=10.3, color=MID, labelpad=5)
        grid(ax, "both")
        ax.plot(x[[2, 4]], y[[2, 4]], color=PAIR, ls="--", lw=.82, alpha=.62, zorder=2)
        if n == 2000 and np.isfinite(x[3:]).any():
            zoom(ax, x[3:], y[3:], width == 64)
        for i, color, method, xpos in ((1, PLAIN, "普通", 0), (3, ASSIST, "辅助", .515)):
            ax.plot(x[i:i+2], y[i:i+2], color=color, alpha=.63, lw=1.2, zorder=3)
            ax.scatter(x[i], y[i], facecolor="white", edgecolor=color, marker="o", lw=1.15,
                       s=36, zorder=4)
            ax.scatter(x[i+1], y[i+1], color=color, edgecolor="white", marker="D", lw=.55,
                       s=34, zorder=5)
            dn = mean_text(x[i+1]-x[i], digits=3, signed=True)
            dr = mean_text(y[i+1]-y[i], digits=4, signed=True)
            ax.text(xpos, -.235, f"{method}    Δ节点 {dn}    ΔR² {dr}", transform=ax.transAxes,
                    color=color, fontsize=9.85, va="top")
    fig.text(.035, .03, "下方数字为 2,000 步减 1,000 步的配对差均值。各图横纵轴范围不同。"
             + counts(data, 1), color=MID, fontsize=10.4)
    save(fig, "sparsity")


def components(data):
    fig = plt.figure(figsize=(15, 10.5))
    header(fig, "困难非线性分量的恢复与输出层多项式直连",
           "上图只比较 2,000 个训练样本、每层 20 个节点的两个环境。浅色点为各个种子，菱形及右侧数字为均值。")
    sin = data["sin_product"]
    spans = limits(np.stack((sin["g4_pair"], sin["g6_pair"])), zero=True)
    parts = [("正弦交互   ·   四次净贡献", sin["g4_pair"]),
             ("正弦交互   ·   六次净贡献", sin["g6_pair"]),
             ("混合函数   ·   第八分量恢复", data["mixed"]["mixed8"])]
    for k, (title, values) in enumerate(parts):
        ax = fig.add_axes([.155+.288*k, .608, .17, .202])
        ax.set(xlim=spans if k < 2 else limits(values, zero=True), ylim=(4.55, -.55))
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=12)
        ax.set_yticks(range(5), LABELS if k == 0 else [""]*5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        grid(ax, "x")
        for i, color in enumerate(COLORS):
            v = values[i]
            ax.scatter(v, i+np.linspace(-.16, .16, len(SEEDS)), s=21, lw=0,
                       color=color, alpha=.38)
            if np.isfinite(v).any():
                ax.scatter(np.nanmean(v), i, marker="D", color=color, edgecolor="white",
                           s=54, lw=.8)
            ax.text(1.34, i, mean_text(v), ha="right", va="center",
                    transform=ax.get_yaxis_transform(), color=color, fontsize=10.7, weight="bold")
    fig.text(.035, .533, "四次和六次仅计真实变量对，净贡献除以总体信号方差 2.25。混合函数的第八分量为正弦交互，净贡献除以自身方差 2.25 / 8。",
             color=MID, fontsize=10.6)
    fig.text(.035, .465, "辅助网络保留或关闭输出层直连时的总体信号 R²", fontsize=14,
             color=INK, weight="bold")
    ax = fig.add_axes([.257, .115, .404, .289])
    # Compare the two readouts inside each seed before averaging.
    rows = []
    for (title, n, w), d in zip(ENVS.values(), data.values()):
        for i in (3, 4):
            label = f"{title}    {n:,} / {w}    {SERIES[i][1]:,} 步"
            rows.append((label, d["population_r2"][i], d["hidden_r2"][i]))
    endpoints = np.array([[np.nanmean(a) if np.isfinite(a).any() else np.nan
                           for a in (full, hidden)] for _, full, hidden in rows])
    ax.set(xlim=limits(endpoints, zero=True), ylim=(7.55, -.55))
    ax.set_yticks(range(8), [r[0] for r in rows])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    grid(ax, "x")
    for y in (1.5, 3.5, 5.5):
        ax.plot([-.53, 1.75], [y, y], transform=ax.get_yaxis_transform(),
                color=RULE, lw=.8, clip_on=False)
    for xpos, text, color in ((1.24, "完整", ASSIST), (1.49, "关闭直连", HIDDEN),
                             (1.74, "完整减关闭", INK)):
        ax.text(xpos, 1.03, text, ha="right", va="bottom", transform=ax.transAxes,
                color=color, fontsize=10.5, weight="bold")
    for i, (_, full, hidden) in enumerate(rows):
        a, b = endpoints[i]
        ax.plot([a, b], [i, i], lw=1.45, color=PAIR)
        ax.scatter(b, i, s=65, marker="o", edgecolor=HIDDEN, facecolor="white", lw=1.5, zorder=3)
        ax.scatter(a, i, s=35, marker="D", color=ASSIST, edgecolor="white", lw=.6, zorder=4)
        for xpos, value, color in ((1.24, mean_text(full, digits=4), ASSIST), (1.49, mean_text(hidden, digits=4), HIDDEN),
                                   (1.74, mean_text(full-hidden, digits=4, signed=True), INK)):
            ax.text(xpos, i, value, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    color=color, fontsize=10.7)
    fig.text(.035, .03, "行名中列出训练样本量 / 每层节点数。菱形为完整预测均值，空心圆为关闭直连后的均值。两次读出共用 500 抽，隐藏层保留多项式输入，未重训。"
             + counts(data), color=MID, fontsize=10.2)
    save(fig, "components")


def main():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in FONTS if f in available), None)
    if font is None:
        raise RuntimeError("A Chinese font is required, e.g. Noto Sans CJK SC")
    data = read(SOURCE)
    with plt.rc_context({"font.family": font, "pdf.fonttype": 42}):
        recovery(data)
        sparsity(data)
        components(data)


if __name__ == "__main__":
    main()
