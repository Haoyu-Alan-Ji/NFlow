"""Rebuild four figures using only the three archived CSV tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT/"results/bnn/hidden_layers"
FIGURES = ROOT/"figures/bnn/hidden_layers"
SHAPES = dict(linear="线性加性", square="平方加性", sine="正弦加性",
              product="乘积交互", sin_product="正弦交互")
SEEDS = (811, 812, 813)
FOCUS = [("linear", seed) for seed in SEEDS] + [("sin_product", 811)]
INTERVENTIONS = ["Open1", "Open2", "Open12", "Hold40", "Cap40"]
INK, LIGHT, GREY = "#172D42", "#DBE4EB", "#52687D"
TEAL, ORANGE, BLUE = "#087D74", "#BD5229", "#3C5EA5"


def style():
    fonts = {f.name for f in fontManager.ttflist}
    preferred = ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei"]
    font = next((f for f in preferred if f in fonts), "DejaVu Sans")
    plt.rcParams.update({"font.family": [font, "DejaVu Sans"], "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "axes.axisbelow": True,
                         "xtick.major.size": 0, "ytick.major.size": 0})


def title(fig, headline, caption):
    fig.text(.055, .974, headline, va="top", fontsize=19, weight="bold")
    fig.text(.055, .936, caption, va="top", fontsize=11, color=GREY)


def case_title(ax, case):
    shape, seed = case
    ax.set_title(f"{SHAPES[shape]}   {seed}", fontsize=12, weight="bold", pad=12)


def label(ax, text, x=-.21):
    ax.text(x, .5, text, transform=ax.transAxes, ha="right", va="center",
            weight="bold", fontsize=11, linespacing=1.6)


def case_rows(frame, case):
    shape, seed = case
    return frame[(frame["shape"] == shape) & (frame.seed == seed)]


def read_frames():
    traj = pd.read_csv(RESULTS/"trajectory.csv")
    if traj.applied.dtype != bool:
        traj["applied"] = traj.applied.astype(str).str.lower().map(
            {"false": False, "true": True, "0": False, "1": True})
        if traj.applied.isna().any():
            raise ValueError("Unrecognized intervention indicator")
    nodes = pd.read_csv(RESULTS/"node_effects.csv")
    pairs = pd.read_csv(RESULTS/"paired.csv")
    return traj, nodes, pairs


def paired(pairs):
    """Each row holds three distinct data seeds and the paired median."""
    methods = ["P90", "P99", "M50", "P95A", "P95B", "Layer", "Node", "SmallW",
               *INTERVENTIONS, "N2000"]
    labels = [*methods, "P95B − P95A"]
    rows = [(m, "D") for m in methods] + [("P95B", "P95A")]
    y = np.arange(len(rows), dtype=float)
    for k in (5, 7, 8, 13, 14):
        y[k:] += .30
    indexed = pairs.set_index(["shape", "branch", "reference", "seed"])
    fig, axes = plt.subplots(2, 5, figsize=(15, 13))
    fig.subplots_adjust(left=.126, right=.983, bottom=.063, top=.837, wspace=.09, hspace=.275)
    title(fig, "末轮配对差    同一数据上更换一个条件",
          "前 14 行为各分支减 D，最后一行为 P95B 减 P95A。横线连接三次重复的范围，黑色竖线标记配对差中位数。")
    marks = [(TEAL, "o"), (ORANGE, "^"), (BLUE, "s")]
    handles = [Line2D([], [], ls="", color=c, marker=m, markersize=6, label=str(seed))
               for seed, (c, m) in zip(SEEDS, marks)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.98, .978), frameon=False,
               ncol=3, columnspacing=1.0, handletextpad=.3)
    extreme = np.abs(pairs.delta_r2).max()
    scaled = extreme > 1.35
    for i, (metric, caption) in enumerate([
            ("delta_r2", "测试信号 R² 差    正值代表预测改善"),
            ("delta_no_path", "无完整路径比例差    负值代表断路减少")]):
        if i == 0 and scaled:
            caption += "    ·    反双曲正弦刻度，保留极端负分"
        fig.text(.055, (.88, .448)[i], caption, color=INK, size=13, weight="bold")
        for j, shape in enumerate(SHAPES):
            ax = axes[i, j]
            ax.set_title(SHAPES[shape], pad=8, weight="bold", fontsize=11)
            ax.set_ylim(y[-1]+.69, -.65)
            ax.set_yticks(y, labels if j == 0 else [])
            ax.tick_params(axis="x", labelsize=9)
            for k in (5, 7, 8, 13, 14):
                ax.axhline((y[k-1]+y[k])/2, color=LIGHT, lw=.8)
            if i == 0 and scaled:
                ax.set_xscale("asinh", linear_width=.45)
                ticks = [t for t in (-1000, -100, -10, -3, -1, 0, 1, 3, 10, 100, 1000)
                         if min(-1, pairs.delta_r2.min()) <= t <= max(1, pairs.delta_r2.max())]
                ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
                ax.minorticks_off()
                ax.set_xlim(1.21*min(-1, pairs.delta_r2.min()), 1.21*max(1, pairs.delta_r2.max()))
            else:
                lim = max(1, extreme) if i == 0 else 1
                ax.set_xticks([-1, -.5, 0, .5, 1], ["−1", "−.5", "0", ".5", "1"])
                ax.set_xlim(-lim-.12, lim+.12)
            ax.grid(axis="x", color="#E8EEF2", linewidth=.7)
            ax.axvline(0, lw=1.1, color="#A4B3C1")
            values = np.array([[indexed.at[(shape, method, ref, s), metric] for s in SEEDS]
                               for method, ref in rows])
            ax.hlines(y, values.min(1), values.max(1), lw=1.7, color="#ADBBC6")
            for k, (c, marker) in enumerate(marks):
                ax.scatter(values[:, k], y+.245*(k-1), marker=marker, s=20, c=c, lw=.35,
                           edgecolor="white", zorder=3)
            ax.scatter(np.median(values, axis=1), y, marker="|", s=94, c="#101A25", lw=1.4, zorder=4)
    fig.text(.055, .016, "所有点均使用第 1,000 步的自然门。三个种子重复用于各个函数。", fontsize=10, color=GREY)
    return fig


def axes_limits(row, low, high, ticks, scale=None):
    for ax in row:
        if scale:
            ax.set_yscale("asinh", linear_width=scale)
            ax.minorticks_off()
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_ylim(low, high)


def variable_limits(row, values, scale, positive=False):
    """Display small changes around zero on the same axis as large excursions."""
    values = np.asarray(values)
    vmin, vmax = np.nanmin(values), np.nanmax(values)
    ticks = [0]
    for sign, bound in [(-1, -vmin), (1, vmax)]:
        if bound <= 0:
            continue
        x = scale
        while x <= bound * 1.2:
            ticks.append(sign*x)
            x *= 10
    if positive:
        vmin = 0
    else:
        vmin = min(-scale, vmin)
    vmax = max(scale, vmax)
    width = np.arcsinh(vmax/scale)-np.arcsinh(vmin/scale)
    lo = scale*np.sinh(np.arcsinh(vmin/scale)-.055*width)
    hi = scale*np.sinh(np.arcsinh(vmax/scale)+.055*width)
    # Keep labels separated even when the domain spans both signs and many decades.
    kept = [0]
    for tick in sorted(ticks[1:], key=abs):
        if all(abs(np.arcsinh(tick/scale)-np.arcsinh(t/scale)) >= .118*width for t in kept):
            kept.append(tick)
    axes_limits(row, lo, hi, sorted(kept), scale=scale)


def time_axes(axes, ticks, span):
    for i, row in enumerate(axes):
        for j, ax in enumerate(row):
            ax.set_xlim(*span)
            ax.set_xticks(ticks)
            ax.tick_params(labelsize=8.7, labelbottom=i == len(axes)-1, labelleft=j == 0)
            ax.grid(axis="y", color=LIGHT, linewidth=.7)
            if i == 0:
                case_title(ax, FOCUS[j])
            if i == len(axes)-1:
                ax.set_xlabel("完成更新数", fontsize=10)


def early(traj):
    base = traj[(traj.branch == "D") & (traj.step <= 150) & ~traj.applied]
    series = [
        ("全关概率", ("no_hidden1", "no_hidden2", "no_path"), ("第一层", "第二层", "无完整路径")),
        ("门前 ReLU\n跨行标准差", ("hidden_h_sd_1", "hidden_h_sd_2"), ("第一层", "第二层")),
        ("门后 ReLU\n跨行标准差", ("hidden_gh_sd_1", "hidden_gh_sd_2"), ("第一层", "第二层")),
        ("预测变化", ("train_pred_sd", "sqrt_v"), ("均值跨行 SD", "抽样波动 √V")),
        ("平均预测相关", ("train_corr_y", "train_corr_signal"), ("与带噪响应", "与真信号")),
        ("信号 R²", ("train_signal_r2", "r2"), ("原训练集", "测试集"))]
    fig, axes = plt.subplots(len(series), len(FOCUS), figsize=(14, 14.7))
    fig.subplots_adjust(left=.145, right=.975, bottom=.073, top=.87, hspace=.2, wspace=.12)
    title(fig, "默认起点    在前 150 步跟踪隐藏层与预测变化",
          "灰色区间对应第 40 到 120 步，D 本身未受干预。除测试分数外，跨行计算均使用同一组 100 行训练输入。")
    time_axes(axes, [0, 40, 80, 120, 150], (0, 150))
    for i, (name, keys, colorspec) in enumerate(series):
        values = []
        for j, case in enumerate(FOCUS):
            ax = axes[i, j]
            ax.axvspan(40, 120, facecolor="#F0F4F7", zorder=-2)
            d = case_rows(base, case).sort_values("step")
            for key, color, ls in zip(keys, (TEAL, ORANGE, INK), ("-", "--", ":")):
                v = np.sqrt(d.V) if key == "sqrt_v" else d[key]
                ax.plot(d.step, v, color=color, lw=1.85, ls=ls)
                values.extend(v)
            if i >= 4:
                ax.axhline(0, color=GREY, lw=.8)
        if i == 0:
            axes_limits(axes[i], -.04, 1.04, [0, .5, 1])
        elif i == 4:
            axes_limits(axes[i], -1.05, 1.05, [-1, -.5, 0, .5, 1])
        else:
            variable_limits(axes[i], values, .01 if i < 4 else .1, positive=i < 4)
        ax = axes[i, 0]
        ax.text(-.215, .74, name, transform=ax.transAxes, ha="right", va="center", weight="bold",
                fontsize=10.5)
        for k, (word, color) in enumerate(zip(colorspec, (TEAL, ORANGE, INK))):
            ax.text(-.215, .43-.17*k, word, color=color, transform=ax.transAxes, ha="right",
                    va="center", fontsize=9.6)
    fig.text(.055, .015, "门前、门后均先逐抽样逐节点计算跨行标准差，再取平均。标准差与 R² 采用反双曲正弦刻度，√V 为固定输入处的均方根抽样波动。",
             fontsize=10, color=GREY)
    return fig


def nodes(effects):
    d = effects[(effects.branch == "D") & (effects.step <= 120)]
    fig, axes = plt.subplots(4, 4, figsize=(14.5, 11.3))
    fig.subplots_adjust(left=.14, right=.972, bottom=.097, top=.825, wspace=.12, hspace=.25)
    title(fig, "关门前后    逐个移除隐藏节点，比较预测收益和方差代价",
          "移除节点只改变它的出边门。比较两侧使用相同的 500 次抽样、原 100 行带噪训练响应。净收益 N = G − C，大于零表示保留节点更有利。")
    handles = [Line2D([], [], lw=2, ls=ls, color=c, label=t)
               for t, c, ls in [("G  平均预测收益", TEAL, "-"), ("C  方差代价", ORANGE, "--"),
                                ("N  净收益", INK, "-")]]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.046, .909), ncol=3, frameon=False)
    time_axes(axes, [20, 40, 60, 80, 100, 120], (18, 122))
    for layer in (1, 2):
        idx = 2*(layer-1)
        a, b = axes[idx:idx+2]
        summary, net = [], []
        for j, case in enumerate(FOCUS):
            records = case_rows(d[d.layer == layer], case)
            for key, color, ls in (("G", TEAL, "-"), ("C", ORANGE, "--"), ("N", INK, "-")):
                mat = records.pivot(index="step", columns="node", values=key)
                t = mat.index.to_numpy()
                q = mat.quantile([.25, .5, .75], axis=1).values
                if key == "N":
                    b[j].plot(t, mat.values, lw=.9, alpha=.48, color=BLUE)
                    b[j].plot(t, q[1], color=INK, lw=2.2, marker="o", ms=3)
                    net.extend(mat.values.ravel())
                else:
                    a[j].fill_between(t, q[0], q[2], color=color, alpha=.13, lw=0)
                    a[j].plot(t, q[1], color=color, lw=2.0, ls=ls, marker="o", ms=3)
                    summary.extend(q.ravel())
            for ax in (a[j], b[j]):
                ax.axhline(0, color=GREY, lw=.85)
        label(a[0], f"隐藏层 {layer}\n收益与代价")
        label(b[0], f"隐藏层 {layer}\n逐节点净收益")
        variable_limits(a, summary, .0001)
        variable_limits(b, net, .0001)
    fig.text(.055, .019, "粗线为 20 个节点的中位数，色带为四分位区间，细线为单条轨迹内同一节点的净收益。纵轴为反双曲正弦刻度。贡献不可相加。",
             fontsize=10, color=GREY)
    return fig


def release(traj):
    """Show both sides of each switch without treating paired reads as updates."""
    points = [(40, False), (40, True), (120, True), (120, False), (121, False), (1000, False)]
    labels = ["40\n自然", "40\n施加", "120\n干预", "120\n解除", "121\n自然", "1000\n自然"]
    methods = ["D", *INTERVENTIONS]
    subset = traj[traj.branch.isin(methods) & traj.step.isin([s for s, _ in points])]
    fig, axes = plt.subplots(4, 2, figsize=(13.8, 13))
    fig.subplots_adjust(left=.15, right=.973, top=.837, bottom=.083, wspace=.206, hspace=.38)
    title(fig, "短时干预    切换读出和恢复自然训练后的表现",
          "第 40 步施加干预和第 120 步解除干预时均未更新参数。第 121 步是恢复自然训练后的首次更新。D 仅列自然读出。")
    for j, (key, heading) in enumerate([("r2", "测试信号 R²"), ("no_path", "无完整路径比例")]):
        masked = [subset[(subset["shape"] == shape) & (subset.seed == seed)][key] for shape, seed in FOCUS]
        if key == "r2":
            limit = max(1., np.nanmax(np.abs(pd.concat(masked))))
            norm = colors.AsinhNorm(linear_width=.3, vmin=-limit, vmax=limit)
            cmap = colors.LinearSegmentedColormap.from_list("r2", ["#B3422E", "#FAFAF7", "#046C68"])
        else:
            norm = colors.Normalize(0, 1)
            cmap = colors.LinearSegmentedColormap.from_list("disconnect", ["#EFF5FA", "#224677"])
        fig.text(.335+.45*j, .873, heading, ha="center", weight="bold", size=13)
        for i, case in enumerate(FOCUS):
            ax = axes[i, j]
            frame = case_rows(subset, case).set_index(["branch", "step", "applied"])
            values = np.full((len(methods), len(points)), np.nan)
            for r, method in enumerate(methods):
                for c, (step, applied) in enumerate(points):
                    if method != "D" or not applied:
                        values[r, c] = frame.at[(method, step, applied), key]
            ax.imshow(values, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
            ax.set_xticks(range(len(labels)), labels, fontsize=9.3, linespacing=1.2)
            ax.xaxis.tick_top()
            ax.set_yticks(range(len(methods)), methods, fontsize=10)
            for x in (1.5, 3.5, 4.5):
                ax.axvline(x, color="white", lw=2.8)
            ax.axhline(.5, color="white", lw=2.8)
            if j == 0:
                label(ax, SHAPES[case[0]]+"\n"+str(case[1]), -.155)
            for (row, col), value in np.ndenumerate(values):
                text = f"{value:.3f}".replace("-", "−") if np.isfinite(value) else "—"
                rgb = cmap(norm(value))[:3]
                dark = np.dot(rgb, [.299, .587, .114]) < .52
                color = GREY if not np.isfinite(value) else ("white" if dark else INK)
                ax.text(col, row, text, ha="center", va="center", color=color, fontsize=9.8)
    fig.text(.055, .019, "R² 以青色表示正值、橙色表示负值，颜色按反双曲正弦映射。右侧蓝色越深，断路越多。各格保留三位小数。", size=10, color=GREY)
    return fig


def main():
    style()
    traj, effects, pairs = read_frames()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for plot, frame in [(paired, pairs), (early, traj), (nodes, effects), (release, traj)]:
        fig = plot(frame)
        target = FIGURES/(plot.__name__+".png")
        tmp = target.with_suffix(".tmp")
        fig.savefig(tmp, dpi=165, format="png", facecolor="white")
        plt.close(fig)
        tmp.replace(target)
        print(target.relative_to(ROOT))


if __name__ == "__main__":
    main()
