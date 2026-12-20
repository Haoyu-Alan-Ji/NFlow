"""Redraw the recovery figures from the published CSV files alone."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import to_rgb
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/bnn/recovery"
FIGURES = ROOT / "figures/bnn/recovery"
INK, GREY, LINE = "#152D43", "#4E667D", "#D9E3ED"
JADE, RED, BLUE = "#00796E", "#C04819", "#475DAB"
SHAPES = dict(linear="线性加性", sine="正弦加性", square="平方加性",
              product="乘积交互", sin_product="正弦交互")
SEEDS = (811, 812, 813)
MARKS = ((JADE, "o"), (RED, "^"), (BLUE, "s"))
SIZES = (100, 2000)
METHODS = {
    "D": "D", "M50": "M50", "P90": "P90",
    "M50_Global": "M50 + Global", "M50_Gate": "M50 + Gate",
    "M50_Scale": "M50 + Scale", "M50_Both": "M50 + Both",
    "M50_Gradual": "M50 + Gradual", "D_Gradual": "D + Gradual",
    "D_Unit": "D + Unit", "D_CP": "D + CP",
    "M50_Unit": "M50 + Unit", "M50_CP": "M50 + CP",
    "M50_Gradual_Unit": "M50 + Gradual + Unit", "M50_Gradual_CP": "M50 + Gradual + CP",
}
STEPS = [*range(0, 121, 5), 121, *range(125, 151, 5), 1000]
DYNAMIC = ("D", "M50", "M50_Gradual", "M50_Unit", "M50_CP")
TARGETS = [
    ("linear", "g1", "线性加性", "一阶"),
    ("sine", "g1", "正弦加性", "一阶"),
    ("sine", "g_ge3", "正弦加性", "三至十阶"),
    ("square", "g2", "平方加性", "二阶主效应"),
    ("product", "g2_pair", "乘积交互", "二阶交互"),
    ("sin_product", "g4_pair", "正弦交互", "四阶交互"),
]


def style():
    fonts = {f.name for f in fontManager.ttflist}
    preferred = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei", "PingFang SC")
    font = next((f for f in preferred if f in fonts), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 10, "text.color": INK,
        "axes.titlecolor": INK, "axes.labelcolor": INK, "axes.axisbelow": True,
        "xtick.color": GREY, "ytick.color": GREY, "xtick.major.size": 0,
        "ytick.major.size": 0, **{"axes.spines."+s: False for s in ("left","right","top","bottom")}
    })


def header(fig, headline, subtitle, handles=()):
    h = fig.get_figheight()
    fig.text(.038, 1-.23/h, headline, fontsize=18, weight="bold", va="top")
    fig.text(.038, 1-.72/h, subtitle, fontsize=10.8, color=GREY, va="top")
    if handles:
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.973, 1-.19/h),
                   frameon=False, ncol=len(handles), columnspacing=1.5, handletextpad=.5)


def note(fig, text):
    fig.text(.038, .20/fig.get_figheight(), text, fontsize=10, color=GREY)


def seed_key():
    return [Line2D([], [], marker=m, ls="", color=c, markersize=6, label=str(s))
            for s, (c, m) in zip(SEEDS, MARKS)]


def read(name):
    frame = pd.read_csv(RESULTS/(name+".csv"))
    if "cf" in frame:
        if frame.cf.dtype != bool:
            frame["cf"] = frame.cf.astype(str).str.lower().map(
                {"true": True, "false": False, "0": False, "1": True})
        if frame.cf.isna().any():
            raise ValueError("Unrecognized counterfactual column")
    return frame


def truth():
    data = read("projection_truth").set_index(["study","shape","d"]).sort_index()
    shapes = dict(linear="x", square="x²", cubic="x³", poly="x³ − 3x", relu="ReLU(x)",
                  sine="sin(x)", cosine="cos(x)", product="xz",
                  sin_product="sin(xz)", cos_product="cos(xz)")
    fig, ax = plt.subplots(figsize=(14.4, 8.2))
    fig.subplots_adjust(left=.046, right=.97, top=.837, bottom=.113)
    header(fig, "真函数的方差由哪些阶数解释", "标准化 Legendre 投影占信号方差的百分比。"
           "每行对应一个分量形状，cos(xz) 分列主效应与交互。")
    ax.set(xlim=(-3.6, 11.6), ylim=(11.5, -1.))
    ax.axis("off")
    for j, label in enumerate(["分量", "成分", *[f"{i} 阶" for i in range(1, 11)], "十阶以上"]):
        x = [-2.5, -1., *np.arange(.5, 10.), 10.9][j]
        ax.text(x, -.52, label, ha="center", va="center", weight="bold", color=GREY)
    y = 0
    for key, label in shapes.items():
        frame = data.loc["A1", key, :]
        shared = key in data.loc["A2"].index.get_level_values("shape")
        if shared:
            other = data.loc["A2", key, :]
            np.testing.assert_allclose(frame[["main","interaction"]], other[["main","interaction"]],
                                       rtol=0., atol=1e-10)
        size = 2 if key == "cos_product" else 1
        ax.text(-2.5, y+size/2, label + (" *" if shared else ""), ha="center",
                va="center", size=12, weight="bold")
        rest = max(0., 100*frame.iloc[-1].residual)
        ax.text(10.9, y+size/2, f"{rest:.3f}" if rest >= .0005 else "<0.001",
                ha="center", va="center", size=10.7, color=GREY)
        for col, text, hue in [("main", "主效应", JADE), ("interaction", "交互", RED)]:
            if frame[col].sum() < 1e-12:
                continue
            ax.text(-1., y+.5, text, ha="center", va="center", color=hue, weight="bold")
            for j, val in enumerate(frame[col]):
                t = min(1., max(0., val))**.4
                rgb = t*np.array(to_rgb(hue)) + (1-t)*np.array(to_rgb("#F0F4F7"))
                ax.add_patch(Rectangle((j+.02, y+.04), .96, .92, fc=rgb, ec="none"))
                if val >= .00005:
                    ax.text(j+.5, y+.5, f"{100*val:.2f}", ha="center", va="center",
                            size=11, color="white" if t > .7 else INK, weight="bold")
            y += 1
    note(fig, "* 同时覆盖单分量 A1 和多分量 A2，两者同形状的逐阶份额一致。"
         "浅色空格表示该项小于 0.005%。最右列合计该函数全部十阶以上成分。")
    return fig


def limits(values, key):
    """A common vertical range per row, including any large negative R²."""
    values = np.asarray(values)
    low, high = np.nanmin(values), np.nanmax(values)
    if key == "no_path":
        return (-.05, 1.05), [0, .5, 1], None
    if key == "corr_signal" or (key == "r2" and low >= -1):
        return (-1.05, 1.05), [-1, 0, 1], None
    if key == "r2":
        high = 1.
    width = {"S": .1, "layer_w_sd_3": .1, "B": 1., "r2": .2}.get(key, .05)
    a = np.arcsinh(min(0., low)/width)
    b = np.arcsinh(max(width, high)/width)
    step = .18 * (b-a)
    kept = [0.]
    for t in (1., .1, .01, 10., 100., 1000., 10000., 1e5, 1e6, .5, 2., 5., .05):
        for v in (t, -t):
            y = np.arcsinh(v/width)
            if a-.06 <= y <= b+.06 and all(abs(y-np.arcsinh(j/width)) >= step for j in kept):
                kept.append(v)
    pad = .058*(b-a)
    return width*np.sinh([a-pad,b+pad]), sorted(kept), width


def label(x):
    return f"{x:g}".replace("-", "−")


def time_axis(ax, scale, idx, final, low, high):
    span, ticks, width = scale
    if width is not None:
        ax.set_yscale("asinh", linear_width=width)
        ax.minorticks_off()
    ax.set_yticks(ticks, [label(t) for t in ticks])
    ax.set_ylim(*span)
    ax.set_xlim(-2, 188)
    ax.set_xticks([0, 40, 80, 120, 175], ["0", "40", "80", "120", "1000"])
    ax.tick_params(labelsize=8.6, labelleft=idx == 0, labelbottom=final, pad=3)
    ax.grid(axis="y", color=LINE, linewidth=.55)
    ax.axhline(0, lw=.8, color="#9BAFC1")
    ax.axvline(159, lw=.7, color=LINE)
    ax.axvspan(low, high, color="#EDF2F6", lw=0, zorder=-5)


def ytext(fig, ax, text):
    box = ax.get_position()
    fig.text(.038, (box.y0+box.y1)/2, text, weight="bold", va="center", linespacing=1.4,
             fontsize=10.8)


def timeseries(frame):
    subset = frame[frame.step.isin(STEPS)].copy()
    subset.loc[subset.weak, "corr_signal"] = np.nan
    return {idx: g.set_index("step").reindex(STEPS)
            for idx, g in subset.groupby(["shape","seed","n","branch","cf"], sort=False)}


def early(traj):
    metrics = [("corr_signal", "方向\n与真值相关"), ("S", "幅度 S"),
               ("V_shape", "形状方差"), ("V_intercept", "截距方差"),
               ("no_path", "断路率"), ("r2", "测试 R²")]
    groups = [("D", GREY, "--"), ("M50", RED, "-."), ("M50_Gradual", JADE, "-")]
    cases = [(s, i) for s in ("linear", "sine") for i in SEEDS]
    fig, axes = plt.subplots(len(metrics), len(cases), figsize=(15.8, 10.9))
    fig.subplots_adjust(left=.126, right=.979, top=.857, bottom=.085, hspace=.24, wspace=.12)
    key = [Line2D([], [], color=c, ls=ls, lw=2, label=METHODS[b]) for b,c,ls in groups]
    header(fig, "方向、幅度与结构连通的早期变化",
           "n = 100。灰带标出第 40 至 50 步。每列跟踪同一数据种子，右端的点单独标出第 1,000 步。", key)
    for i, (metric, name) in enumerate(metrics):
        ytext(fig, axes[i, 0], name)
        a = np.array([[traj[s,seed,100,b,False][metric].to_numpy()
                       for b,c,ls in groups] for s,seed in cases])
        scale = limits(a, metric)
        for j, (shape, seed) in enumerate(cases):
            ax = axes[i,j]
            time_axis(ax, scale, j, i == len(metrics)-1, 40, 50)
            if i == 0:
                ax.set_title(f"{SHAPES[shape]}   {seed}", fontsize=11, pad=10, weight="bold")
            for k, (_, c, ls) in enumerate(groups):
                series = a[j,k]
                ax.plot(STEPS[:-1], series[:-1], lw=1.4, color=c, ls=ls, zorder=4-k)
                ax.plot(175+6*(k-1), series[-1], "o", ms=4, color=c, mec="white", mew=.4)
    note(fig, "横轴为完成更新数。前四行在原 100 行训练输入上计算，S 小于 0.00001 时不画相关系数。"
         "幅度和方差使用反双曲正弦刻度。测试集为独立的 25 行。")
    return fig


def exit_panel(traj):
    metrics = [("layer_w_sd_3", "输出权重\n边际尺度"), ("B", "均值误差 B"),
               ("V_shape", "形状方差"), ("V_intercept", "截距方差"), ("r2", "测试 R²")]
    groups = [("M50_Unit", False, BLUE, ":", "Unit 独立训练"),
              ("M50_CP", True, RED, "--", "CP 强制退出"),
              ("M50_CP", False, JADE, "-", "CP 当时进度")]
    m = len(metrics)
    fig, axes = plt.subplots(2*m+1, 5, figsize=(15.6, 14.3),
                             gridspec_kw={"height_ratios": [1]*m+[.66]+[1]*m})
    fig.subplots_adjust(left=.133, right=.98, top=.885, bottom=.065, hspace=.245, wspace=.11)
    for ax in axes[m]:
        ax.remove()
    key = [Line2D([], [], color=c, ls=ls, lw=2.1, label=title) for b,cf,c,ls,title in groups]
    header(fig, "条件后验引导退出前后    M50 起点",
           "线为三个种子的逐步中位数。圆点、三角和方块标出 811、812 和 813。灰带内 t 从 0 升至 1。第 120 步起两种 CP 读出重合，仅绘实线。", key)
    at = [STEPS.index(t) for t in (40,80,120,1000)]
    for panel, n in enumerate(SIZES):
        for i, (metric, name) in enumerate(metrics):
            row = axes[panel*(m+1)+i]
            ytext(fig, row[0], name)
            a = np.array([[[traj[s,k,n,b,cf][metric].to_numpy() for k in SEEDS]
                           for b,cf,c,ls,title in groups] for s in SHAPES])
            np.testing.assert_allclose(a[:,1,:,at[2]:], a[:,2,:,at[2]:], equal_nan=True)
            scale = limits(a, metric)
            for j, s in enumerate(SHAPES):
                ax = row[j]
                time_axis(ax, scale, j, i == m-1, 40, 120)
                if i == 0:
                    ax.set_title(f"{SHAPES[s]}    n = {n:,}", fontsize=11, pad=10, weight="bold")
                for k, (_, cf, c, ls, _) in enumerate(groups):
                    vals = a[j,k]
                    end = at[2]+1 if cf else len(STEPS)-1
                    ax.plot(STEPS[:end], np.median(vals[:,:end], axis=0),
                            color=c, lw=1.6, ls=ls)
                    for h, point in enumerate(at[:2] if cf else at):
                        x = (175 if h == 3 else STEPS[point]) + (k-1)*1.35
                        for u, (_, marker) in enumerate(MARKS):
                            ax.plot(x+5*(u-1), vals[u,point], marker, c=c, ms=3.5,
                                    markeredgecolor="white", mew=.3, zorder=4)
    note(fig, "横轴为完成更新数。权重尺度为未门控输出权重边际方差均值的平方根。"
         "B 和方差始终在原 100 行计算。各行独立定标，除范围在 ±1 内的 R² 外用反双曲正弦刻度。")
    return fig


def projections():
    """For product xz use only degree-two pair terms, excluding spurious quadratics."""
    tab = read("projection_scores").query("study == 'recovery'")
    degree = read("projection_degree").query("study == 'recovery' and d == 2 and k == 2")
    idx = ["shape","n","branch","seed","step","cf"]
    score = tab.set_index(idx)
    pair = degree.set_index(idx)
    if not score.index.is_unique or not pair.index.is_unique:
        raise ValueError("Duplicate projection scores")
    score["g2_pair"], score["g2_pair_se"] = pair.gain, pair.gain_se
    truth = read("projection_truth").query("study == 'A2'")
    targets = []
    for shape, key, name, cap in TARGETS:
        energy = truth[truth["shape"] == shape].set_index("d")
        d = [1] if key == "g1" else [4] if key == "g4_pair" else [2]
        if key == "g_ge3":
            d = range(3, 11)
        target = energy.loc[d, "interaction" if key.endswith("_pair") else "main"].sum()
        s = score.loc[shape, [key,key+"_se"]].rename(columns={key:"gain",key+"_se":"se"})
        if len(s) != 192 or not np.isfinite(s.values).all():
            raise ValueError(f"Incomplete projections for {shape} {key}")
        targets.append((name+"    "+cap, target, s.sort_index()))
    return targets


def axis_gain(ax, df, target, vertical):
    """Asinh coordinates show negative contributions and the known signal share."""
    lo = min(0., (df.gain-df.se).min())
    hi = max(target, (df.gain+df.se).max())
    width = .002 if target < .3 else .01 if target < .8 else .05
    a, b = np.arcsinh(np.array([lo,hi])/width)
    pad = .075*(b-a)
    lim = width*np.sinh([a-pad,b+pad])
    ticks = [0.]
    for x in (1., .1, .01, .002, 10., 100., 1000., 1e4, 1e5):
        for v in (x,-x):
            t = np.arcsinh(v/width)
            if a-.1 <= t <= b+.1 and all(abs(t-np.arcsinh(p/width)) > .16*(b-a) for p in ticks):
                ticks.append(v)
    ticks.sort()
    axis = "y" if vertical else "x"
    line = ax.axhline if vertical else ax.axvline
    getattr(ax, "set_"+axis+"scale")("asinh", linear_width=width)
    ax.minorticks_off()
    getattr(ax, "set_"+axis+"ticks")(ticks, [label(t) for t in ticks])
    getattr(ax, "set_"+axis+"lim")(*lim)
    ax.grid(axis=axis, lw=.6, color="#E3EBF1")
    line(0, lw=1.2, color="#A0B2C3")
    line(target, ls="--", lw=1.25, color="#A07B35")
    ax.tick_params(axis=axis, labelsize=8.5)


def pair_axes(fig, rows, columns, first, left, space):
    """Arrange paired displays for the same degree and data seed at both sample sizes."""
    grid = fig.add_gridspec(2, 1, left=left, right=.981, top=first, bottom=.078, hspace=space)
    for panel, n in enumerate(SIZES):
        group = grid[panel].subgridspec(rows, columns, wspace=.23 if rows > 1 else .115, hspace=.18)
        axes = np.array([[fig.add_subplot(group[i,j]) for j in range(columns)] for i in range(rows)])
        top = axes[0,0].get_position().y1
        fig.text(.038, top+.020, f"n = {n:,}", size=14, weight="bold", va="center")
        yield n, axes


def gains(targets):
    fig = plt.figure(figsize=(16.6, 13.6))
    header(fig, "第 1,000 步    关键阶对总体预测的贡献",
           "横轴为该组基函数减少的均方误差除以真信号方差。正值表示改善，金色虚线为该组真值的方差份额。"
           "黑线标出三个种子的中位数。", seed_key())
    y = np.arange(len(METHODS), dtype=float)
    boundaries = (3, 9, 11, 13)
    for index in boundaries:
        y[index:] += .36
    for n, axes in pair_axes(fig, 1, len(targets), .865, .156, .305):
        for j, (caption, target, data) in enumerate(targets):
            ax = axes[0,j]
            final = data.xs((1000,False), level=["step","cf"])
            axis_gain(ax, final, target, False)
            ax.set_title(f"{caption}\n真值 {target:.3f}", weight="bold", pad=9, size=10.7)
            ax.set_ylim(y[-1]+.65, -.64)
            ax.set_yticks(y, list(METHODS.values()) if j == 0 else [])
            ax.tick_params(axis="y", labelsize=9.3, pad=7, colors=INK)
            for i in boundaries:
                ax.axhline((y[i-1]+y[i])/2, color=LINE, lw=.8)
            index = pd.MultiIndex.from_product(([n], METHODS, SEEDS))
            x, se = final.loc[index].values.reshape(len(y),3,2).transpose(2,0,1)
            ax.hlines(y, x.min(1), x.max(1), color="#BBC9D5", lw=1.35)
            for i, (color, marker) in enumerate(MARKS):
                ax.errorbar(x[:,i], y+(i-1)*.245, xerr=se[:,i], fmt=marker, ms=5.4, mew=.45,
                            lw=1, color=color, mec="white", zorder=3)
            ax.scatter(np.median(x, axis=1), y, marker="|", s=92, color=INK, lw=1.55, zorder=4)
    note(fig, "三至十阶合计正弦加性的单变量弯曲。交互仅含真配对内的指定阶数。"
         "彩色短线为积分估计 ±1 个标准误，可能小于点径。横轴采用反双曲正弦刻度。")
    return fig


def dynamic(targets):
    fig = plt.figure(figsize=(16.7, 14.6))
    header(fig, "从第 40 步到末轮    关键阶的学习过程",
           "实心点为当时模型，空心点为同一 CP 状态强制 t = 1。"
           "第 120 步后两者相同。金色虚线为真值方差份额，横轴等距排列四个读出。", seed_key())
    steps = [40, 80, 120, 1000]
    for n, axes in pair_axes(fig, len(DYNAMIC), len(targets), .875, .128, .24):
        for j, (caption, target, data) in enumerate(targets):
            part = data[data.index.get_level_values("branch").isin(DYNAMIC)]
            for i, branch in enumerate(DYNAMIC):
                ax = axes[i,j]
                domain = part if branch == 'M50_CP' else part[~part.index.get_level_values('cf')]
                axis_gain(ax, domain, target, True)
                if i == 0:
                    ax.set_title(caption, pad=11, weight="bold", size=10.5)
                if j == 0:
                    ytext(fig, ax, METHODS[branch].replace(" + ", "\n+ "))
                ax.set_xlim(-.27,3.27)
                ax.set_xticks(range(4), steps)
                ax.tick_params(labelbottom=i==len(DYNAMIC)-1, axis="x", labelsize=9)
                for k, (seed, (color, marker)) in enumerate(zip(SEEDS, MARKS)):
                    group = part.loc[n,branch,seed]
                    x = np.arange(4)+(k-1)*.080
                    y = group.xs(False, level="cf").loc[steps]
                    ax.errorbar(x, y.gain, yerr=y.se, fmt=marker+"-", color=color,
                                markersize=4.55, lw=1.15, mec="white", mew=.4)
                    if branch == "M50_CP":
                        cf = group.xs(True, level="cf").loc[[40,80]]
                        path = [*cf.gain, y.loc[120, "gain"]]
                        ax.plot(x[:3], path, ls=":", lw=1.35, color=color)
                        ax.scatter(x[:2], cf.gain, marker=marker, s=24, lw=1,
                                   facecolors="white", edgecolor=color, zorder=3)
    note(fig, "纵轴为对应基函数降低的总体均方误差占真信号方差的比例，采用反双曲正弦刻度。"
         "CP 行单独定标以容纳极端负值。实心点误差棒为积分估计 ±1 个标准误。")
    return fig


def save(name, fig):
    FIGURES.mkdir(exist_ok=True, parents=True)
    dest = FIGURES/(name+".png")
    temp = dest.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=180, facecolor="white")
    plt.close(fig)
    temp.replace(dest)
    print(dest.relative_to(ROOT))


def main():
    style()
    save("truth", truth())
    traj = timeseries(read("trajectory"))
    save("early", early(traj))
    save("exit", exit_panel(traj))
    targets = projections()
    save("gains", gains(targets))
    save("dynamic", dynamic(targets))


if __name__ == "__main__":
    main()
