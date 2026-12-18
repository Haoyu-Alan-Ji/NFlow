"""Paired holdout figure. Read only the completed confirm table supplied by report."""
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .plans import CONFIRM_NAMES, CONFIRM_METHODS, CONFIRM_SEEDS
from .study import FIG


SHAPES = {"product_sine": "乘积加正弦", "sine": "纯正弦", "half_inc": "半频递增",
          "half_turn": "半频回落", "transfer": "迁移 · sin(0.7T)"}
METHODS = ("原模型", "配对起点", "固定筛出列")
COLORS = ("#315b96", "#00776f", "#a34d14")
INK, MUTED = "#17354e", "#425b6c"


def _aligned(frame):
    """Fail on missing seeds instead of silently changing any denominator."""
    idx = pd.MultiIndex.from_product((CONFIRM_NAMES, CONFIRM_SEEDS, CONFIRM_METHODS),
                                     names=["name", "seed", "method"])
    table = frame.set_index(idx.names, verify_integrity=True)
    if len(table) != len(idx) or len(idx.difference(table.index)):
        raise ValueError("Expected exactly the five frozen shapes, ten seeds and three methods")
    table = table.reindex(idx)
    arms = [table.xs(m, level="method") for m in CONFIRM_METHODS]
    if not np.isfinite(table["test_r2"].astype(float)).all():
        raise ValueError("Missing holdout score")
    metrics = ["tpr", "fdp", "exact", "all_selected", "none_selected", "no_path"]
    if any(a[metrics].isna().any().any() for a in arms[:2]):
        raise ValueError("Missing normal-gate statistics")
    if arms[2][metrics[:-1]].notna().any().any():
        raise ValueError("Do not attribute variable selection to the fixed mask")
    screen = ["screen_hits", "screen_tpr", "screen_fdp", "screen_exact", "screen_size"]
    if arms[2][screen].isna().any().any():
        raise ValueError("Missing training screen statistics")
    np.testing.assert_array_equal(arms[1][screen].astype(float), arms[2][screen].astype(float))
    scores = table["test_r2"].to_numpy(float).reshape(len(CONFIRM_NAMES), len(CONFIRM_SEEDS), 3)
    return arms, scores


def _axis_scale(values):
    low, high = min(0., values.min()), max(0., values.max())
    pad = max(.04, (high-low)*.065)
    lo, hi = low-pad, high+pad
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    return (lo, hi), ticks[(ticks >= lo) & (ticks <= hi)]


def intervals(differences):
    """Shape x seed x contrast. Resample seeds, keeping the shape axis fixed."""
    n=differences.shape[1]
    indices=np.random.default_rng(691322).integers(n,size=(10000,n))
    means=differences[:,indices,:].mean(axis=2)
    return np.quantile(means,[.025,.975],axis=1)


def _panels(fig, scores, paired):
    """One common vertical scale across shapes, one point per data seed."""
    if paired:
        # Column order is estimated-base, fixed-estimated, fixed-base.
        scores = scores[:, :, [1, 2, 2]] - scores[:, :, [0, 1, 0]]
        labels = ("2 − 1", "3 − 2", "3 − 1")
        colors = (COLORS[1], COLORS[2], "#875b87")
        # Match report.paired: resample whole seeds jointly, no draw-level units.
        ci = intervals(scores)
        bottom, height = .367, .146
    else:
        labels, colors = METHODS, COLORS
        bottom, height = .615, .164
    limits, ticks = _axis_scale(scores)
    offsets = np.linspace(-.24, .24, len(CONFIRM_SEEDS))
    x = np.arange(3)
    for j, (name, y) in enumerate(zip(CONFIRM_NAMES, scores)):
        left, width = .063+j*.187, .168
        ax = fig.add_axes((left, bottom, width, height))
        ax.set_xlim(-.48, 2.48)
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.grid(axis="y", color="#dce5eb", lw=.7)
        ax.axhline(0, lw=.95, color="#8a9ca7")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5, pad=5, colors=MUTED, labelleft=j == 0)
        if not paired:
            ax.set_title(SHAPES[name], size=12, weight="bold", color=INK, pad=9)
            for dx, row in zip(offsets, y):
                ax.plot(x+dx, row, color="#9aafbf", lw=.85, alpha=.63, zorder=2)
        for k, color in enumerate(colors):
            ax.scatter(k+offsets, y[:, k], s=22, color=color, edgecolor="white",
                       linewidth=.45, zorder=3, alpha=.9)
        means = y.mean(axis=0)
        if paired:
            ax.vlines(x, ci[0, j], ci[1, j], color=INK, lw=1.4, zorder=4)
            for line in ci[:, j]:
                ax.hlines(line, x-.053, x+.053, color=INK, lw=1.4, zorder=4)
        ax.scatter(x, means, s=39, facecolor=INK, edgecolor="white", linewidth=.65,
                   marker="D", zorder=5)
        ax.set_xticks(x, labels)
        for k, (label, color, mean) in enumerate(zip(ax.get_xticklabels(), colors, means)):
            label.set_color(color)
            number = (f"{mean:+.3f}" if paired else f"{mean:.3f}").replace("-", "−")
            ax.text(k, -.029/height, number, transform=ax.get_xaxis_transform(), ha="center",
                    va="top", color=INK, weight="bold", size=10.2)


def _summary(fig, arms):
    """Separate trained-gate outcomes from one shared external screening step."""
    def txt(x, y, text, **kwargs):
        fig.text(x, y, text, va="center", **kwargs)

    def count(values):
        return f"{int(np.sum(values))}/{len(CONFIRM_SEEDS)}"

    def rate(values):
        return f"{np.mean(np.asarray(values, dtype=float)):.1%}"

    groups = (("1　原模型的门控选择", .168, .268),
              ("2　配对起点的门控选择", .451, .268),
              ("训练集分箱筛选　·　2 和 3 共用", .739, .237))
    for i, ((heading, left, width), arm) in enumerate(zip(groups, arms)):
        if i == 2:
            fig.add_artist(Rectangle((left-.007, .077), width+.013, .181,
                                     facecolor="#fff5e9", edgecolor="none", zorder=-1))
            labels = ["召回", "误选", "十列全对", "五对全对"]
        else:
            labels = ["召回", "误选", "十列全对", "全选", "空选", "断路"]
        center = left+width/2
        txt(center, .244, heading, ha="center", size=11.4, color=COLORS[i], weight="bold")
        steps = left+width*(np.arange(len(labels))+.5)/len(labels)
        for x, label in zip(steps, labels):
            txt(x, .217, label, ha="center", color=MUTED, size=9.6)
        for j, name in enumerate(CONFIRM_NAMES):
            y = .194-.026*j
            g = arm.loc[name]
            if i == 0:
                txt(.032, y, SHAPES[name], color=INK, size=10.2)
                if j % 2 == 0:
                    fig.add_artist(Rectangle((.026, y-.013), .697, .026,
                                             facecolor="#f1f6fa", edgecolor="none", zorder=-1))
            if i == 2:
                vals = [rate(g.screen_tpr), rate(g.screen_fdp), count(g.screen_exact),
                        count(g.screen_hits == 5)]
            else:
                vals = [rate(g.tpr), rate(g.fdp), count(g.exact), count(g.all_selected),
                        count(g.none_selected), rate(g.no_path)]
            for x, val in zip(steps, vals):
                txt(x, y, val, ha="center", color=INK, size=10.)


def plot(frame, path=None):
    """Render only the frozen holdout set. Fixed inputs never earn a PIP score."""
    arms, scores = _aligned(frame)
    if path is None:
        path = FIG/"confirm.png"
    if isinstance(path, (str, Path)):
        Path(path).parent.mkdir(exist_ok=True, parents=True)
    with rc_context({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]}):
        fig = Figure(figsize=(16.3, 11.6), facecolor="white")
        fig.text(.03, .954, "留出数据上的函数恢复与输入选择", color=INK, size=20, weight="bold")
        fig.text(.975, .959, "数据种子 701–710    /    每种方法一次启动    /    2,000 轮末次读出",
                 ha="right", size=11, color=MUTED)
        for x, color, text in zip((.032, .304, .625), COLORS, (
                "1　原模型　200 列正常门控",
                "2　配对起点　用筛出五对初始化，200 列正常门控",
                "3　固定筛出列　同一配对起点，隐藏门全开")):
            fig.text(x, .906, text, weight="bold", color=color, size=11.5)
        fig.text(.03, .844, "A　末轮测试信号 R²", color=INK, size=13.3, weight="bold")
        fig.text(.216, .845, "横轴为三种方法，纵轴按 1,000 个测试样本的无噪声信号评分。"
                 "灰线连接同一数据种子。每组由左至右为 701–710，菱形和下方数字为均值。", size=10.1, color=MUTED)
        _panels(fig, scores, False)
        fig.text(.03, .535, "B　配对 R² 之差", color=INK, size=13.3, weight="bold")
        fig.text(.216, .536, "横轴按上方方法编号相减，正值表示前者得分更高。"
                 "每点是一个种子内的差，竖线为以数据种子为单位重抽 10,000 次的 95% 百分位区间。",
                 size=10.1, color=MUTED)
        _panels(fig, scores, True)
        fig.text(.03, .278, "C　门控选列与外部筛选", color=INK, size=13.3, weight="bold")
        fig.text(.216, .279, "方法 1 和 2 按输入开启概率大于 0.5 选列。"
                 "方法 3 固定掩膜，不评门控选择。右栏仅统计训练分箱在 19,900 对中取前五对的结果。",
                 size=10.1, color=MUTED)
        _summary(fig, arms)
        fig.text(.031, .046, "召回按十个真实输入计算，误选按选中输入计算，空集记 0。"
                 "断路为 500 个抽样中无完整路径的比例。百分数为十个种子的均值。"
                 "次数分别统计恰选真十列、全选 200 列、空选或五对全对。", color=MUTED, size=9.7)
        fig.text(.031, .019, "T 为一对输入的乘积。半频回落为标准化 sin(T/2)，"
                 "半频递增保持相同的乘积解释比例并翻转正交残差。迁移形状未参与探索。", color=MUTED, size=9.7)
        fig.savefig(path, format="png", dpi=165)
