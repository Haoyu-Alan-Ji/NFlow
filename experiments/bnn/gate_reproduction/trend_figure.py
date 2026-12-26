"""Post-hoc Smooth Step width scan, drawn only from the seed-level summary."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, NullLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figures import SOURCE, FONTS, INK, MID, LINE, BLUE, ORANGE, TEAL, save

WIDTHS = (1., 2., 2.25, 2.5, 2.75, 3., 3.5, 4., 5.)
TITLES = ("测试信号 R²", "误选数 FP", "漏选数 FN", "路径密度（%）",
          "无路径抽样比例（%）", "负分与近常数的次数")
# Scale, displayed decimals and minimum plotting range.
PANELS = {"r2": (1, 3, .1), "fp": (1, 2, 5), "fn": (1, 2, 1),
          "path_density": (100, 2, .25), "no_path": (100, 2, 1)}
# The far tails of a few widths can be orders of magnitude above the other widths.
# Keep estimates and t endpoints on the original scale, including negative endpoints.
ASINH = {"fp": (5., [5, 20, 50, 100, 200, 400]),
         "path_density": (.25, [.25, 1, 3, 10, 30, 100, 300])}
INDICES = np.arange(len(WIDTHS))


def split(summary):
    main = summary.loc[(summary.stage == "main") & (summary.dgp == "sine")]
    ref = main[main.gate_type == "normalized_requ"]
    smooth = main[main.gate_type == "smooth_step"].sort_values("gate_scale")
    if len(ref) != 1 or ref.gate_scale.iloc[0] != 1. or tuple(smooth.gate_scale) != WIDTHS:
        raise ValueError("Expected ReQU with rho=1 and all nine Smooth Step widths")
    if not ((main.n_total == 20) & (main.n_valid+main.n_failed == main.n_total)).all():
        raise ValueError("Unexpected denominator for the formal sine cohort")
    return ref.iloc[0], smooth


def format_axis(ax, index):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LINE, lw=.7)
    ax.set_xlim(-.5, len(WIDTHS)-.5)
    ax.set_xticks(INDICES, [f"{x:g}" for x in WIDTHS])
    ax.tick_params(colors=MID, length=0, labelsize=10.5, pad=6)
    for i, label in enumerate(ax.get_xticklabels()):
        if WIDTHS[i] in (2., 3.):
            ax.axvspan(i-.45, i+.45, color="#EAF2FA", lw=0, zorder=-1)
            label.set_weight("bold")
            label.set_color(BLUE)
    ax.text(0, 1.17, f"{index+1}    {TITLES[index]}", color=INK, fontsize=14,
            weight="bold", transform=ax.transAxes)


def set_range(ax, metric, values, minimum):
    values = np.r_[values[np.isfinite(values)], 0.]
    if metric in ASINH:
        width, ticks = ASINH[metric]
        ax.set_yscale("asinh", linear_width=width)
        z = np.arcsinh(values/width)
        lo, hi = z.min(), max(z.max(), np.arcsinh(minimum/width))
        padding = (hi-lo)*.095
        ymin, ymax = width*np.sinh([lo-padding, hi+padding])
        labels = [i for i in [-v for v in reversed(ticks)]+[0]+ticks if ymin <= i <= ymax]
        ax.set_yticks(labels, [f"{v:g}" for v in labels])
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        lo, hi = values.min(), values.max()
        if hi-lo < minimum:
            hi = lo+minimum
        padding = .10*(hi-lo)
        ymin, ymax = lo-padding, hi+padding
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_ylim(ymin, ymax)


def numbers(ax, values, color, offset=-.235):
    for i, value in enumerate(values):
        ax.text(i, offset, value, fontsize=9.8, color=color, ha="center", va="center",
                transform=ax.get_xaxis_transform())


def mean_panel(ax, metric, ref, smooth):
    scale, digits, minimum = PANELS[metric]
    vals = scale*smooth[[metric+"_mean", metric+"_lo", metric+"_hi"]].to_numpy(float)
    mu, lo, hi = vals.T
    baseline = scale*ref[metric+"_mean"]
    set_range(ax, metric, np.r_[vals.ravel(), baseline], minimum)
    ax.text(0, 1.055, f"原门均值  {baseline:.{digits}f}", color=BLUE, fontsize=11, transform=ax.transAxes)
    ax.axhline(baseline, lw=1.65, color=BLUE, ls=(0, (5, 3)), zorder=2)
    ax.vlines(INDICES, lo, hi, colors=TEAL, lw=1.4, alpha=.8, zorder=3)
    for y in (lo, hi):
        ax.hlines(y, INDICES-.10, INDICES+.10, colors=TEAL, lw=1.35, alpha=.8, zorder=3)
    ax.plot(INDICES, mu, lw=2., color=TEAL, marker="o", ms=7.5, mec="white", mew=.95, zorder=4)
    labels = [f"{v:.{digits}f}" if np.isfinite(v) else "缺失" for v in mu]
    if metric in ("path_density", "no_path"):
        labels = ["<0.01" if 0 < v < .005 else s for v, s in zip(mu, labels)]
    numbers(ax, labels, TEAL)


def counts_panel(ax, ref, smooth):
    # A near-constant fit can also score below zero. Do not stack these counts.
    high = max(3, ref.negative_count, ref.near_constant_count,
               smooth.negative_count.max(), smooth.near_constant_count.max())
    ax.set_ylim(-.03*high, 1.10*high)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    for i, (metric, color, name) in enumerate((("negative", ORANGE, "负分"), ("near_constant", TEAL, "近常数"))):
        values = smooth[metric+"_count"].to_numpy(int)
        y = ref[metric+"_count"]
        ax.text(.48*i, 1.055, f"{name}（原门 {y:.0f} 次）", color=color, fontsize=10.8,
                transform=ax.transAxes)
        ax.axhline(y, color=color, lw=1.25, ls=(0, (4, 3)), zorder=2)
        ax.bar(INDICES+(i-.5)*.34, values, width=.30, color=color, zorder=3)
        numbers(ax, values, color, -.205-.097*i)


def plot(summary):
    ref, smooth = split(summary)
    fig, axes = plt.subplots(2, 3, figsize=(17.7, 10.6))
    fig.subplots_adjust(left=.058, right=.975, top=.772, bottom=.197, hspace=.74, wspace=.245)
    fig.text(.03, .94, "正弦和式交互组    /    Smooth Step 宽度与函数恢复、变量选择和结构稀疏",
             weight="bold", fontsize=21, color=INK)
    failed = int(ref.n_failed + smooth.n_failed.sum())
    sample = ("各组均为相同的 20 个数据种子（561–580）" if not failed else
              f"各组计划 20 次，共 {failed} 次失败，图中使用有效拟合")
    fig.text(.03, .888, f"事后探索    ·    {sample}    ·    原门为同一 GPU 环境的 Normalized ReQU（ρ = 1）"
             "    ·    训练 2,000 步，末轮 500 抽", color=MID, fontsize=12.25)
    for i, ax in enumerate(axes.flat):
        format_axis(ax, i)
    for ax, metric in zip(axes.flat, PANELS):
        mean_panel(ax, metric, ref, smooth)
    counts_panel(axes[1, 2], ref, smooth)
    fig.text(.03, .081, "横轴为宽度 δ，各档等距排列，浅蓝色带标出 2 和 3。图 1–5 的圆点和下方数字为均值，竖线为按种子计算的 95% t 区间。虚线表示原门参照。",
             fontsize=11.3, color=MID)
    fig.text(.03, .047, "图 2 和图 4 使用反双曲正弦刻度展开零附近的差异，标值保留原单位。图 6 的两类次数可重叠。新增宽度未参与原来的迁移选择。",
             fontsize=11.3, color=MID)
    return fig


def main():
    summary = pd.read_csv(SOURCE/"trend_summary.csv", float_precision="round_trip")
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in FONTS if f in available), None)
    if not font:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC")
    with plt.rc_context({"font.family": font, "pdf.fonttype": 42, "axes.unicode_minus": False}):
        save(plot(summary), "width_trend")


if __name__ == "__main__":
    main()
