"""Rebuild the paired and transfer plots from compact CSVs, without model files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "results/bnn/persistent_cp"
OUT = ROOT / "figures/bnn/persistent_cp"
FONTS = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
         "PingFang SC", "SimHei")
INK, MID, LINE, ZERO = "#142D40", "#466073", "#E2E9ED", "#91A4B1"
TEAL, ORANGE, BLUE = "#00766D", "#B94A0F", "#325E98"
MODES = {"ordinary": "普通输出", "unit": "单位尺度输出", "short": "短程条件后验引导",
         "full": "全程条件后验重参数化"}
PANELS = {
    "unit_minus_ordinary": "单位尺度 − 普通输出",
    "short_minus_unit": "短程引导 − 单位尺度",
    "full_minus_short": "全程变换 − 短程引导",
    "full_minus_unit": "全程变换 − 单位尺度",
    "gate": "普通输出下，锁定起点 − 零起点",
    "total": "锁定配置 − 零起点普通输出",
}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=240)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def header(fig, title, locked):
    (ax, a1, a2, mode), = locked[["ax", "a1", "a2", "mode"]].drop_duplicates().to_numpy()
    fig.text(.04, .945, title, weight="bold", color=INK, fontsize=20)
    fig.text(.04, .905, f"锁定配置    输入、第一层和第二层隐藏门的初始位置均值为 ({ax:g}, {a1:g}, {a2:g})"
             f"    ·    {MODES[mode]}    ·    更新 1,000 步后取 500 抽", color=MID, fontsize=11.8)


def extent(values, minimum):
    # Use a common scale across panels and always show zero, including one-sided shifts.
    values = np.r_[0., values]
    lo, hi = values.min(), values.max()
    pad = max(.09 * (hi - lo), (minimum - hi + lo) / 2)
    return lo - pad, hi + pad


def paired_plot(locked, paired, summary, metric):
    if metric == "fp":
        topic, measure = "误选", "误选数"
        xlabel = "误选噪声变量数之差（190 个噪声变量，输入门后验开启概率 > 0.5 时入选）"
    else:
        topic, measure = "隐藏节点数", "节点数"
        xlabel = "每抽平均开启的隐藏节点数之差（两层合计 40 个节点，门证据高于阈值即开启）"
    gate = summary.loc[("gate", metric)]
    total = summary.loc[("total", metric)]
    unit = summary.loc[("unit_minus_ordinary", metric)]
    # With zero margins and ordinary/unit output, only four contrasts are distinct.
    compact = gate.left == gate.right and total.left in (total.right, unit.left)
    fig, axes = plt.subplots(2, 2 if compact else 3, figsize=(12 if compact else 14.4, 9.2))
    fig.subplots_adjust(left=.086, right=.965, top=.773, bottom=.164, hspace=.64, wspace=.24)
    header(fig, f"正弦和式交互组的信号恢复与{topic}    /    同种子配对差", locked)
    note = "前四项在锁定起点比较输出层。"
    if compact:
        note = ("锁定配置与校准零起点的普通输出相同。" if total.left == total.right else
                "锁定起点为校准零起点，整套配置的差见第 1 项。")
    fig.text(.04, .866, note + "短程条件后验引导在第 120 步退出，全程条件后验变换持续到末轮预测。",
             color=MID, fontsize=11.3)
    valid = paired.loc[paired.valid == 1]
    xlim = extent(valid[f"d_{metric}"].to_numpy(), 2 if metric == "fp" else .25)
    ylim = extent(valid.d_r2.to_numpy(), .02)
    seen = {}
    for index, (ax, (key, title)) in enumerate(zip(axes.flat, PANELS.items()), 1):
        part = valid.loc[valid.contrast == key]
        x, y = part[f"d_{metric}"], part.d_r2
        sx, sy = summary.loc[(key, metric)], summary.loc[(key, "r2")]
        if not (len(x) == sx.n_valid == sy.n_valid):
            raise ValueError(f"Paired counts disagree for {key}")
        ax.text(0, 1.2, f"{index}    {title}", transform=ax.transAxes, weight="bold",
                color=INK, fontsize=12.3)
        pair = sx.left, sx.right
        if sx.left == sx.right or pair in seen or not len(x):
            msg = ("两侧为同一配置，无新增比较" if sx.left == sx.right else
                   f"与第 {seen[pair]} 项为同一比较" if pair in seen else
                   f"无有效配对（0/{sx.n_total}）")
            ax.set_axis_off()
            ax.text(.5, .5, msg, transform=ax.transAxes, ha="center", color=MID, fontsize=12)
            continue
        seen[pair] = index
        ax.text(0, 1.055, f"均值差    信号 R² {sy['mean']:+.3f}     {measure} {sx['mean']:+.2f}",
                color=MID, fontsize=10.5, transform=ax.transAxes)
        ax.text(1, 1.055, f"{len(x)}/{sx.n_total}", color=MID, fontsize=10.5,
                ha="right", transform=ax.transAxes)
        ax.set(xlim=xlim, ylim=ylim, axisbelow=True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=metric == "fp"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(colors=MID, labelsize=10, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(color=LINE, lw=.75)
        ax.axvline(0, color=ZERO, lw=1.1)
        ax.axhline(0, color=ZERO, lw=1.1)
        ax.scatter(x, y, s=42, facecolor=TEAL, edgecolor="white", lw=.55, alpha=.68, zorder=3)
        # Separate marginal intervals; no joint confidence region is implied.
        ax.plot([sx.lo, sx.hi], [sy["mean"]] * 2, color=ORANGE, lw=2.2, zorder=4)
        ax.plot([sx["mean"]] * 2, [sy.lo, sy.hi], color=ORANGE, lw=2.2, zorder=4)
        ax.scatter(sx["mean"], sy["mean"], s=72, marker="D", facecolor=ORANGE,
                   edgecolor="white", lw=1, zorder=5)
    fig.text(.025, .47, "测试信号 R² 之差", rotation=90, va="center", fontsize=13, color=INK)
    fig.text(.525, .09, xlabel, ha="center", fontsize=12.2, color=INK)
    fig.text(.04, .035, "圆点表示逐种子差，数值相同时可能重合。菱形表示配对均值，橙线表示两项均值各自的 95% 自助区间。"
             "右上角为有效配对数 / 计划数。", color=MID, fontsize=10.8)
    save(fig, "paired_" + metric)


def recall_plot(locked, effects):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 8.0))
    fig.subplots_adjust(left=.07, right=.965, top=.715, bottom=.135, wspace=.19)
    header(fig, "锁定配置在两组模拟中的真变量召回率", locked)
    for ax, (dgp, name) in zip(axes, [("sine", "正弦和式交互"), ("product", "乘积混合")]):
        rows = locked.loc[locked.dgp == dgp]
        good = rows.loc[rows.status == "ok"]
        pips = good[[f"pip_{i}" for i in range(1, 11)]].to_numpy(float)
        if rows.seed.duplicated().any() or not np.isfinite(pips).all():
            raise ValueError(f"Duplicate locked fit or incomplete input probabilities in {dgp}")
        recall = (pips > .5).mean(0) if len(good) else np.full(10, np.nan)
        total = effects.loc[dgp].loc[range(1, 11), "total_share"].to_numpy()
        ax.set(xlim=(0, 2.67), ylim=(10.05, -.7))
        ax.set_axis_off()
        ax.text(0, 1.162, name, color=INK, weight="bold", fontsize=15, transform=ax.transAxes)
        info = f"平均信号 R² {good.r2.mean():.3f}    ·    " if len(good) else ""
        ax.text(1, 1.162, info + f"有效 {len(good)}/{len(rows)}", color=MID, fontsize=11.5,
                ha="right", transform=ax.transAxes)
        if dgp == "sine":
            context = f"全选 200 个变量 {good.all_selected.sum():.0f} 次，平均误选 {good.fp.mean():.2f} 个"
        else:
            context = f"恰选前四个变量 {good.first4_only.sum():.0f} 次，近常数预测 {good.near_constant.sum():.0f} 次"
        ax.text(0, 1.076, context, color=MID, fontsize=11.5, transform=ax.transAxes)
        ax.axhline(3.82, color=LINE, lw=1.5)
        y = np.arange(10) + (np.arange(10) >= 4) * .6
        for j, pos in enumerate(y, 1):
            ax.text(0, pos, f"X{j}", ha="right", va="center", color=INK, fontsize=11.5)
        for start, title, values, color, fmt in ((.09, "总效应占比", total, BLUE, ".2%"),
                                                 (1.47, "变量召回率", recall, TEAL, ".1%")):
            ax.text(start, -.98, title, color=color, fontsize=12, weight="bold")
            ax.barh(y, 1., height=.44, left=start, color="#EFF3F5")
            ax.barh(y, values, height=.44, left=start, color=color)
            for pos, val in zip(y, values):
                text = format(val, fmt) if np.isfinite(val) else "缺失"
                ax.text(start+1.03, pos, text, va="center", color=INK, fontsize=10.8)
    fig.text(.04, .077, "每段浅色条长代表 100%。总效应计入该变量参与的全部交互，存在重复计入，不能逐项相加。",
             color=MID, fontsize=11)
    fig.text(.04, .035, "变量召回率为输入门后验开启概率严格大于 0.5 的有效拟合占比。分隔线上方为前四个变量，下方为后六个变量。",
             color=MID, fontsize=11)
    save(fig, "recall")


def main():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in FONTS if f in available), None)
    if font is None:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC")
    fits = pd.read_csv(SOURCE / "fits.csv")
    locked = fits.loc[(fits.locked == 1) & fits.stage.isin(["main", "transfer"])]
    paired = pd.read_csv(SOURCE / "paired.csv")
    summary = pd.read_csv(SOURCE / "contrasts.csv", index_col=["contrast", "metric"])
    effects = pd.read_csv(SOURCE / "effects.csv", index_col=["dgp", "variable"])
    with plt.rc_context({"font.family": font, "pdf.fonttype": 42, "axes.unicode_minus": False}):
        for metric in ("fp", "hidden"):
            paired_plot(locked, paired, summary, metric)
        recall_plot(locked, effects)


if __name__ == "__main__":
    main()
