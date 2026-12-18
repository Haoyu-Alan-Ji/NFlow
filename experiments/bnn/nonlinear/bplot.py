"""B1, B3 and Bcheck. Plot completed paired fits without running a model."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from . import study


INK = "#17354e"
MUTED = "#425b6c"
COLORS = dict(zip(study.FIVE, ("#127374", "#3658a7", "#ce6432", "#a04470", "#789633")))


def _load():
    """The fork table contains the two continuations. Check all other rows in situ."""
    blocks = {}
    with (study.RESULT/"B1.csv").open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            k = r["name"], int(r["seed"]), r["method"]
            blocks[k] = dict(test_r2=float(r["test_r2"]), no_path=float(r["no_path"]),
                             all_selected=r["all_selected"] == "True")
    extra = [("sine", s, m) for m in ("fixed_correct", "fixed_wrong",
             "fixed_partial", "fixed_matched", "guided", "random_block", "wrong",
             "estimated", "estimated_wrong", "screen_random") for s in study.FIVE]
    checks = [(name, s, m) for name in ("product_sine", "half_turn") for s in study.THREE
              for m in ("base", "jitter1", "mc1", "wrong", "estimated")]
    for k in extra + checks:
        name, seed, method = k
        r = study.load(*k)
        if method in ("estimated", "fixed_partial", "fixed_matched", "guided"):
            pairs = json.loads(r["start_info"])["pairs"]
            hits = sum(i%2 == 0 and j == i+1 and j < 10 for i, j in pairs)
            if hits != (3 if method == "fixed_partial" else 5):
                raise ValueError(f"Review figure labels for the actual screening hits in {k}")
        fixed = method.startswith("fixed")
        if fixed and "n_selected" in r:
            raise ValueError(f"Unexpected selection statistics for fixed masks in {k}")
        blocks[k] = dict(test_r2=r["test_r2"], no_path=r["diag_empty"][-1],
                         all_selected=r.get("n_selected") == 200,
                         exact=r.get("exact", False))
    return blocks


def _panel(fig, blocks, box, tag, title, note, rows, limits, ticks, stats):
    """The coloured dots share a data seed across conditions. Keep tied dots visible."""
    left, top, width, height = box
    seeds = study.THREE if stats == "check" else study.FIVE
    margin = .14 if stats != "check" else .157
    side = {"fixed": .057, "check": .089, "learn": .112}[stats]
    fig.text(left, top, tag, color="#007575", weight="bold", size=14)
    fig.text(left+.024, top, title, color=INK, weight="bold", size=13)
    fig.text(left, top-.025, note, color=MUTED, size=10)
    ax = fig.add_axes((left+margin, top-height, width-margin-side, height-.074))
    n = len(rows)
    ax.set_ylim(n-.5, -.5)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if not x else f"{x:.1f}"))
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9.5, length=0, pad=5, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", color="#d8e2e6", linewidth=.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#8a9ca7", linewidth=1.)
    heads = {"fixed": [("均值", width-.025)],
             "check": [("均值", width-.063), ("选对", width-.019)],
             "learn": [("均值", width-.091), ("断路", width-.048), ("全选", width-.008)]}[stats]
    for label, x in heads:
        fig.text(left+x, top-.062, label, color=MUTED, size=9.5, ha="center")
    for i, (label, name, method) in enumerate(rows):
        values = [blocks[name, seed, method] for seed in seeds]
        scores = [v["test_r2"] for v in values]
        mean = np.mean(scores)
        y = top-.074 - (i+.5)*(height-.074)/n
        if stats == "check" and i == n//2:
            sep = y+.5*(height-.074)/n
            fig.add_artist(Line2D([left, left+width], [sep, sep], transform=fig.transFigure,
                                  color="#bcced5", linewidth=1))
        fig.text(left, y, label, ha="left", va="center", size=10.3, color=INK)
        metrics = [f"{mean:.3f}"]
        if stats == "learn":
            metrics += [f"{np.mean([v['no_path'] for v in values]):.1%}",
                        f"{sum(v['all_selected'] for v in values)}/{len(seeds)}"]
        elif stats == "check":
            metrics += [f"{sum(v['exact'] for v in values)}/{len(seeds)}"]
        for j, (metric, (_, x)) in enumerate(zip(metrics, heads)):
            fig.text(left+x, y, metric.replace("-", "−"), va="center", ha="center",
                     color=MUTED if j else INK, weight="normal" if j else "bold", size=9.6)
        ax.plot([min(scores), max(scores)], [i, i], color="#bacbd4", lw=1.1, zorder=1)
        ax.scatter(scores, i+np.linspace(-.26, .26, len(seeds)), s=25,
                   color=[COLORS[s] for s in seeds], edgecolors="white", linewidths=.35, zorder=2)
        ax.plot([mean, mean], [i-.32, i+.32], color="#142635", lw=1.7, zorder=3)


def main():
    blocks = _load()
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": True})
    fig = plt.figure(figsize=(15, 10.1), facecolor="white")
    random, paired = (np.mean([blocks["sine", s, m]["test_r2"] for s in study.FIVE])
                      for m in ("fixed", "fixed_correct"))
    fig.text(.035, .948, f"固定真十列时，正确配对起点将正弦交互的平均测试 R² 从 {random:.3f} 提高到 {paired:.3f}", size=18,
             weight="bold", color=INK)
    fig.text(.035, .906, "横轴为末轮测试信号 R²，每个数据种子对应 1,000 个测试样本。各图横轴范围不同。"
             "纵轴为训练条件。", color=MUTED, size=11)
    handles = [Line2D([], [], marker="o", color=c, ms=6, lw=0, label=str(s))
               for s, c in COLORS.items()]
    handles.append(Line2D([], [], marker="|", color="#142635", ms=11, mew=2, lw=0, label="均值"))
    fig.legend(handles=handles, ncol=6, loc="upper right", bbox_to_anchor=(.976,.983),
               frameon=False, handlelength=.9, handletextpad=.36, columnspacing=1., fontsize=10.5)

    def sine(rows):
        return [(label, "sine", method) for label, method in rows]
    _panel(fig, blocks, (.035, .84, .442, .276), "A", "正弦交互 · 何时限制输入",
           "同一随机起点。前三行共用 300 轮全开预热，末行从头屏蔽噪声列。",
           sine([("正常门控，200 列", "base"), ("持续全开，200 列", "all_on"),
                 ("预热后仅开真十列", "true_only"), ("从头仅开真十列", "fixed")]),
           (-.82, .44), [-.8, -.6, -.4, -.2, 0, .2, .4], "fixed")
    _panel(fig, blocks, (.525, .84, .442, .276), "B", "正弦交互 · 从头仅开真十列",
           "隐藏门全开。配对仅决定初始权重，之后所有权重均可学习。",
           sine([("随机起点", "fixed"), ("五对全错", "fixed_wrong"),
                 ("三对正确、两对错配", "fixed_partial"), ("五对全对", "fixed_correct"),
                 ("五对全对，匹配尺度", "fixed_matched")]),
           (-.15, .92), [0, .2, .4, .6, .8], "fixed")
    _panel(fig, blocks, (.035, .48, .442, .355), "C", "正弦交互 · 全部 200 列均可学习",
           "正常门控。训练分箱在五个种子上均找对五对，未固定或删除输入。",
           sine([("随机基准", "base"), ("真十列，随机方向", "random_block"),
                 ("真十列，循环错配", "wrong"), ("筛出列，随机起点", "screen_random"),
                 ("筛出列，随机错配", "estimated_wrong"), ("筛出配对起点", "estimated"),
                 ("筛出配对并引导初始门", "guided")]),
           (-.84, .075), [-.8, -.6, -.4, -.2, 0], "learn")
    labels = [("基准", "base"), ("微扰", "jitter1"), ("换抽样流", "mc1"),
              ("错配", "wrong"), ("筛出配对", "estimated")]
    _panel(fig, blocks, (.525, .48, .442, .355), "D", "乘积加正弦与半频正弦 · 正常门控",
           "全部 200 列可学习。仅用 561–563。微扰和更换抽样流各取第一组。",
           [(family+"  ·  "+label, name, method)
            for family, name in (("乘积加正弦", "product_sine"), ("半频正弦", "half_turn"))
            for label, method in labels], (-.04, 1.), [0, .2, .4, .6, .8, 1.], "check")
    fig.text(.035, .052, "固定门条件不评变量选择。断路为 500 个末轮抽样中没有完整输入至输出路径的比例，"
             "再按种子平均。全选和选对分别统计选中全部 200 列、恰好选中真十列的拟合次数。", color=MUTED, size=10)
    fig.text(.035, .023, "匹配尺度指首层线性和的总体方差与随机起点相同。引导初始门仅调整变分中心。"
             "半频正弦指标准化的 sin(T/2)，其中 T 是一对输入的乘积。", color=MUTED, size=10)
    study.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(study.FIG/"B.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
