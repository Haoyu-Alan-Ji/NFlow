"""Five restarts on one dataset. Freeze all choices on noisy A before opening B.

After the training callback, replay the scalar results from saved arrays (CPU only):
    python -B -X utf8 -m experiments.bnn.iaf_group_a.analysis RUN_ID
"""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from ..msi_bnn import common as c


IDS = tuple(f"{i:02}" for i in range(1, 12))
# Positive, negative, [negative, positive] coefficients, in the prespecified order.
CONTRASTS = (
    ("末层调整", "02", "01"), ("末层调整", "04", "03"),
    ("末层调整", "06", "05"), ("末层调整", "08", "07"),
    ("普通层排列", "07", "05"), ("普通层排列", "10", "05"),
    ("末层调整下的排列", "08", "06"), ("交替与普通", "09", "07"),
    ("交替与末层", "09", "08"), ("连续与普通", "11", "10"),
    ("整套设计", "09", "11"), ("相对各自普通对照的差中差", "09", "07", "11", "10"),
    ("浅层与锚点", "02", "05"), ("浅层与末层调整", "02", "06"),
    ("浅层与锚点", "04", "05"), ("浅层与末层调整", "04", "06"),
)
HEAD = ("name", "id", "orders", "structured", "seed")
METRICS = ("r2", "mse", "b_error", "fp", "fn", "tp", "tn", "tpr", "fpr", "first4_recall",
           "last6_recall", "n_selected", "selected_inputs", "x_open", "h1", "h2", "hidden_open",
           "h1_selected", "h2_selected", "network_density", "dparam", "path_density", "no_path")
PICKED = ("rep", "q_a", *METRICS, "train_s", "wall_s", "peak_gpu_mb", "key")
DELTA = ("r2", "mse", "fp", "fn", "hidden_open", "path_density", "no_path", "train_s",
         "wall_s", "total_wall_s", "max_peak_gpu_mb", "n")
EMPTY = "—"


def validation(pred, y, train_y):
    """As in msi_bnn.evaluation.judge, use float64 and population SD."""
    p, y, train_y = (np.asarray(a, dtype=np.float64) for a in (pred, y, train_y))
    baseline = float(np.square(y - train_y.mean()).sum())
    if p.shape != y.shape or not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Invalid validation vectors or constant baseline")
    if not np.isfinite(p).all():
        return dict(success=False, reason="nonfinite_A", a_baseline=baseline,
                    a_sse=None, a_sd=None, q_a=None)
    sse = float(np.square(y - p).sum())
    sd = float(p.std(ddof=0))
    reasons = []
    if sd < 1e-4:
        reasons.append("near_constant")
    if sse >= baseline:
        reasons.append("not_better_than_train_mean")
    return dict(success=not reasons, reason="+".join(reasons), a_baseline=baseline, a_sse=sse,
                a_sd=sd, q_a=1 - sse/baseline)


def choose(rows):
    """Only the A-stage records and paired repeat numbers enter this comparison."""
    if sorted(x["rep"] for x in rows) != [1, 2, 3, 4, 5]:
        raise ValueError("Need exactly five terminal repeats")
    ok = [r for r in rows if r["success"]]
    if any(not math.isfinite(r["q_a"]) for r in ok):
        raise ValueError("Invalid A score")
    return min(ok, key=lambda r: (-r["q_a"], r["rep"]), default=None)


def _read_a(root):
    plan = c.read(root / "manifest.json")
    if "contrast_order" in plan and c.ident(plan["contrast_order"]) != c.ident(CONTRASTS):
        raise ValueError("The fixed comparison order changed")
    rows, records, starts, settings = [], {}, {}, {}
    with np.load(root / "dataset.npz", allow_pickle=False) as data:
        y, ay = data["y"], data["ay"]
    if y.shape != (4000,) or ay.shape != (1000,) or len(plan["tasks"]) != 55:
        raise ValueError("Wrong dataset or task count")
    for t in plan["tasks"]:
        key, cfg, u = t["key"], t["cfg"], t["unit"]
        i, rep = cfg["id"], u["rep"]
        if (i not in IDS or key in records or starts.setdefault(rep, u) != u
                or settings.setdefault(i, cfg) != cfg):
            raise ValueError("Inconsistent settings, seeds or repeated fit")
        folder = root / "fits" / key
        r = c.read(folder / "result.json")
        if any(r[k] != t[k] for k in ("key", "unit", "cfg")):
            raise ValueError("Unmatched terminal fit " + key)
        records[key] = r
        if r["nonfinite"] is True and r["reason"]:
            v = dict(success=False, reason=r["reason"], q_a=None,
                     a_sse=None, a_sd=None, a_baseline=None)
        else:
            if r["nonfinite"] is not False or r["steps"] != 2000 or r["draws"] != 500:
                raise ValueError("Unfinished fit " + key)
            with np.load(folder / "final.npz", allow_pickle=False) as f:
                xi, logq = f["xi"], f["logq"]
                if (xi.shape != (500, 4703) or logq.shape != (500,)
                        or not np.isfinite(xi).all() or not np.isfinite(logq).all()):
                    raise ValueError("Invalid terminal samples labeled finite " + key)
                v = validation(f["pred_a"], ay, y)
        rows.append(dict(id=i, rep=rep, key=key, **v))
    if len({u["seed"] for u in starts.values()}) != 1:
        raise ValueError("Expected a shared dataset")
    choices = []
    for i in IDS:
        group = [r for r in rows if r["id"] == i]
        winner = choose(group) or {}
        choices.append(dict(id=i, n=sum(r["success"] for r in group), rep=winner.get("rep"),
                            key=winner.get("key"), q_a=winner.get("q_a")))
    lock = dict(run_id=plan["run_id"], choices=choices, validation_sha256=c.ident(rows))
    return rows, records, lock


def signal(pred, truth):
    p, f = np.asarray(pred, dtype=float), np.asarray(truth, dtype=float)
    if p.shape != f.shape or not np.isfinite(p).all() or not np.isfinite(f).all():
        return dict(r2=None, mse=None, b_error="invalid_B")
    sst = float(np.square(f-f.mean()).sum())
    sse = float(np.square(p-f).sum())
    if sst <= 0 or not math.isfinite(sst) or not math.isfinite(sse):
        return dict(r2=None, mse=None, b_error="invalid_B_score")
    return dict(r2=1-sse/sst, mse=sse/len(f), b_error="")


def structure(active):
    if active.shape != (500, 240) or active.dtype != np.bool_:
        raise ValueError("Expected the 500 joint event vectors")
    pip = active.mean(axis=0)
    sel = pip > .5
    x, h1, h2 = (v.sum(axis=1) for v in np.split(active, [200, 220], axis=1))
    nx, n1, n2 = (int(v.sum()) for v in np.split(sel, [200, 220]))
    tp, fp = int(sel[:10].sum()), int(sel[10:200].sum())
    paths = x*h1*h2
    return pip, dict(
        tp=tp, fp=fp, tn=190-fp, fn=10-tp, tpr=tp/10, fpr=fp/190, n_selected=nx,
        first4_recall=float(sel[:4].mean()), last6_recall=float(sel[4:10].mean()),
        selected_inputs=(1+np.flatnonzero(sel[:200])).tolist(), x_open=float(x.mean()),
        h1=float(h1.mean()), h2=float(h2.mean()), hidden_open=float((h1+h2).mean()),
        h1_selected=n1, h2_selected=n2, network_density=float((x*h1+h1*h2+h2).mean()/4420),
        dparam=(nx*n1+n1*n2+n2)/4420, path_density=float(paths.mean()/80000),
        no_path=float((paths == 0).mean()))


def _save_npz(path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, **arrays)
    Path(f.name).replace(path)


def _score(root, rows, records, lock, predict):
    # Opening B and computing structural statistics are both downstream of the immutable lock.
    if c.read(root / "selection.json") != lock:
        raise ValueError("Selection changed after locking A")
    selected = {s["key"] for s in lock["choices"]}
    with np.load(root / "dataset.npz", allow_pickle=False) as d:
        bf = d["bf"]
        bx = d["bx"] if predict is not None else None
    if bf.shape != (1000,):
        raise ValueError("Expected 1000 signal values")
    for a in rows:
        key = a["key"]
        folder = root / "fits" / key
        meta = records[key]
        cfg = meta["cfg"]
        r = dict(name=cfg["name"], id=a["id"], orders=" ".join(cfg["orders"]),
                 structured=cfg["structured"], seed=meta["unit"]["seed"], rep=a["rep"])
        r.update(a, best_of_5=key in selected)
        r["failure_step"] = meta.get("failure_step")
        r.update({k: meta[k] for k in ("steps", "draws", "nonfinite", "train_s", "wall_s", "peak_gpu_mb")})
        r.update(dict.fromkeys(METRICS))
        if not meta["nonfinite"]:
            with np.load(folder / "final.npz", allow_pickle=False) as f:
                xi, active = f["xi"], f["active"]
            events = np.concatenate((xi[:, 4461:4661] > xi[:, 4701:4702],
                                     xi[:, 4661:4701] > xi[:, 4702:4703]), axis=1)
            if not np.array_equal(active, events):
                raise ValueError("Event and draw mismatch " + key)
            pip, stats = structure(active)
            r.update(stats)
            path = folder / "readout.npz"
            if predict is not None and not path.exists():
                arrays = dict(pip=pip)
                if a["success"]:
                    arrays["pred_b"] = np.asarray(predict(xi, bx))
                _save_npz(path, **arrays)
            with np.load(path, allow_pickle=False) as f:
                if not np.array_equal(f["pip"], pip):
                    raise ValueError("PIP mismatch " + key)
                if a["success"]:
                    r.update(signal(f["pred_b"], bf))
        yield r


def _summary(rows, choices):
    best = []
    for pick in choices:
        group = [r for r in rows if r["id"] == pick["id"]]
        chosen = next((r for r in group if r["best_of_5"]), {})
        values = [r["r2"] for r in group if r["success"] and r["r2"] is not None]
        row = {k:group[0][k] for k in HEAD}
        row.update({k:chosen.get(k) for k in PICKED})
        row.update(n=pick["n"], planned=5, covered=bool(chosen), scored_n=len(values),
                   success_r2=math.fsum(values)/len(values) if values else None,
                   success_r2_min=min(values, default=None), success_r2_max=max(values, default=None),
                   total_train_s=math.fsum(r["train_s"] for r in group),
                   total_wall_s=math.fsum(r["wall_s"] for r in group),
                   max_peak_gpu_mb=max(r["peak_gpu_mb"] for r in group))
        best.append(row)
    return best


def differences(best, rows):
    table = {r["id"]: r for r in best}
    paired = {(r["id"], r["rep"]):r["r2"] for r in rows if r["success"] and r["r2"] is not None}
    for question, *ids in CONTRASTS:
        coeff = (1, -1, -1, 1)[:len(ids)]
        code = "−".join(ids)
        if len(ids) == 4:
            code = f"({ids[0]}−{ids[1]})−({ids[2]}−{ids[3]})"
        block = [table[i] for i in ids]
        outcome = ("未覆盖" if any(not b["covered"] for b in block) else
                   "B 评分异常" if any(b["b_error"] for b in block) else "可比较")
        line = dict(question=question, contrast=code, status=outcome,
                    ids=ids, selected_reps=[b["rep"] for b in block])
        for k in DELTA:
            line["delta_"+k] = (None if any(b[k] is None for b in block) else
                                math.fsum(w*b[k] for w,b in zip(coeff, block)))
        same = [j for j in range(1,6) if all((i,j) in paired for i in ids)]
        ds = [math.fsum(w*paired[i,j] for i,w in zip(ids, coeff)) for j in same]
        line.update(common_n=len(ds), common_reps=same, common_differences=ds,
                    common_mean=math.fsum(ds)/len(ds) if ds else None)
        yield line


def _csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k:json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (list,dict))
                         else v for k,v in r.items()})
    return buf.getvalue()


def _fmt(n, spec=".4f"):
    return EMPTY if n is None else format(n, spec)


def _report(root, lock, rows, best, contrasts, diagnostics):
    run = lock["run_id"]
    index = {b["id"]:b for b in best}
    anchor = index["05"]
    failures = Counter(r["reason"] for r in rows if not r["success"])
    missing = [f"{r['id']} 组第 {r['rep']} 次" for r in rows if r["b_error"]]
    n = sum(b["n"] for b in best)
    covered = sum(b["covered"] for b in best)
    costs = math.fsum(b["total_wall_s"] for b in best)
    def show(i):
        b = index[i]
        return f"{i} 组成功 {b['n']}/5，择优 R² {_fmt(b['r2'])}"
    totals = (f"55 次训练中 {n} 次通过 A，{covered}/11 个配置可选出一次启动，"
              f"B 评分异常 {len(missing)} 次。拟合计时共 {costs/60:.1f} 分钟。")
    limits = ("同一份数据上的五次启动只刻画优化随机性。B 用于本批探索，"
              "跨数据集表现须另行验证。成功次数只说明本批启动的稳定性。")
    comparisons = []
    for t in contrasts[:4]:
        if t["delta_r2"] is None:
            comparisons.append(t["contrast"]+" 无法比较")
        else:
            comparisons.append(f"{t['contrast']} 为 {t['delta_r2']:+.5f}")
    last = "同序末层改动的择优 R² 差分别为 " + "、".join(comparisons) + "。"
    if not covered:
        last = "全部配置均未覆盖，无法比较择优结果。"
    extra = next(t for t in contrasts if len(t["ids"]) == 4)
    joint = ("09 与 11 同时改变了排列和结构层位置。各自减同序普通对照后的 R² 差中差为 "
             + _fmt(extra["delta_r2"],"+.5f") + "，不能单独归因于更新位置。")
    cost = (f"06 相对 05 的平均开启隐藏节点差 {_fmt(contrasts[2]['delta_hidden_open'],'+.2f')}，"
            f"漏选数差 {_fmt(contrasts[2]['delta_fn'],'+.0f')}，"
            f"入选训练耗时差 {_fmt(contrasts[2]['delta_wall_s'],'+.1f')} 秒。")
    if contrasts[2]["delta_fn"] is None:
        cost = ""
    memo = (f"[联合 IAF 方案 A 结果](../results/bnn/iaf_group_a/{run}/report.md) · "
            f"批次 `{run}` · 正弦数据种子 {anchor['seed']}。{totals}本批{show('05')}。"
            f"{last}{cost}{joint}{limits}\n")
    report = [
        "# DSS-LVR BNN 联合 IAF 方案 A",
        f"本地批次 `{run}` · 正弦交互数据种子 {anchor['seed']} · 同批对照为 05 组",
        "[11 个配置](best_of_5.csv) · [55 次启动](runs.csv) · [预设对比](contrasts.csv)",
        totals+"本批"+show("05")+"。"+last+cost,
        limits+"上批五份数据的 Best-of-4 均值 0.731428 仅供追溯，未进入本批差值。",
        "## 五次启动的择优结果",
        "同一份训练集含 4,000 行，含噪验证集 A 和留出信号集 B 各 1,000 行。"
        "每次最多 2,000 步，预热 225 步，MC 256，Adam 学习率 0.0003，全局梯度上限 40,000。"
        "各配置只用通过有限值、预测标准差和 SSE 检查的启动，按 A 的未舍入 Q 取最大值，同分取较小编号。"
        "锁定后使用同一组 500 抽计算 B 信号 R²，保留负分。均值和范围只计 B 有效的成功启动。"
        "未覆盖或异常记为“—”。耗时为入选拟合 / 五次合计的秒数，显存为五次最大分配量。",
    ]
    table = ["| 配置 | ID | 成功 | 入选 | A 的 Q | B 的 R² | 成功均值 [最小, 最大] | FP / FN | 隐层 1 / 2 | 路径密度 | 耗时 | MiB |",
             "|---|---|---:|---:|---:|---:|---|---|---|---:|---|---:|"]
    for b in best:
        score = (_fmt(b["success_r2"])+" ["+_fmt(b["success_r2_min"])+", "+_fmt(b["success_r2_max"])+"]"
                 if b["scored_n"] else EMPTY)
        table.append(f"| {b['name']} | {b['id']} | {b['n']}/5 | {b['rep'] or EMPTY} | {_fmt(b['q_a'])} | "
                     f"{_fmt(b['r2'])} | {score} | {_fmt(b['fp'],'d')} / {_fmt(b['fn'],'d')} | "
                     f"{_fmt(b['h1'],'.2f')} / {_fmt(b['h2'],'.2f')} | {_fmt(b['path_density'],'.5f')} | "
                     f"{_fmt(b['wall_s'],'.1f')} / {b['total_wall_s']:.1f} | {b['max_peak_gpu_mb']:.0f} |")
    report.extend(["\n".join(table),
                   "输入编号从 1 起。PIP 为 500 抽中 V 严格超过对应阈值的比例，严格大于 0.5 才入选。"
                   "边密度和路径密度按联合抽样平均，参数密度按 PIP 入选节点计算。均排除偏置。"
                   "结构开启、路径可用与实际函数依赖是不同概念。细项见配置表。",
                   "## 预设比较",
                   "主列按每个配置各自由 A 选中的启动计算，方向为左减右。正的 FN 差表示漏选增加，"
                   "负的秒数差表示节省时间。最右列是相同启动编号均成功且 B 有效时的平均配对差。"
                   "03、04 的最后两层均为 TUV。"+joint])
    table = ["| 问题 | 对比 | ΔR² | ΔFP | ΔFN | Δ隐藏数 | Δ路径密度 | Δ秒 | 共同启动数 / 平均 ΔR² |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for t in contrasts:
        dr = (_fmt(t["delta_r2"],"+.5f") if t["status"]=="可比较" else "无法比较，"+t["status"])
        vals = [_fmt(t["delta_"+k], fmt) for k,fmt in
                (("fp","+.0f"),("fn","+.0f"),("hidden_open","+.2f"),("path_density","+.5f"),("wall_s","+.1f"))]
        table.append("| "+" | ".join([t["question"],t["contrast"],dr,*vals,
                                     f"{t['common_n']} / {_fmt(t['common_mean'],'+.5f')}"])+" |")
    report.extend(["\n".join(table),"## 结构层与异常"])
    traces = []
    for b in best:
        if b["structured"] and b["key"]:
            final = [p for p in diagnostics[b["key"]] if p["step"]==2000]
            if sorted(p["layer"] for p in final) != sorted(b["structured"]):
                raise ValueError("Missing terminal structure diagnostics " + b["key"])
            entries = [f"层 {p['layer']}（{p['lam']:+.4g}，{p['delta_rms']:.4g}，{p['shift_rms']:.4g}）"
                       for p in final]
            traces.append(f"- {b['id']} 组第 {b['rep']} 次启动，"+"、".join(entries))
    if traces:
        report.append("以下为入选训练末轮的 λ、组分数 Δ 的 RMS、实际修正 λΔ 的 RMS。"
                      "λ 从零起步，非零修正仅说明该分支产生作用。分时点读数保留于拟合目录的 result.json。")
        report.append("\n".join(traces))
    else:
        report.append("含结构层的配置均未覆盖，无法报告入选训练的末轮修正量。")
    report.append("A 未通过原因包括 "+"、".join(f"`{k}` {v} 次" for k,v in failures.items())+"。"
                  if failures else "所有启动均通过 A。")
    if missing:
        report.append("B 评分异常的启动为"+"、".join(missing)+"。保留原选择和结构统计，无替换。")
    report.extend(["## 本地复算",
                   f"在仓库根目录执行以下命令。原始 A/B 向量、锁定选择和逐次记录在 `data/bnn/iaf_group_a/{run}/`。"
                   f"复算只读核对 `results/bnn/iaf_group_a/{run}/` 中的表格和报告。",
                   "```powershell\n.\\experiments\\bnn\\iaf_group_a\\recompute.cmd\n```",
                   f"激活原环境后也可以使用 `python -B -X utf8 -m experiments.bnn.iaf_group_a.analysis {run}`。"])
    return "\n\n".join(report)+"\n", memo


def _compile(root, predict=None):
    a, records, lock = _read_a(root)
    if predict is not None:
        c.write(root/"selection.json", lock, immutable=True)
    rows = list(_score(root, a, records, lock, predict))
    best = _summary(rows, lock["choices"])
    contrasts = list(differences(best, rows))
    report, memo = _report(root, lock, rows, best, contrasts,
                           {k:v["diagnostics"] for k,v in records.items()})
    files = {"best_of_5.csv":_csv(best), "runs.csv":_csv(rows),
             "contrasts.csv":_csv(contrasts), "report.md":report}
    stats = dict(ok=True, runs=len(rows), selections=len(best), contrasts=len(contrasts),
                 covered=sum(r["covered"] for r in best), b_errors=sum(bool(r["b_error"]) for r in rows),
                 successes=sum(r["success"] for r in rows), nonfinite=sum(r["nonfinite"] for r in rows))
    logs = [dict(id=r["id"],rep=r["rep"],key=r["key"],best_of_5=r["best_of_5"],**p)
            for r in rows for p in records[r["key"]]["diagnostics"]]
    if logs:
        files["diagnostics.csv"]=_csv(logs)
        files["report.md"] += ("\n[各结构层的分时点读数](diagnostics.csv)包括未入选的启动。"
                             "step 为已完成的更新数，末轮用同一批 500 抽，其他时点用下一次更新的训练抽样。\n")
    return files, memo, stats


def _atomic(path, text):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as h:
        h.write(text.encode("utf8"))
    Path(h.name).replace(path)


def finish(root, out, predict):
    """Lock A, score B once per success, then independently re-read all arrays and outputs."""
    root, out = Path(root), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    files, memo, _ = _compile(root, predict)
    for name, text in files.items():
        _atomic(out/name, text)
    _atomic(root/"summary.md", memo)
    receipt = recompute(root, out)
    c.write(root/"recomputed.json", receipt)
    return receipt


def recompute(root, out):
    """Read-only. No model construction, no CUDA, no writes and no fallback selection."""
    root, out = Path(root), Path(out)
    files, memo, stats = _compile(root)
    for name, text in files.items():
        if (out/name).read_bytes() != text.encode("utf8"):
            raise ValueError("Recomputation mismatch in " + name)
    if (root/"summary.md").read_bytes() != memo.encode("utf8"):
        raise ValueError("Recomputation mismatch in summary.md")
    return dict(stats, files={name:c.sha(out/name) for name in files})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_id")
    run = p.parse_args().run_id
    receipt = recompute(Path("data/bnn/iaf_group_a")/run, Path("results/bnn/iaf_group_a")/run)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
