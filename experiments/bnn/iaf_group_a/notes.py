"""Update only this run's sections, saving a merge note for any changed section."""
import os
from pathlib import Path
import tempfile

from .plan import ROOT, RUN, WORK
from ..msi_bnn import common as c


def sections(done):
    m=c.read(ROOT/"manifest.json")
    ok=c.read(ROOT/"accepted.json")
    hw=ok["device"]
    first=c.read(ROOT/"process.json")["started"]
    state=("已核验 55/55，11 个选择记录和最终表格均通过原向量复算。"
           if done else f"本地训练进行中。启动时已核验 {sum(1 for _ in (ROOT/'fits').glob('*/result.json'))}/55，动态进度见下方命令。")
    items={
        "PROJECT":"""沿用原始 200 维输入、原 DSS-LVR 先验与高斯 ELBO，多项式只作难度参照。
本批在联合 Role-Aware IAF 的部分层中使用出边组和阈值归属，考察同序条件下的信号恢复、变量选择、隐藏稀疏性与计算成本。
[模型与配置矩阵](../experiments/bnn/iaf_group_a/flow.py)独立于旧入口。""",
        "THEORY":r"""模型的 U、V、τ 先验、恒等 slab、解码器与似然不变。调整的是联合变分变换。以独立标准正态先验及局部二次代理 $a h u - a^2 c u^2/2$ 为动机，借用全开时的位置 μ 和尺度 σ 写成 $h=μ/σ^2$、$c=σ^{-2}-1$，允许 c 为负。这里的 μ、σ 是该层 MADE 的平移和尺度。

仅 UVT、UTV、TUV 可启用。每层对同一抽样只做一次 MADE，按原坐标生成普通候选 $\bar u=μ+σu$，逐组求 $Δ=\sum(h\bar u-c\bar u^2/2)$。该层共享一个从 0 学习的有符号 λ，$V'=\bar V+λΔ$，$τ'=\bar τ$。以两者的差和 SmoothStep 宽度 2.25 得到 a。取 $D=a^2+(1-a^2)σ^2$，更新 $u'=aμ/D+σu/\sqrt D$，偏置保持普通仿射。λ 为零只取消对 V 的额外平移。

固定原 U 的第一步对 V、τ 仍三角。第二步固定更新后的 V、τ，对原排列中的 U 前缀三角，TUV 所需的原 τ 可由 τ′ 单独恢复。因此整层 logdet 是全部坐标 log σ 的和减去有门权重 log D 之和的一半。复合映射本身无需在同一顺序下三角。逆向先用给定 V′、τ′ 计算门，再按排列逐坐标重建原输入。有门权重用 $(u'-aμ/D)\sqrt D/σ$，还原 V 前从已恢复的 U 重算 Δ，层间逆序。最终密度仅扣一次累计 logdet。

Δ 是学习到的分数。关闭门仅保证该层相应 U 坐标恒等，不保证整个变分后验回到先验。各层从第一次更新共同训练，预热只在似然前向强制门全开，流内和末轮始终取自然门。""",
        "STATE":f"""{state} 本机进程本次启动时间 {first}。工作树提交基点 `{m['head']}`，实际源文件摘要 `{m['source']}`。本轮未上传。

[独立入口](../experiments/bnn/iaf_group_a/control.py)使用 `{hw['executable']}`，Python {hw['python']}，PyTorch {hw['torch']}，CUDA {hw['cuda']}，{hw['device']}，驱动 {hw['driver']}，float32，TF32 关闭。{ok['tests']} 项测试及 11 组 GPU 短测通过。沿用上一批的单通道边界 degree 和验证 A 规则。正弦数据种子 {m['seed']}，验证种子 {m['validation_seed']}。每轮 11 组共用随机流，五个启动独立。

本地 `data/bnn/iaf_group_a/{RUN}/` 内有 source、manifest.json、accepted.json、acceptance.log、pilot.json、train.log 与拟合目录。结果目录 `results/bnn/iaf_group_a/{RUN}/`。在 NFlow 根目录运行 `.\\experiments\\bnn\\iaf_group_a\\status.cmd` 查看进度，同目录 resume.cmd 恢复，recompute.cmd 在完成后复算。""",
        "DECISIONS":"""锚点指定为上批 MLP 20×20、MADE 64×64、G=40,000、预热 225、学习率 0.0003 的全覆盖配置。历史五份开发数据成功 19/20，Best-of-4 均值 0.731428，仅作背景。有效基准为本批 05 组。保持 2,000 步、训练 MC 256、末轮 500 抽，以及预热前后同一 Adam。

固定 11 组、同一份新数据各 5 次启动，共 55 次本地拟合。比较浅层、六层原循环和两种全排列下的指定结构层。只按含噪 A 上合格启动的未舍入 Q 择优，同分选较小编号。先锁定 11 个决定，再用同一批联合抽样评分 B，保留负分及未覆盖配置。""",
        "ONGOING":("本轮表格和复算已完成，待解释实测差异。" if done else "训练进行中，尚无本轮最终结论。")+
            "需结合各自同序对照、λ 与实际修正幅度判断结构层是否有效。09 与 11 同时改变排列和调整位置。五次启动仅刻画这份数据的优化随机性。方案 B 延后，跨数据集推断仍需新数据。"
    }
    if done:
        items["REPORT"]=((ROOT/"summary.md").read_text(encoding="utf8").strip()+
            f"\n\n[本地报告](../results/bnn/iaf_group_a/{RUN}/report.md) · "
            f"[五选一](../results/bnn/iaf_group_a/{RUN}/best_of_5.csv) · "
            f"[16 项对比](../results/bnn/iaf_group_a/{RUN}/contrasts.csv)。"
            "历史 0.731428 来自五份开发数据上的 Best-of-4，未纳入本批对比。")
    return items


def merge(path, name, text, known):
    original=path.read_bytes()
    content=original.decode("utf8")
    nl="\r\n" if "\r\n" in content else "\n"
    begin,end=f"<!-- {RUN} -->",f"<!-- /{RUN} -->"
    block="\n".join([begin,"## 2026-12-24 · 联合 IAF 方案 A","",text.strip(),end]).replace("\n",nl)
    if begin not in content and end not in content and name not in known:
        changed=content+nl*(1 if content.endswith(nl) else 2)+block+nl
    elif content.count(begin)==1 and content.count(end)==1:
        left,right=content.index(begin),content.index(end)+len(end)
        previous=content[left:right]
        if previous==block:
            return c.ident(block)
        if known.get(name)!=c.ident(previous):
            return None
        changed=content[:left]+block+content[right:]
    else:
        return None
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as fp:
        fp.write(changed.encode("utf8"))
        fp.flush()
        os.fsync(fp.fileno())
    tmp=Path(fp.name)
    try:
        if path.read_bytes()!=original:
            return None
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return c.ident(block)


def update(done):
    record=ROOT/"notes.json"
    notes=sections(done)
    known=c.read(record)["blocks"] if record.exists() else {}
    pending={}
    for name,text in notes.items():
        try:
            h=merge(WORK/"codex"/(name+".md"),name,text,known)
        except (OSError,UnicodeError):
            h=None
        if h is None:
            pending[name]=text
        else:
            known[name]=h
    if pending:
        (ROOT/"pending.md").write_text("\n\n".join("## "+k+".md\n\n"+v for k,v in pending.items()),
                                    encoding="utf8")
    c.write(record,dict(done=done,blocks=known,pending=list(pending),updated=c.now()))
