"""Inspect the managed U initialization experiment and collect only independently recomputed results."""
import argparse
import base64
import csv
import hashlib
import io
import gzip
import math
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from . import CPU, RUN, REMOTE, design as d, selection
from .deploy import LOCAL
from ..msi_bnn.client import msi_host
from ..msi_bnn.common import ident, now, read, sha, write

WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / "results/bnn/u_init" / RUN
MODULE = "experiments.bnn.u_init."


def _save_new(path, raw):
    """Publish only to an empty name, including when two status queries overlap."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
    tmp = Path(f.name)
    try:
        os.link(tmp, path)
    except FileExistsError:
        if sha(path) != sha(tmp):
            raise FileExistsError(f"保留本机已有的不同文件 {path}")
    finally:
        tmp.unlink(missing_ok=True)


def _group(row):
    return (row["cohort"], row["scenario"], row["config_id"], int(row["data_seed"]))


def _table(files, name):
    stream = io.BytesIO(files[name])
    if name.endswith(".gz"):
        stream = gzip.GzipFile(fileobj=stream)
    with io.TextIOWrapper(stream, encoding="utf8", newline="") as text:
        yield from csv.DictReader(text)


def _number(value):
    if value == "":
        return None
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("缺失的分数必须留空")
    return v


def _rebuild(files, configs, decisions, summary):
    """Reconstruct training keys and development rankings just from the exported A fields."""
    runs = {}
    for row in _table(files, "runs.csv"):
        k = (_group(row), int(row["r"]))
        if k in runs:
            raise ValueError("重复的启动")
        runs[k] = row
    rows = []
    for stage in d.STAGES:
        plan = selection.plan(stage, rows)
        if any(plan[k] != configs[stage][k] for k in ("configs", "counts")):
            raise ValueError("按开发 A 重建的阶段配置不同 "+stage)
        for t in plan["tasks"]:
            row = runs.pop((_group(t), t["r"]), None)
            if (row is None or row["stage"] != stage or int(row["endpoint"]) != t["endpoint"]
                    or int(row["run_seed"]) != t["run_seed"]):
                raise ValueError("启动键或阶段不符")
            rows.append(dict(t, steps=int(row["steps"]), numeric_failure=row["numeric_failure"],
                             **{k: _number(row[k]) for k in ("mse_a", "q_a", "a_sd", "a_r2")}))
    if (runs or len(rows) != 2075 or decisions != plan["decisions"] or
            summary["numeric_failures"] != sum(bool(r["numeric_failure"]) for r in rows)):
        raise ValueError("开发锁定、数值异常或正式启动数不符")
    return rows


def _check_locks(files, rows):
    """Verify all A masks against unrounded scores without retaining the entire subset table."""
    groups = {}
    winners = {}
    for group, starts in selection.groups(rows):
        k = _group(group)
        order = sorted((t for t in starts if t["scorable"]), key=lambda t:(t["mse_a"], t["r"]))
        groups[k] = (order, bytearray(1 << len(starts)))
    if Counter(k[0] for k in groups) != {"dev":95, "confirm":160}:
        raise ValueError("开发或确认组数不符")
    for row in _table(files, "selection.csv.gz"):
        k = _group(row)
        mask = int(row["mask"])
        if k not in groups:
            raise ValueError("未知 A 选择组")
        order, seen = groups[k]
        if (not 0 < mask < len(seen) or mask.bit_count() != int(row["k"])
                or (k[0] == "dev" and mask != 31) or seen[mask]):
            raise ValueError("重复或无效的启动子集")
        seen[mask] = 1
        chosen = next((t for t in order if mask & (1 << t["r"])), {})
        r = int(row["r"]) if row["r"] else None
        if (r != chosen.get("r") or _number(row["mse_a"]) != chosen.get("mse_a")
                or _number(row["q_a"]) != chosen.get("q_a")
                or row["a_valid"] != str(chosen.get("a_valid", False))):
            raise ValueError("子集与 A 最小误差选择不符")
        if mask in (31, 1023):
            winners[k, mask] = r
    if any(sum(seen) != (1 if k[0]=="dev" else 1023) for k, (_, seen) in groups.items()):
        raise ValueError("开发或确认的子集不完整")
    for row in _table(files, "winners.csv"):
        k = _group(row)
        mask = int(row["mask"])
        r = int(row["r"]) if row["r"] else None
        if ((k, mask) not in winners or winners.pop((k, mask)) != r
                or row["mode"] != {31:"first5", 1023:"best10"}[mask]):
            raise ValueError("前五或十选一与 A 锁定不符")
    if winners:
        raise ValueError("缺失前五或十选一胜者")
    return {key[:3] for key in groups}


def _denominators(files, designs, summary):
    expected = {}
    budget = {}
    for design in designs:
        if design[0] == "dev":
            modes = dict(single=25, first5=5)
        else:
            modes = dict(single=100, first5=10, best10=10, enum5=2520)
            for k in range(1, 11):
                budget[design, k] = 10*math.comb(10, k)
        for label, n in modes.items():
            expected[design, label] = n
    for table, column, targets in ((_table(files, "overview.csv"), "mode", expected.copy()),
                                   (summary["overview"], "mode", expected),
                                   (_table(files, "k_summary.csv"), "k", budget)):
        for row in table:
            key = (row["cohort"], row["scenario"], row["config_id"])
            mode = int(row[column]) if column == "k" else row[column]
            n = targets.pop((key, mode), None)
            if (n != int(row["planned_n"]) or
                    not 0 <= int(row["corrected_n"]) <= int(row["success_n"]) <= n):
                raise ValueError("概览或预算表的确认分母或成功次数不符")
        if targets:
            raise ValueError("缺少概览或预算记录")


def _check_tables(files, receipt):
    summary = json.loads(files["summary.json"])
    configs = json.loads(files["configurations.json"])
    decisions = json.loads(files["decisions.json"])
    if (summary["run_id"] != RUN or summary["revision"] != receipt["revision"]
            or ident(decisions) != receipt["frozen_sha"] or set(configs) != set(d.STAGES)
            or receipt["files"]["selection.csv.gz"] != receipt["selection_sha"]
            or (summary["runs"], summary["groups"], summary["subsets"]) != (2075, 255, 163680)
            or (receipt["fits"], receipt["groups"], receipt["subsets"]) != (2075, 255, 163680)
            or not files["report.md"].decode("utf8").strip() or not files["memory.md"].decode("utf8").strip()):
        raise ValueError("批次、选择锁定或汇总分母不一致")
    rows = _rebuild(files, configs, decisions, summary)
    designs = _check_locks(files, rows)
    _denominators(files, designs, summary)


def incoming(payload, revision):
    from .status import COMPACT, REQUIRED
    raw = base64.b64decode(payload, validate=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = set(z.namelist()) - {"complete.json"}
        if (not REQUIRED <= names <= COMPACT or "complete.json" not in z.namelist()
                or len(z.namelist()) != len(names)+1
                or sum(x.file_size for x in z.infolist()) > 512_000_000
                or any(x.file_size > 128_000_000 for x in z.infolist())):
            raise ValueError("结果包文件名或大小异常")
        doc = json.loads(z.read("complete.json"))
        if (doc["run_id"] != RUN or doc["revision"] != revision or doc["recomputed"] is not True
                or set(doc["files"]) != names):
            raise ValueError("批次、版本或独立复算回执不符")
        files = {name: z.read(name) for name in sorted(names)}
    if any(hashlib.sha256(data).hexdigest() != doc["files"][name] for name, data in files.items()):
        raise ValueError("远程文件摘要不符")
    _check_tables(files, doc)
    receipt = LOCAL / "received.json"
    try:
        if ((receipt.exists() and read(receipt) != doc) or
                any((RESULT/name).exists() and sha(RESULT/name) != doc["files"][name] for name in files)):
            raise FileExistsError("本机文件不同")
        for name, content in files.items():
            if not (RESULT/name).exists():
                _save_new(RESULT/name, content)
            if sha(RESULT/name) != doc["files"][name]:
                raise FileExistsError(name)
        write(receipt, doc, True)
    except FileExistsError:
        pending = LOCAL / "pending-results.zip"
        _save_new(pending, raw)
        raise FileExistsError(f"已保留本机不同内容，待合并包见 {pending}") from None
    return doc


def update_notes(doc):
    """Append a verified result once. Existing user edits always take precedence."""
    tag, end = f"<!-- {RUN}-verified -->", f"<!-- /{RUN}-verified -->"
    loc = f"../results/bnn/u_init/{RUN}"
    label = "CPU 独立复现 · " if CPU else ""
    link = f"[{label}首层 U 初始化与高维十启动报告]({loc}/report.md)"
    memory = (RESULT / "memory.md").read_text(encoding="utf8").strip()
    decisions = read(RESULT/"decisions.json")
    summary = read(RESULT/"summary.json")
    signals = [line for line in memory.splitlines()
               if not line.lstrip().startswith("|") and any(key in line for key in ("候选", "ΔC_H", "H1", "H2"))]
    blocks = {
        "STATE": (f"{link}已在 MSI 独立复算并回传。{doc['fits']} 次正式启动，"
                  f"开发 95 组、独立确认 160 组，核对了 {doc['subsets']:,} 个非空确认子集。"
                  f"数值失败 {summary['numeric_failures']} 次。完成时间 {doc['finished']}。"
                  f"源码摘要 {doc['revision']}。未同步 GitHub。"),
        "REPORT": (f"{link} · [逐次结果]({loc}/runs.csv) · [固定前五和十选一]({loc}/winners.csv) · "
                   f"[开发选择]({loc}/decisions.json) · [配对差]({loc}/paired.csv) · "
                   f"[预算曲线]({loc}/k_summary.csv)\n\n" + memory),
        "ONGOING": (f"{link}已回传。开发 A 选出 {decisions['u4']}、{decisions['u_star']} 和 "
                    f"{decisions['l_star']}。以下观察限于 10 份独立确认数据。\n\n"
                    + "\n\n".join(signals)
                    + "\n\n候选发现、同抽开门与真实交互恢复需分别判断。是否继续研究联合初始化仍待决定。"),
    }
    receipt = LOCAL / "notes.json"
    conflicts = []
    for name, body in blocks.items():
        path = WORK / "codex" / (name+".md")
        mark = f"{tag}\n## {doc['finished'][:10]} · {label}首层 U 初始化与十启动回传\n\n{body}\n{end}"
        raw = path.read_bytes() if path.is_file() else b""
        text = raw.decode("utf8").replace("\r\n", "\n")
        if mark in text:
            continue
        if (not raw or tag in text or end in text or receipt.exists() or "<<<<<<<" in text
                or path.read_bytes() != raw):
            conflicts.append(name)
            _save_new(LOCAL / ("pending-"+name+".md"), (mark+"\n").encode())
            continue
        newline = "\r\n" if b"\r\n" in raw else "\n"
        suffix = ("\n" if raw.endswith(b"\n") else "\n\n") + mark + "\n"
        with path.open("ab") as f:
            f.write(suffix.replace("\n", newline).encode())
    if conflicts:
        print("已有人工修改，保留原文。待合并文件", LOCAL, conflicts)
        return False
    if not receipt.exists():
        write(receipt, dict(updated=now(), files=list(blocks), run_id=RUN), True)
    return True


def request(action, session):
    if action not in ("status", "recover"):
        raise ValueError(action)
    if session:
        rc = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", MODULE+"deploy", action],
                            cwd=WORK, stdout=subprocess.DEVNULL).returncode
        if rc and not (LOCAL / (action+".done")).exists():
            raise RuntimeError("当前部署连接已断开")
        return rc, (LOCAL / (action+".output")).read_text(encoding="utf8")
    target = "status --collect" if action == "status" else "schedule recover"
    mode = "NFLOW_U_CPU=1 " if CPU else ""
    command = (f"""bash -lc 'umask 077 && cd "$HOME/{REMOTE}/src" && source ../activate.sh """
               f"""&& {mode}python -Bu -m {MODULE}{target}'""")
    proc = subprocess.run(["ssh.exe", "-T", "-o", "StrictHostKeyChecking=yes", "-o",
                           "ConnectTimeout=25", msi_host(), command], stdout=subprocess.PIPE)
    return proc.returncode, proc.stdout.decode("utf8", "replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    connected = os.getenv("NFLOW_UINIT_SESSION") == RUN or (CPU and os.getenv("NFLOW_UCPU_SESSION") == RUN)
    parser.add_argument("--session", action="store_true", default=connected)
    parser.add_argument("--recover", action="store_true", help="resume gaps only")
    args = parser.parse_args()
    if args.recover:
        rc, msg = request("recover", args.session)
        print(msg)
        return rc
    rc, msg = request("status", args.session)
    human, sep, rest = msg.partition("NFLOW_STATUS:")
    print(human.rstrip())
    if rc or not sep:
        print("连接或调度状态异常，不能确认整批完成。")
        return rc or 2
    meta, _, payload = rest.partition("NFLOW_BUNDLE:")
    state = json.loads(meta)
    revision = read(LOCAL / "source.json")["revision"]
    if state["run_id"] != RUN or state["revision"] != revision or not state["scheduler_ok"]:
        raise ValueError("批次、运行快照或调度状态不匹配")
    write(LOCAL / "last-status.json", dict(state, queried=now()))
    if state["remote_complete"]:
        doc = incoming(payload.strip(), revision)
        print("本地已收取并核验", RESULT / "report.md")
        print("研究记录已更新" if update_notes(doc) else "研究记录待合并")
    elif (LOCAL / "received.json").exists():
        print("本机已有回传记录，当前远端状态未确认完成。")
    else:
        print("本机尚未收取结果，等待远端复算。")
    print("监控命令不执行 GitHub 同步。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
