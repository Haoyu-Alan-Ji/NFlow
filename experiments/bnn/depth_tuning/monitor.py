"""Inspect the managed depth experiment and collect only independently recomputed results."""
import argparse
import base64
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from . import RUN, REMOTE, design as d
from .deploy import LOCAL
from ..msi_bnn.client import msi_host
from ..msi_bnn.common import ident, now, read, sha, write

WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / "results/bnn/depth_tuning" / RUN
MODULE = "experiments.bnn.depth_tuning."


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
    return (row["scenario"], row["config_id"], row["cohort"],
            int(row["endpoint"]), int(row["data_seed"]))


def _table(files, name):
    return csv.DictReader(io.StringIO(files[name+".csv"].decode("utf8")))


def _check_tables(files, receipt):
    summary = json.loads(files["summary.json"])
    configs = json.loads(files["configurations.json"])
    frozen = json.loads(files["decisions.json"])["frozen"]
    if (summary["run_id"] != RUN or summary["revision"] != receipt["revision"]
            or ident(frozen) != receipt["frozen_sha"] or set(configs) != set(d.STAGES)):
        raise ValueError("批次、名单或阶段不一致")
    if [r["config"] for r in configs["s1"]["refs"]] != d.s1():
        raise ValueError("第一阶段配置不完整")
    expected, roles = {}, []
    for stage in d.STAGES:
        plan = configs[stage]
        n, prior = 0, len(expected)
        for ref in plan["refs"]:
            cfg = ref["config"]
            if (d.change(cfg) != cfg or ref["config_id"] != cfg["id"]
                    or ref["scenario"] != cfg["scenario"]):
                raise ValueError("配置编号不一致")
            if ref["cohort"] != "dev":
                roles.append(ref)
            for seed in d.SEEDS[ref["cohort"]]:
                expected.setdefault(_group(dict(ref, data_seed=seed)), stage)
                n += 5
        new = 5*(len(expected)-prior)
        c = plan["counts"]
        if (c["logical"], c["unique"], c["reused"]) != (n, new, n-new):
            raise ValueError("阶段复用计数不一致 "+stage)
    if sorted(map(ident, roles)) != sorted(map(ident, frozen)):
        raise ValueError("确认或迁移配方与开发锁定不一致")
    groups = len(expected)
    starts = 5*sum(k[3] <= 2000 for k in expected)
    if (starts > 3365 or groups*5 > 3685 or
            (receipt["fits"], receipt["groups"], receipt["trajectories"]) != (5*groups, groups, starts)
            or (summary["runs"], summary["best5"], summary["trajectories"]) != (5*groups, groups, starts)):
        raise ValueError("轨迹与端点分母不一致")
    remaining = {(k, r) for k in expected for r in range(5)}
    for t in _table(files, "runs"):
        k, r = _group(t), int(t["r"])
        if ((k, r) not in remaining or int(t["run_seed"]) != k[-1]+r
                or t["stage"] != expected[k]):
            raise ValueError("重复或无效的逐次记录")
        remaining.remove((k, r))
    if remaining:
        raise ValueError("缺少逐次记录")
    # Rebuild the canonical JSON digest from the unrounded A table before accepting the chosen rows.
    choices = []
    for row in _table(files, "selection"):
        for name, cast in (("endpoint", int), ("data_seed", int), ("r", int),
                           ("run_seed", int), ("mse_a", float), ("q_a", float)):
            row[name] = cast(row[name]) if row[name] else None
        row["a_valid"] = {"True": True, "False": False}[row["a_valid"]]
        row["starts"] = json.loads(row["starts"])
        choices.append(row)
    selected = {_group(c): c["r"] for c in choices}
    if (len(choices) != groups or selected.keys() != expected.keys()
            or ident(choices) != receipt["selection_sha"]):
        raise ValueError("A 选择表不完整或与锁定记录不符")
    for row in _table(files, "best5"):
        k = _group(row)
        if k not in selected or selected.pop(k) != (int(row["r"]) if row["r"] else None):
            raise ValueError("五选一与 A 锁定不符")
    if selected:
        raise ValueError("缺少五选一记录")
    subsets = {(k, " ".join(map(str, sub))) for k in expected if k[2] == "confirm"
               for size in range(1, 6) for sub in itertools.combinations(range(5), size)}
    for row in _table(files, "subsets"):
        pair = (_group(row), row["subset"])
        if pair not in subsets:
            raise ValueError("确认集启动子集重复或编号不符")
        subsets.remove(pair)
    if subsets:
        raise ValueError("确认集启动子集不完整")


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
    loc = f"../results/bnn/depth_tuning/{RUN}"
    link = f"[深度与门控切换报告]({loc}/report.md)"
    memory = (RESULT / "memory.md").read_text(encoding="utf8").strip()
    contrasts = [line for line in memory.splitlines()
                 if line.startswith("- **") and ("20×20×20" in line or "三层调优" in line)]
    blocks = {
        "STATE": (f"{link}已在 MSI 独立复算并回传。{doc['trajectories']} 条轨迹含短探针，"
                  f"{doc['fits']} 个端点，{doc['groups']} 组五选一。完成时间 {doc['finished']}。"
                  f"运行快照 {doc['revision']}。本机校验通过，未同步 GitHub。"),
        "REPORT": (f"[逐次与端点]({loc}/runs.csv) · [锁定配方和长度]({loc}/decisions.json) · "
                   f"[配对差]({loc}/paired.csv) · [失败分型]({loc}/failure_types.csv)\n\n"+memory),
        "ONGOING": (f"{link}已回传。下列差异限于本次独立确认。\n\n"
                    + ("\n".join(contrasts) or "深度对照缺少可评分配对。")
                    + "\n\n增宽、加深及优化配方的影响仍需区分。两份 p=4,000 迁移数据仅供规模检查。"),
    }
    receipt = LOCAL / "notes.json"
    conflicts = []
    for name, body in blocks.items():
        path = WORK / "codex" / (name+".md")
        mark = f"{tag}\n## {doc['finished'][:10]} · 深度与门控切换回传\n\n{body}\n{end}"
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
    command = (f"""bash -lc 'umask 077 && cd "$HOME/{REMOTE}/src" && source ../activate.sh """
               f"""&& python -Bu -m {MODULE}{target}'""")
    proc = subprocess.run(["ssh.exe", "-T", "-o", "StrictHostKeyChecking=yes", "-o",
                           "ConnectTimeout=25", msi_host(), command], stdout=subprocess.PIPE)
    return proc.returncode, proc.stdout.decode("utf8", "replace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", action="store_true", default=os.getenv("NFLOW_DEPTH_SESSION") == RUN)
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
