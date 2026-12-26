"""Read one snapshot of an MSI run. Standard library only, usable under system Python 3.6+."""
import argparse
from collections import Counter
import datetime
import getpass
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

STAGES = ("s1", "s2", "s3", "s4", "confirm", "transfer")
CAPACITY = dict(zip(STAGES, (64, 384, 288, 384, 160, 160)))
TITLE = dict(zip(STAGES, ("MC 基准", "网络与预热", "裁剪", "门与 MC", "正弦确认", "乘积迁移")))
TITLE.update(prepare="准备", finish="最终汇总")
FAILED = {"FAILED", "BOOT_FAIL", "CANCELLED", "NODE_FAIL", "TIMEOUT", "OUT_OF_MEMORY",
          "DEADLINE", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "OOM"}
BLOCK = {"DependencyNeverSatisfied", "JobHeldUser", "JobHeldAdmin", "BadConstraints",
         "InvalidAccount", "InvalidQOS", "PartitionDown", "PartitionInactive"}
ACTIVE = {"RUNNING", "COMPLETING", "CONFIGURING", "STAGE_OUT", "SIGNALING"}


def read(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def call(args, timeout=45):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError("{}: {}".format(args[0], result.stderr.strip() or result.returncode))
    return result.stdout


def parse_table(text):
    """Both commands return job_id, name, state, elapsed, remaining/limit, reason/exit_code."""
    rows = []
    for line in text.splitlines():
        parts = [item.strip() for item in line.split("|", 5)]
        if len(parts) != 6:
            continue
        jid, name, state, used, left, reason = parts
        match = re.fullmatch(r"(\d+)(?:_(\d+|\[.*\]))?", jid)
        if not match or not state:
            continue
        rows.append(dict(id=match.group(1), task=match.group(2) or "", name=name,
                         state=state.split()[0].rstrip("+"), used=used, left=left,
                         reason=reason.strip("()")))
    return rows


def query(ids, name=None):
    """Read only this user's jobs. Preserve accounting errors separately from an empty queue."""
    user = getpass.getuser()
    q = ["squeue", "-h", "-r", "-u", user, "-o", "%i|%j|%T|%M|%L|%R"]
    a = ["sacct", "-X", "-n", "-P", "-u", user, "-o",
         "JobID%48,JobName%80,State%48,Elapsed,Timelimit,ExitCode"]
    if name:
        q += ["-J", name]
        a += ["-S", (datetime.date.today() - datetime.timedelta(days=7)).isoformat()]
    elif ids:
        a += ["-j", ",".join(ids)]
    else:
        return [], [], []
    sets, errors = [], []
    for cmd in (q, a):
        try:
            items = parse_table(call(cmd))
            sets.append([r for r in items if r["name"] == name] if name
                        else [r for r in items if r["id"] in ids])
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            errors.append("{} 查询失败 {}".format(cmd[0], exc))
            sets.append([])
    return sets[0], sets[1], errors


def kind(row):
    state, reason = row["state"], row["reason"]
    if state == "COMPLETED":
        return "完成"
    if state in ACTIVE:
        return "运行"
    if state in FAILED or reason in BLOCK or state in ("SUSPENDED", "STOPPED"):
        return "异常"
    if state in ("PENDING", "REQUEUED", "RESIZING"):
        return "等上游" if reason == "Dependency" else "等资源"
    return "待查"


def logpath(job, task):
    return (job["log"].replace("%A", job["id"]).replace("%j", job["id"])
            .replace("%a", str(task)))


def summarize_jobs(jobs, queue, accounting):
    rows, errors, pending = [], [], False
    for key, job in jobs.items():
        ident = job["id"]
        tasks = {}
        # squeue takes precedence when accounting is delayed.
        for source in (accounting, queue):
            for r in source:
                if r["id"] == ident and r["name"] == job["name"]:
                    tasks[r["task"]] = r
        if len(tasks) > 1:
            tasks.pop("", None)
        count = Counter(kind(r) for r in tasks.values())
        count["待查"] += max(0, job["count"] - sum(count.values()))
        if any(n and label not in ("完成", "异常") for label, n in count.items()):
            pending = True
        detail = ", ".join("{} {}".format(k, n) for k, n in count.items() if n)
        reasons = sorted({r["reason"] for r in tasks.values()
                          if kind(r) in ("等资源", "等上游", "异常") and r["reason"] not in ("", "0:0")})
        running = [r for r in tasks.values() if kind(r) == "运行"]
        # Show a real shard, not an average across slots of different lengths.
        sample = (running or list(tasks.values()) or [{}])[0]
        time = ""
        if sample:
            tail = "余" if sample in queue else "限"
            time = " {}{} 用{} {}{}".format("#" if sample["task"] else "", sample["task"],
                                              sample["used"], tail, sample["left"])
        rows.append("  {:15s} {:10s} {} {}{}".format(
            key, ident, detail, ",".join(reasons[:4]), time).rstrip())
        for r in tasks.values():
            if kind(r) == "异常":
                errors.append("{} {}_{} {} {} {}".format(key, ident, r["task"], r["state"],
                                                          r["reason"], logpath(job, r["task"])))
    return rows, errors, pending


def artifacts(root):
    """Require a verified completion receipt, archive, summary, report and every recorded digest."""
    receipt = read(root / "complete.json")
    files = receipt.get("files", {})
    if (receipt.get("ok") is not True or not isinstance(files, dict)
            or not {"report.md", "summary.csv"}.issubset(files)):
        return False
    try:
        base = (root / "compact").resolve()
        for name, digest in files.items():
            path = (base / name).resolve()
            if base not in path.parents or sha(path) != digest:
                return False
            if name.startswith(("manifests/", "verified/")) or name.endswith("/result.json"):
                if sha(root / name) != digest:
                    return False
        return sha(root / "compact.tar.gz") == receipt["sha256"]
    except (OSError, KeyError, ValueError):
        return False


def collect(root):
    """Read result receipts only; duplicated aliases never increase N or successful counts."""
    known, valid, missing, recent = set(), set(), [], []
    total, model, anomalous, last, projected = 0, Counter(), 0, "", False
    phases, failed_checks = [], []
    for stage in STAGES:
        tasks = read(root / "manifests" / (stage + ".json")).get("tasks", [])
        if not tasks:
            projected = True
            total += CAPACITY[stage]
            phases.append((stage, 0, CAPACITY[stage], "待冻结上限"))
            continue
        keys = {t.get("key") for t in tasks if isinstance(t, dict)}
        if not keys or any(not isinstance(k, str) or not re.fullmatch("[a-f0-9]{24}", k) for k in keys):
            failed_checks.append(stage + " 清单格式异常")
            continue
        meta = {t["key"]: t for t in tasks}
        new = sorted(keys - known)
        known.update(new)
        total += len(new)
        for key in new:
            folder = root / "fits" / key
            item = read(folder / "result.json")
            rows = item.get("rows", [])
            if (item.get("verified") is True and item.get("key") == key and rows
                    and all(isinstance(row, dict) and type(row.get("success")) is bool for row in rows)
                    and all(item.get(k) == meta[key][k] for k in ("unit", "cfg") if k in meta[key])
                    and ("cfg" not in meta[key] or [r.get("readout") for r in rows] ==
                         (["natural", "open"] if meta[key]["cfg"]["warmup"] == 2000 else ["natural"]))):
                valid.add(key)
                row = next((r for r in rows if r.get("readout") == "natural"), rows[0])
                if not row["success"]:
                    model[str(row.get("reason") or "未分类")] += 1
                if row.get("b_error"):
                    anomalous += 1
                last = max(last, str(item.get("finished", "")))
            else:
                missing.append((stage, key))
                progress = read(folder / "progress.json")
                if progress:
                    recent.append((str(progress.get("updated", "")), key, progress))
        verified = read(root / "verified" / (stage + ".json")).get("ok") is True
        if not verified:
            failed_checks.append(stage)
        phases.append((stage, len(valid & set(new)), len(new),
                       ("通过" if verified else "待核验") + "，复用{}".format(len(tasks) - len(new))))
    return dict(valid=len(valid), total=total, projected=projected, phases=phases,
                missing=missing, failed_checks=failed_checks, model=model, anomalies=anomalous,
                progress=sorted(recent, reverse=True), last=last)


def restore_command(root, action):
    q = shlex.quote(str(root))
    return ('(cd {0}/src && source {0}/activate.sh && python -B -m '
            'experiments.bnn.msi_bnn.slurm --root {0} {1})').format(q, action)


def report(root, registry, queue, accounting, query_errors):
    jobs = registry.get("jobs", {})
    info = collect(root)
    display, errors, pending = summarize_jobs(jobs, queue, accounting)
    active = sorted({r["name"] for r in queue if r["state"] in ACTIVE})
    broken = read(root / "failed.json")
    receipt = read(root / "complete.json")
    complete = (receipt.get("unique") == info["valid"] and not info["projected"] and not info["missing"] and not info["failed_checks"]
                and info["valid"] == info["total"] and info["total"] > 0 and artifacts(root))
    status = "运行或排队"
    if complete:
        status = "全部完成，可回传结果"
    elif not registry.get("released"):
        status = "提交尚未核验或尚未放行"
    elif broken:
        status = "最终核验未通过"
    elif query_errors:
        status = "调度信息不全，尚未确认完成"
    elif not queue:
        status = "队列为空，尚未确认完成"
    elif errors:
        status = "出现调度异常，检查补算与核验"
    phase = ", ".join(key for key, j in jobs.items() if j["name"] in active)
    if not phase:
        waiting = next((s for s, _, _, state in info["phases"] if not state.startswith("通过")), "finish")
        phase = "已完成" if complete else TITLE[waiting] + "（无运行中的分片）"
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    failed = sum(info["model"].values())
    lines = [
        "{}  |  {}  |  {}".format(status, root.name, now),
        "已核验拟合 {}/{}{}  当前 {}  最新结果 {}".format(
            info["valid"], info["total"], "（尚未去重的预计上限）" if info["projected"] else "",
            phase, info["last"] or "暂无"),
        "模型未成功 {}（双读出只计自然门）  B 评分异常 {}  调度异常分片 {}  未核验任务 {}".format(
            failed, info["anomalies"], len(errors), len(info["missing"])),
        "阶段                    已核验 / 新增去重数",
    ]
    for stage, verified, n, label in info["phases"]:
        lines.append("  {} {}   {}/{}  {}".format(stage, TITLE[stage], verified, n, label))
    lines.append("作业与分片  a0 主数组，a1/a2 补遗，seal 校验。运行时长为代表分片，用为已用，余为剩余时限。")
    lines.extend(display)
    lines.extend(query_errors)
    if not queue and not accounting and not complete:
        lines.append("没有查到本批队列或账目。请检查 SSH、Slurm 和记账延迟。")
    if errors:
        lines.append("调度异常（包括已由后续分片恢复的历史故障，展示最近 8 个）")
        lines.extend(errors[-8:])
    if failed:
        lines.append("模型未成功原因 " + str(info["model"].most_common(6)))
    issues = sorted((root / "issues").glob("**/*.json"), key=lambda p: p.stat().st_mtime)
    lines.append("计算问题记录 {}，计入历史重试，独立于模型判定".format(len(issues)))
    for path in issues[-5:]:
        issue = read(path)
        job = jobs.get("{}.a{}".format(issue.get("stage"), issue.get("wave", issue.get("attempt"))))
        log = logpath(job, issue.get("shard", "?")) if job else str(path)
        lines.append("  {} {} {}".format(path.name, str(issue.get("error", "产物缺失" if path.name.endswith(".missing.json") else ""))[:180], log))
    for stamp, key, prog in info["progress"][:5]:
        step, seconds = prog.get("step"), prog.get("elapsed_s")
        eta = "未知"
        if isinstance(step, int) and 0 < step <= 2000 and isinstance(seconds, (int, float)):
            eta = "约 {:.1f} 分钟".format(seconds * (2000 - step) / step / 60)
        lines.append("  {} {} 分片{} {} 第{}步，本次拟合估计剩余 {} {}".format(
            stamp, prog.get("stage", ""), prog.get("shard", "?"), key, step, eta,
            root / "fits" / key / "progress.json"))
    if not complete:
        if not info["progress"]:
            lines.append("全批预计剩余时间未知，排队与后续配方均可能影响时长。")
        if broken or (not queue and jobs):
            if broken:
                lines.append("失败摘要 {} {}".format(root / "failed.json",
                                                   json.dumps(broken, ensure_ascii=False)[:360]))
            if info["missing"]:
                lines.append("未核验的分片示例 " + str(info["missing"][:6]))
            if info["failed_checks"]:
                lines.append("未通过核验 " + str(info["failed_checks"]))
        if not registry.get("released") or broken or (not pending and not queue):
            command = "recover" if registry.get("released") else "submit"
            lines.append("排查后人工恢复（仅限尚有尝试额度的任务） " + restore_command(root, command))
    free = shutil.disk_usage(str(root)).free / 1024 ** 3
    lines.extend(["MSI {}  文件系统可用 {:.1f} GiB（未扣用户或组配额）".format(root, free),
                  "日志 {}    登记 {}".format(root / "logs", root / "jobs.json"),
                  "结果包 {}   Windows 取回 .\\MSI-results.ps1 -RunId {}".format(
                      root / "compact.tar.gz", root.name)])
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    root = cli.parse_args().root.resolve()
    registry = read(root / "jobs.json")
    if not root.is_dir() or not registry:
        sys.exit("未找到有效的运行目录或作业登记表，无法确认提交或完成。")
    ids = [job["id"] for job in registry.get("jobs", {}).values()]
    print(report(root, registry, *query(ids)))


if __name__ == "__main__":
    main()
