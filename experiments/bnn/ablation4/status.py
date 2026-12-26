"""Read-only MSI status under Python 3.6+. Collection returns only the verified compact report."""
import argparse
import base64
from collections import Counter
import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[4]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
from experiments.bnn.finetune.status import kind, normalized, query, read, sha

COMPACT = {"runs.csv", "best5_selection.csv", "best5.csv", "groups10.csv", "methods.csv",
           "paired.csv", "retained.csv", "excluded_positive.csv", "summary.json",
           "report.md", "tables.tex", "memory.md"}
EVIDENCE = {"a.npz", "b.npz", "structure.npz"}
METHODS = ("Dense", "普通 DSS-LVR", "角色 IAF", "角色 IAF + 边界 MADE")
SEEDS = range(400, 500)


def registry(root):
    meta = read(root / "jobs.json")
    jobs = meta.get("jobs")
    if (meta.get("run_id") != root.name or not isinstance(jobs, list) or not jobs
            or not meta.get("revision") or read(root / "source.json").get("revision") != meta["revision"]):
        raise ValueError("批次、版本或作业登记不完整，不能确认状态")
    for j in jobs:
        if not re.fullmatch(r"\d+", j["id"]) or not j["name"]:
            raise ValueError("作业登记无效")
    return meta


def scheduler(jobs, queue, history):
    # Expand sacct's compact IDs against actual seed numbers, including sparse
    # repair arrays. The queue overrides accounting; latest submission wins.
    expected = {j["id"]: dict(j, count=500) for j in jobs}
    slots = {}
    for rows in (history, queue):
        for r in normalized(rows, expected):
            slots[r["id"], r["task"]] = r
    lines, workers, stages = [], {}, {}
    for j in jobs:
        stage, jid = j["stage"], j["id"]
        tasks = j["seeds"] if stage == "worker" else [""]
        counts, reasons = Counter(), set()
        for task in tasks:
            r = slots.get((jid, str(task)))
            state = kind(r) if r else "待查"
            counts[state] += 1
            if r and state in ("等上游", "等资源", "异常"):
                reasons.add(r["state"] + "/" + r["reason"])
            if stage == "worker":
                workers[int(task)] = (jid, state)
            else:
                stages[stage] = state
        lines.append("  {}  {}  {}  {}  {}".format(
            stage, jid, "，".join(k + str(n) for k, n in counts.items()),
            " ".join(sorted(reasons)), j.get("dependency") or "").rstrip())
    return workers, stages, lines


def sealed(folder, item, seed, method, revision, data):
    files = item.get("files")
    return (item.get("seed") == seed and item.get("method") == method
            and item.get("revision") == revision and data.get("data_hash")
            and item.get("data_hash") == data["data_hash"]
            and item.get("split_hash") == data.get("split_hash")
            and isinstance(item.get("numeric_failure"), str)
            and isinstance(item.get("steps"), int) and 0 <= item["steps"] <= 2000
            and (item["numeric_failure"] or item["steps"] == 2000)
            and isinstance(files, dict) and set(files) == EVIDENCE
            and all(sha(folder / name) == digest for name, digest in files.items()))


def collect(root, revision, workers):
    data = read(root / "datasets.json")
    counts, failures, issues = Counter(), Counter(), {}
    running, last = [], ""
    old_errors = list((root / "errors").glob("*.json"))
    lost = {(e.get("seed"), e.get("method")): str(e.get("job"))
            for e in map(read, old_errors)}
    for seed in SEEDS:
        jid, state = workers.get(seed, ("", "未登记"))
        heartbeat = []
        for method in range(1, 5):
            folder = root / "fits" / "{}-{}".format(seed, method)
            done = folder / "done.json"
            item = read(done)
            try:
                if sealed(folder, item, seed, method, revision, data.get(str(seed), {})):
                    counts[method] += 1
                    last = max(last, item.get("finished", ""))
                    if item["numeric_failure"]:
                        failures[item["numeric_failure"]] += 1
                    continue
            except OSError:
                pass
            key = seed, method
            p = read(folder / "progress.json")
            current = (p.get("seed") == seed and p.get("method") == method
                       and p.get("revision") == revision and str(p.get("array")) == jid
                       and str(p.get("array_task")) == str(seed))
            if current:
                last = max(last, p.get("updated", ""))
            if done.exists():
                issues[key] = "回执或文件校验失败"
            elif state in ("完成", "异常"):
                issues[key] = "数组元素已结束或异常，缺少有效结果"
            elif key in lost and current and lost[key] == str(p.get("job_id")):
                issues[key] = "训练进程退出"
            elif current and state == "运行":
                heartbeat.append(p)
        if heartbeat:
            running.append(max(heartbeat, key=lambda p: p["updated"]))
    verified = sum(counts.values())
    return dict(verified=verified, by_method={str(i): counts[i] for i in range(1, 5)},
                numerical=sum(failures.values()), reasons=dict(failures), latest=last,
                infrastructure=len(issues), past_errors=len(old_errors),
                issues=["{}-{} {}".format(s, m, v) for (s, m), v in sorted(issues.items())[:8]],
                running=len(running), progress=running,
                pending=400-verified-len(issues)-len(running))


def package(root, revision):
    """Read each compact file once. ZIP explicitly allowed names only, never a raw fit."""
    receipt = (root / "complete.json").read_bytes()
    doc = json.loads(receipt.decode("utf8"))
    files = doc["files"]
    if (doc["run_id"] != root.name or doc["revision"] != revision or doc["fits"] != 400
            or doc["recomputed"] is not True or set(files) != COMPACT
            or sha(root / "selection.json") != doc["selection_sha"]
            or sha(root / "best5_selection.csv") != files["best5_selection.csv"]):
        raise ValueError("汇总、选择锁定或复算回执不匹配")
    datasets = read(root / "datasets.json")
    if (len(datasets) != 100 or len({v["data_hash"] for v in datasets.values()}) != 100
            or read(root / "prepared.json").get("datasets") != sha(root / "datasets.json")):
        raise ValueError("数据指纹不匹配")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("complete.json", receipt)
        for name in sorted(files):
            path = root / "compact" / name
            if path.is_symlink() or path.stat().st_size > 5000000:
                raise ValueError("小型结果文件异常 " + name)
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != files[name]:
                raise ValueError("结果摘要不一致 " + name)
            if name == "summary.json":
                summary = json.loads(content.decode("utf8"))
                if (summary["pilot"] or (summary["runs"], summary["best5"],
                                        summary["groups10"]) != (400, 80, 40)):
                    raise ValueError("汇总行数不匹配")
            archive.writestr(name, content)
    return buffer.getvalue()


def snapshot(root, meta, queue, history, errors, download=False):
    jobs = meta["jobs"]
    workers, stages, detail = scheduler(jobs, queue, history)
    info = collect(root, meta["revision"], workers)
    warnings = list(errors)
    verified = info["verified"]
    pilot = read(root / "pilot" / "accepted.json")
    gaps = read(root / "incomplete.json").get("missing", [])
    complete = (root / "complete.json").is_file()
    payload = None
    if complete:
        try:
            if verified != 400:
                raise ValueError("存在汇总回执，逐次结果仍不完整")
            payload = package(root, meta["revision"])
        except (KeyError, OSError, ValueError, TypeError) as exc:
            warnings.append("结果包核验失败 {}".format(exc))
    ready = payload is not None and not warnings
    summary = "已核验" if ready else stages.get("finish", "待提交")
    if complete and not ready:
        summary = "核验未通过或状态未确认"
    elif gaps and not ready:
        summary += "，上次汇总缺 {} 项".format(len(gaps))
    state = dict(run_id=root.name, revision=meta["revision"], remote_complete=ready,
                 scheduler_ok=not errors, jobs=jobs, summary=summary, recomputed=payload is not None,
                 pilot_passed=bool(pilot.get("ok")), warnings=warnings, **info)
    stamp = datetime.datetime.now().astimezone().isoformat()
    lines = ["{}  |  {}  |  {}".format("远程完成" if ready else "远程尚未确认完成", root.name, stamp),
             "GPU 预检 {}   汇总 {}   自动复算 {}".format(
                 "通过" if state["pilot_passed"] else stages.get("pilot", "待提交"),
                 summary, "已核验" if state["recomputed"] else "待核验"),
             "拟合已核验 {verified}/400（含数值失败 {numerical}）  运行 {running}  待运行或待查 {pending}  "
             "基础设施异常 {infrastructure}".format(**state),
             "   ".join("{} {}/100".format(label, info["by_method"][str(i)])
                       for i, label in enumerate(METHODS, 1)),
             "最近更新 {}  历史进程异常 {}  数值失败原因 {}".format(
                 info["latest"] or "暂无", info["past_errors"], info["reasons"] or "无"),
             "Slurm 作业与依赖（worker 数为数组元素，每个 seed 顺序拟合四行）"]
    lines.extend(detail)
    for p in info["progress"]:
        lines.append("  seed {seed} 第 {method} 行  {step}/2000 步  用时 {elapsed_s:.1f} 秒  "
                     "峰值 {peak_gpu_mb:.0f} MiB  心跳 {updated}".format(**p))
    lines.extend(info["issues"])
    lines.extend(warnings)
    lines.append("日志 {}   作业登记 {}".format(root/"logs", root/"jobs.json"))
    lines.append("NFLOW_STATUS:" + json.dumps(state, ensure_ascii=True, separators=(",", ":")))
    if ready and download:
        lines.append("NFLOW_BUNDLE:" + base64.b64encode(payload).decode("ascii"))
    return "\n".join(lines), 2 if warnings else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    meta = registry(ROOT)
    queue, history, errors = query([j["id"] for j in meta["jobs"]])
    text, code = snapshot(ROOT, meta, queue, history, errors, args.collect)
    sys.stdout.buffer.write((text + "\n").encode("utf8"))
    return code


if __name__ == "__main__":
    sys.exit(main())
