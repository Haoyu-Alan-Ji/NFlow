"""Read one snapshot of an MSI run. Standard library only, usable under system Python 3.6+."""
import argparse
from collections import Counter
import datetime
import getpass
import hashlib
import json
from pathlib import Path
import re
import os
import statistics
import subprocess
import sys

STAGES = ("s1", "s2", "s3")
CAPACITY = dict(zip(STAGES, (480, 240, 1360)))
TITLE = dict(zip(STAGES, ("网络容量", "梯度裁剪", "预热与学习率")))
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
                            universal_newlines=True, timeout=timeout, check=False,
                            env=dict(os.environ, SLURM_BITSTR_LEN="4096"))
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
         "JobID%512,JobName%80,State%48,Elapsed,Timelimit,ExitCode"]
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
            or not {"report.md", "summary.csv", "memory.md"}.issubset(files)):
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
    except (OSError, KeyError, TypeError, ValueError):
        return False


def normalized(rows, jobs):
    # sacct can represent a whole pending array as job_[0-39%40] while squeue -r
    # returns the individual slots. Expand ranges first. Explicit records win.
    slots = {j["id"]: j["count"] for j in jobs.values()}
    names = {j["id"]: j["name"] for j in jobs.values()}
    expanded, individual = {}, {}
    for row in rows:
        jid, task = row["id"], row["task"]
        if jid not in slots or row["name"] != names[jid]:
            continue
        if task.startswith("["):
            span = task[1:-1].partition("%")[0]
            for segment in span.split(","):
                m = re.fullmatch(r"(\d+)(?:-(\d+)(?::(\d+))?)?", segment)
                if not m:
                    continue
                first, last, stride = m.groups()
                for i in range(int(first), min(slots[jid], int(last or first) + 1), max(1, int(stride or 1))):
                    expanded[jid, str(i)] = dict(row, task=str(i))
        else:
            individual[jid, task] = row
    expanded.update(individual)
    return list(expanded.values())




def signature(obj):
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256((payload + "\n").encode("utf8")).hexdigest()


def valid_result(item, task):
    if (item.get("verified") is not True or type(item.get("success")) is not bool
            or any(item.get(k) != task.get(k) for k in ("key", "cfg", "unit"))):
        return False
    try:
        return item.get("digest") == signature({k: v for k, v in item.items() if k != "digest"})
    except ValueError:
        return False


def collect(root):
    """Count a fit once in its first stage, even if later choices reference it again."""
    seen, valid, phases, issues = {}, set(), [], []
    failures, retries, work, peak = Counter(), 0, 0., 0.
    times, progress, waiting = {s: [] for s in STAGES}, [], []
    latest = ""
    projected, total, finished_cfg = False, 0, 0
    for s in STAGES:
        mfile = root / "manifests" / (s + ".json")
        doc = read(mfile)
        receipt = read(root / "verified" / (s + ".json"))
        entries = doc.get("tasks")
        stage = dict(stage=s, planned=CAPACITY[s], sealed=receipt.get("ok") is True,
                     decision=receipt.get("decision") or {}, complete=0, new=None, reuse=0, ready=0)
        phases.append(stage)
        if not isinstance(entries, list):
            if mfile.exists():
                issues.append(s + " 清单损坏")
            projected = True
            total += CAPACITY[s]
            continue
        fresh = {}
        for t in entries:
            key = t.get("key") if isinstance(t, dict) else None
            if (not isinstance(key, str) or not re.fullmatch("[0-9a-f]{16,64}", key)
                    or not isinstance(t.get("cfg"), dict) or not isinstance(t.get("unit"), dict)):
                issues.append(s + " 清单条目异常")
                continue
            if key in seen:
                if any(seen[key][k] != t[k] for k in ("unit", "cfg")):
                    issues.append(s + " 复用冲突 " + key)
                continue
            fresh[key] = t
            seen[key] = t
        if set(fresh) != set(doc.get("new_keys", fresh)):
            issues.append(s + " 新增任务编号与去重结果不一致")
        stage.update(new=len(fresh), reuse=len(entries) - len(fresh))
        total += len(fresh)
        configs = {}
        for key, task in fresh.items():
            configs.setdefault(signature(task["cfg"]), set()).add(key)
            folder = root / "fits" / key
            path = folder / "result.json"
            item = read(path)
            if valid_result(item, task):
                valid.add(key)
                stage["complete"] += 1
                latest = max(latest, str(item.get("finished") or ""))
                if not item["success"]:
                    failures[item.get("reason") or "未分类"] += 1
                seconds = float(item.get("actual_train_s") or item.get("train_s") or 0)
                work += seconds
                if seconds > 0 and not item.get("nonfinite"):
                    times[s].append(seconds)
                peak = max(peak, float(item.get("peak_reserved_mb") or item.get("peak_gpu_mb") or 0))
                retries += int(item.get("attempt") or 0)
            else:
                if path.is_file():
                    issues.append(s + " 结果校验失败 " + key)
                p = read(folder / "progress.json")
                if p:
                    progress.append((str(p.get("updated") or ""), key, p))
                attempts = len(list(folder.glob("attempt*.json"))) if folder.is_dir() else 0
                retries += max(0, attempts-1)
                waiting.append((s, key, attempts))
        stage["ready"] = sum(len(keys) == 20 and keys <= valid for keys in configs.values())
        stage["configs"] = len(configs)
        finished_cfg += stage["ready"]
        if any(len(keys) != 20 for keys in configs.values()):
            issues.append(s + " 配置的 5 × 4 单元不完整")
        if not 0 <= stage["new"] <= CAPACITY[s] or (s == "s1" and stage["new"] != CAPACITY[s]):
            issues.append(s + " 新增训练数与冻结计划不符")
    intact = (not projected and all(p["sealed"] for p in phases) and not issues
              and total > 0 and total == len(valid) and finished_cfg * 20 == total)
    return dict(total=total, valid=valid, phases=phases, projected=projected, intact=intact,
                complete=len(valid), finished_cfg=finished_cfg, issues=issues, failures=failures,
                elapsed=work, peak=peak, times=times, retries=retries, latest=latest,
                progress=sorted(progress, reverse=True), waiting=waiting)


def candidates(phase):
    decision = phase["decision"]
    if not phase["sealed"]:
        return []
    tag = phase["stage"]
    lines = []
    for winner in decision.get("selected", []):
        c = winner["config"]
        name = "×".join(str(d) for d in c["mlp"])
        lines.append("  {} {}　MLP {}，MADE {}×{}，G={:g}，预热 {}，lr={:g}，"
                     "覆盖 {}/5，Best-of-4 R² {}{}".format(
                         tag, winner.get("label", ""), name, c["made"], c["made"],
                         c["G"], c["warmup"], c["lr"], winner["coverage"],
                         "—" if winner.get("best_r2") is None else "{:.4f}".format(winner["best_r2"]),
                         "（覆盖有限）" if winner.get("limited") else ""))
    lines.extend("  {} 分支受阻　{}".format(tag, reason) for reason in decision.get("blocked", []))
    return lines


def parse_time(value):
    # System Python 3.6 predates fromisoformat.
    if not isinstance(value, str):
        return None
    try:
        cleaned = re.sub(r"([+-]\d\d):(\d\d)$", r"\1\2", value.replace("Z", "+0000"))
        return datetime.datetime.strptime(re.sub(r"\.\d+", "", cleaned), "%Y-%m-%dT%H:%M:%S%z")
    except ValueError:
        return None


def duration(start, end):
    if not start or not end:
        return "未知"
    return str(datetime.timedelta(seconds=max(0, round((end-start).total_seconds()))))


def storage(root):
    """du does not follow symlinks. Account separately for the linked project fits directory."""
    try:
        fits = root / "fits"
        args = ["du", "-sk", "--", str(root)]
        if fits.is_symlink():
            args.append(str(fits.resolve()))
        raw = subprocess.run(args, check=True, universal_newlines=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        sizes = [int(line.split()[0])/1024**2 for line in raw.stdout.splitlines()]
        if len(sizes) == 2:
            return "本批目录占用 {:.3f} GiB，另有项目组 fits {:.3f} GiB，合计 {:.3f} GiB".format(
                sizes[0], sizes[1], sum(sizes))
        return "本批目录占用 {:.3f} GiB".format(sizes[0])
    except (IndexError, OSError, ValueError, subprocess.SubprocessError):
        return "本批占用暂时未知，目录可能正在更新"


def issue_lines(root, info, jobs):
    records = sorted((root / "issues").glob("**/*.json"))
    outstanding, restored, examples = 0, 0, []
    for path in records:
        event = read(path)
        key = event.get("key") or path.name.split(".")[0]
        phase = event.get("stage") or path.name.split(".")[0]
        if key in info["valid"] or (path.name.endswith(".missing.json") and
                                   any(p["stage"] == phase and p["sealed"] for p in info["phases"])):
            restored += 1
            continue
        outstanding += 1
        if len(examples) < 4:
            job = jobs.get("{}.a{}".format(phase, event.get("wave", event.get("attempt", 0))))
            log = logpath(job, event.get("shard", "?")) if job else str(path)
            examples.append("  {} {} {}".format(path.name, str(event.get("error", "缺件或异常"))[:150], log))
    return ["计算问题记录 {}，对应结果已恢复 {}，待核实 {}，实际额外尝试 {} 次".format(
        len(records), restored, outstanding, info["retries"])] + examples


def report(root, registry, queue, accounting, query_errors):
    jobs = registry.get("jobs", {})
    queue, accounting = normalized(queue, jobs), normalized(accounting, jobs)
    info = collect(root)
    display, errors, pending = summarize_jobs(jobs, queue, accounting)
    active = {(r["id"], r["task"]) for r in queue if r["state"] in ACTIVE}
    gpu_ids = {job["id"] for job in jobs.values() if job.get("gres")}
    cards = sum(jid in gpu_ids for jid, shard in active)
    running = [name for name, j in jobs.items() if any(i == j["id"] for i, task in active)]
    failed = read(root / "failed.json")
    receipt = read(root / "complete.json")
    complete = info["intact"] and receipt.get("unique") == info["complete"] and artifacts(root)
    blocked = any(p["decision"].get("blocked") for p in info["phases"])
    state = "运行或排队"
    if complete:
        state = "已核验可执行分支，可回传结果（存在受阻分支）" if blocked else "全部完成，可回传结果"
    elif not registry.get("released"):
        state = "尚未核验放行"
    elif failed:
        state = "最终核验失败"
    elif query_errors:
        state = "调度信息不全，尚未确认完成"
    elif not queue:
        state = "队列为空，尚未确认完成"
    elif info["issues"] or errors:
        state = "有异常记录，检查补算与核验进度"
    elif blocked:
        state = "部分分支无法选优，其他分支继续"
    next_phase = next((p["stage"] for p in info["phases"] if not p["sealed"]), "finish")
    if not (root / "manifests" / "s1.json").exists():
        next_phase = "prepare"
    phase = "已收口" if complete else (", ".join(running) or TITLE[next_phase] + "（尚无运行分片）")
    start = parse_time(registry.get("released") or registry.get("created"))
    now = datetime.datetime.now().astimezone()
    end = parse_time(receipt.get("finished")) if complete else parse_time(failed.get("when"))
    count = info["total"]
    projection = "（未冻结阶段按上限）" if info["projected"] else ""
    failures = sum(info["failures"].values())
    resources = read(root / "resources.json")
    lines = [
        "{}　|　{}　|　{}".format(state, root.name, now.isoformat(timespec="seconds")),
        "当前 {}　已用 {}　最新训练结果 {}".format(phase, duration(start, end or now), info["latest"] or "暂无"),
        "已核验拟合 {}/{}，完整配置 {}/{}{}　优化成功 {}，优化未成功 {}".format(
            info["complete"], count, info["finished_cfg"], count//20, projection,
            info["complete"] - failures, failures),
        "GPU {}，运行分片 {}，并发上限 {}，已记录训练 {:.2f} 卡时，显存峰值 {:.0f} MiB".format(
            resources.get("gpu_model", resources.get("gpu_type", "待核对")),
            "未知" if query_errors and not queue else cards, resources.get("concurrency", "待核对"),
            info["elapsed"]/3600, info["peak"]),
        "阶段　预计新增　已核验/实际新增　复用训练　完整新增配置　核验",
    ]
    for p in info["phases"]:
        label = p["stage"] + " " + TITLE[p["stage"]]
        if p["new"] is None:
            lines.append("  {}　{}　尚待上游冻结".format(label, p["planned"]))
        else:
            lines.append("  {}　{}　{}/{}　{}　{}/{}　{}".format(
                label, p["planned"], p["complete"], p["new"], p["reuse"], p["ready"], p["configs"],
                "通过" if p["sealed"] else "待核验"))
    choices = [s for p in info["phases"] for s in candidates(p)]
    lines.extend(["选优结果"] + (choices or ["  尚无阶段完成选优。"]))
    lines.append("作业与分片　a0 主数组，a1 / a2 仅补缺，seal 核验。用为已用，余为剩余时限，限为总时限。")
    lines.extend(display)
    lines.extend(query_errors)
    lines.append("异常分片 {}（含历史调度异常）".format(len(errors)))
    lines.extend(errors[-6:])
    lines.extend(issue_lines(root, info, jobs))
    lines.extend(info["issues"][:4])
    if failures:
        lines.append("优化未成功原因 " + str(info["failures"].most_common(6)))
    if not complete:
        active_fits = set()
        for stamp, key, p in info["progress"]:
            job = jobs.get("{}.a{}".format(p.get("stage"), p.get("wave", 0)))
            if not job or (job["id"], str(p.get("shard"))) not in active:
                continue
            active_fits.add(key)
            step, seconds = p.get("step"), p.get("elapsed_s")
            eta = "未知"
            if isinstance(step, int) and 0 < step <= 2000 and isinstance(seconds, (float, int)):
                eta = "约 {:.1f} 分钟".format(seconds*(2000-step)/step/60)
            if len(active_fits) <= 4:
                lines.append("  {} {} 分片 {}　{}　{}/2000 步，本次拟合估计剩余 {}".format(
                    stamp, p["stage"], p.get("shard"), key, step, eta))
        unfinished = [(s, k, n) for s, k, n in info["waiting"] if k not in active_fits]
        started = [(s, k, n) for s, k, n in unfinished if n]
        lines.append("已冻结清单中未核验 {}，有训练进度 {}，有尝试但尚无有效结果 {}，其余未见尝试 {}".format(
            len(info["waiting"]), len(active_fits), len(started), len(unfinished) - len(started)))
        if started or (unfinished and (failed or not queue)):
            lines.append("待核验任务示例（阶段、拟合、尝试次数） " + str((started or unfinished)[:4]))
        for p in info["phases"]:
            times = info["times"][p["stage"]]
            if cards and len(times) >= 5 and p["new"] > p["complete"] and not p["sealed"]:
                eta = statistics.mean(times) * (p["new"] - p["complete"]) / cards / 60
                lines.append("按当前并发和本阶段已完成拟合均时粗估，本阶段尚余约 {:.1f} 分钟训练。".format(eta))
        lines.append("全批剩余时间未知，受排队、硬件和后续选优影响。")
        if failed:
            lines.append("失败摘要 {}　{}".format(root / "failed.json", str(failed.get("error", failed))[:360]))
        if receipt:
            lines.append("存在回执但阶段或文件校验未通过，请核对报告与结果包。")
    lines += [storage(root), "MSI {}　日志 {}　登记 {}".format(root, root/"logs", root/"jobs.json"),
              "最终报告{}　{}".format("已生成并核验" if complete else "待核验", root/"compact/report.md"),
              "回传包 {}".format(root/"compact.tar.gz")]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root.resolve()
    registry = read(root / "jobs.json")
    jobs = registry.get("jobs", {})
    if not jobs or registry.get("run_id") != root.name:
        sys.exit("运行目录和登记不匹配或尚未完成登记，无法确认状态。")
    queue, accounting, errors = query([j["id"] for j in jobs.values()])
    if len(jobs) != registry.get("job_count"):
        errors.append("作业尚未完整登记。")
    print(report(root, registry, queue, accounting, errors))
    if errors:
        sys.exit(2)


if __name__ == "__main__":
    main()
