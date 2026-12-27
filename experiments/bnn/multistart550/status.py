"""Read-only MSI status in the study environment. Collection returns only the verified compact report."""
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

from .protocol import ROOT, data_key, key, tasks, valid
from ..finetune.status import kind, normalized, query, read, sha

REQUIRED={'runs.csv','best5.csv','selection.csv','best_of_k.csv','checkpoints.csv',
          'initialization.csv','calibration.json','summary.json','report.md','memory.md'}
COMPACT=REQUIRED|{'metrics.csv','k_by_data.csv','k_summary.csv','k_gain.csv','paired.csv',
                  'paired_by_data.csv','stability.csv','inclusion.csv','proxies.csv','fp_distance.csv',
                  'trajectories.csv','sensitivity.csv','sensitivity_by_data.csv','tables.tex','best_of_k.svg'}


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
    # Expand sacct's compact IDs against actual fit indices, including sparse
    # repair arrays. The queue overrides accounting; latest submission wins.
    expected = {j["id"]: dict(j, count=550) for j in jobs}
    slots = {}
    for rows in (history, queue):
        for r in normalized(rows, expected):
            slots[r["id"], r["task"]] = r
    lines, workers, stages = [], {}, {}
    for j in jobs:
        stage, jid = j["stage"], j["id"]
        tasks = j["indices"] if stage == "worker" else [""]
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
            stage+(str(j.get("p")) if stage=="worker" else ""), jid, "，".join(k + str(n) for k, n in counts.items()),
            " ".join(sorted(reasons)), j.get("dependency") or "").rstrip())
    return workers, stages, lines


def collect(root, revision, workers):
    data=read(root/'datasets.json')
    counts,failures,issues=Counter(),Counter(),{}
    active,last=[], ""
    errors=list((root/'errors').glob('*.json'))
    expected=Counter(t['scenario'] for t in tasks())
    for i,t in enumerate(tasks()):
        jid,state=workers.get(i,('','未登记'))
        folder=root/'fits'/key(t)
        if valid(root,t,revision,data.get(data_key(t),{})):
            item=read(folder/'done.json')
            counts[t['scenario']]+=1
            last=max(last,item['finished'])
            if item['numeric_failure']:
                failures[item['numeric_failure']]+=1
            continue
        p=read(folder/'progress.json')
        if (folder/'done.json').exists():
            issues[key(t)]='回执或文件校验失败'
        elif state in ('完成','异常'):
            issues[key(t)]='数组元素已结束或异常，缺少有效记录'
        elif (state=='运行' and p.get('array')==jid and p.get('array_task')==str(i)
              and p.get('revision')==revision):
            last=max(last,p['updated'])
            active.append(p)
    n=sum(counts.values())
    return dict(verified=n,by_scenario={k:counts[k] for k in expected},expected=dict(expected),
                numerical=sum(failures.values()),reasons=dict(failures),latest=last,
                infrastructure=len(issues),past_errors=len(errors),issues=[k+' '+v for k,v in list(issues.items())[:8]],
                running=len(active),progress=active,pending=550-n-len(issues)-len(active))


def package(root, revision):
    """Read each compact file once. ZIP explicitly allowed names only, never a raw fit."""
    receipt = (root / "complete.json").read_bytes()
    doc = json.loads(receipt.decode("utf8"))
    files = doc["files"]
    if (doc["run_id"] != root.name or doc["revision"] != revision or doc["fits"] != 550
            or doc["recomputed"] is not True or not REQUIRED <= set(files) <= COMPACT
            or sha(root / "selection.json") != doc["selection_sha"]
            or sha(root / "selection.csv") != files["selection.csv"]):
        raise ValueError("汇总、选择锁定或复算回执不匹配")
    datasets = read(root / "datasets.json")
    if (len(datasets) != 80 or len({v["data_hash"] for v in datasets.values()}) != 80
            or read(root / "prepared.json").get("datasets") != sha(root / "datasets.json")):
        raise ValueError("数据指纹不匹配")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("complete.json", receipt)
        for name in sorted(files):
            path = root / "compact" / name
            if path.is_symlink() or path.stat().st_size > 64000000:
                raise ValueError("小型结果文件异常 " + name)
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != files[name]:
                raise ValueError("结果摘要不一致 " + name)
            if name == "summary.json":
                summary = json.loads(content.decode("utf8"))
                if (summary["pilot"] or (summary["runs"], summary["best5"],
                                        summary["best_of_k"]) != (550, 110, 3410)):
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
            if verified != 550:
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
    lines=[("已完成，可回传" if ready else "尚未完成或待核验")+" | "+root.name+" | "+stamp,
           f"GPU 预检 {'通过' if state['pilot_passed'] else stages.get('pilot','未提交')}  汇总 {summary}  "
           f"独立复算 {'通过' if state['recomputed'] else '待核验'}",
           f"已核验 {verified}/550  有心跳 {info['running']}  数值失败 {info['numerical']}  "
           f"基础设施异常 {info['infrastructure']}  其余待核验 {info['pending']}",
           f"最近更新 {info['latest'] or '暂无'}  历史异常日志 {info['past_errors']}  数值失败原因 {info['reasons'] or '无'}"]
    lines.extend(f"  {k:24s} {info['by_scenario'][k]}/{v}" for k,v in info['expected'].items())
    lines.append("Slurm 作业与依赖，每个数组元素独立拟合一次")
    lines.extend(detail)
    for p in info["progress"]:
        lines.append("  {scenario} m{method} d{d} r{r}  {step}/2000 步  用时 {elapsed_s:.1f} 秒  "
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
