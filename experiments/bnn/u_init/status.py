"""Read-only MSI status in the study environment. Collection returns only the verified compact report."""
import argparse
import base64
from collections import Counter
import datetime
import getpass
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import os
import time

from .protocol import ROOT, RUN, plans, folder, valid, LIMITS
from . import CPU, design as d
from ..finetune.status import call, kind, normalized, query, read, sha

REQUIRED=set("""runs.csv winners.csv overview.csv k_by_data.csv.gz k_summary.csv
paired_by_data.csv.gz paired.csv failure_types.csv reclassified.csv costs.csv initialization.csv
inclusion.csv.gz checkpoints.csv.gz diagnostics.csv summary.json report.md memory.md interaction.csv.gz
selection.csv.gz configurations.json decisions.json rankings.csv candidate_edges.csv score_distributions.csv
score_stability.csv score_coverage.csv""".split())
COMPACT=REQUIRED
LABELS=dict(dev1='U0–U5 和方向强度',dev2='随机与打乱对照',dev3='学习率调度',
            confirm='独立十启动确认',final='独立复算')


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


def estimated_starts(queue):
    """Slurm can estimate only a subset of pending slots. Missing estimates are harmless."""
    wanted = {r['id'] for r in queue if kind(r)=='等资源'}
    if not wanted:
        return {}
    try:
        output=call(['squeue','--start','-h','-u',getpass.getuser(),'-o','%i|%S'], timeout=10)
    except (OSError,RuntimeError,subprocess.SubprocessError):
        return {}
    starts={}
    now=datetime.datetime.now().isoformat(timespec='seconds')
    for line in output.splitlines():
        item,_,stamp=line.partition('|')
        jid,stamp=item.strip().partition('_')[0],stamp.strip()
        if (jid in wanted and re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d',stamp)
                and stamp>=now and stamp<starts.get(jid,'9999')):
            starts[jid]=stamp
    return starts


def scheduler(jobs, queue, history, starts=None):
    # Expand sacct's compact IDs against actual fit indices, including sparse
    # repair arrays. The queue overrides accounting; latest submission wins.
    expected = {j["id"]: dict(j, count=max(LIMITS.values())) for j in jobs}
    slots = {}
    for rows in (history, queue):
        for r in normalized(rows, expected):
            slots[r["id"], r["task"]] = r
    lines, workers, stages = [], {}, {}
    for j in jobs:
        stage, jid = j["stage"], j["id"]
        tasks = j["indices"] if j["role"] == "worker" else [""]
        counts, reasons = Counter(), set()
        for task in tasks:
            r = slots.get((jid, str(task)))
            state = kind(r) if r else "待查"
            counts[state] += 1
            if r and state in ("等上游", "等资源", "异常"):
                reasons.add(r["state"] + "/" + r["reason"])
            if j["role"] == "worker":
                workers[stage,int(task)] = (jid, state)
            else:
                stages[stage,j['role']] = state
        lines.append("  {}  {}  {}  {}  {}".format(
            stage+"."+ (j.get("band") or j["role"]), jid, "，".join(k + str(n) for k, n in counts.items()),
            " ".join(sorted(reasons)), j.get("dependency") or "").rstrip())
        if CPU and counts['等资源']:
            stamp=(starts or {}).get(jid)
            lines[-1]+=f"  预计开跑 {stamp}（集群当地时间，可能调整）" if stamp else "  暂无预计开跑时间"
    return workers, stages, lines



def package(root, revision, download):
    receipt=(root/'complete.json').read_bytes()
    doc=json.loads(receipt)
    files=doc['files']
    if (doc['run_id']!=root.name or doc['revision']!=revision or (doc['fits'],doc['groups'],doc['subsets'])!=(2075,255,163680)
            or not doc['recomputed'] or not REQUIRED<=set(files)<=COMPACT
            or sha(root/'decisions/selection.csv.gz')!=doc['selection_sha']
            or sha(root/'decisions/frozen.json')!=doc['frozen_sha']
            or sha(root/'decisions/selection.csv.gz')!=files['selection.csv.gz']):
        raise ValueError('汇总、选择锁定或复算回执不匹配')
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('complete.json',receipt)
        for name in sorted(files):
            path=root/'compact'/name
            if path.is_symlink() or path.stat().st_size>128000000 or sha(path)!=files[name]:
                raise ValueError('结果摘要不一致 '+name)
            if download:
                archive.write(path,name)
    return buffer.getvalue()


def snapshot(root,meta,queue,history,errors,collect=False,report=False,starts=None):
    workers,cpu,detail=scheduler(meta['jobs'],queue,history,starts)
    rev=meta['revision']
    registered=plans(root)
    active=[]
    issues=[]
    counts=Counter()
    branches=Counter()
    numeric=Counter()
    rows=[]
    last=''
    for stage in d.STAGES[:-1]:
        if stage not in registered:
            rows.append(f"  {stage} {LABELS[stage]}   待上游确定，最多 {LIMITS[stage]} 项")
            continue
        plan=registered[stage]
        c=plan['counts']
        sealed=(root/'seals'/(stage+'.json')).is_file()
        done=0
        for i,t in enumerate(plan['tasks']):
            jid,state=workers.get((stage,i),('','未登记'))
            path=folder(root,t)
            b=f"p{t['config']['p']} {len(t['config']['hidden'])}层"
            branches[b,'plan']+=1
            counts['plan']+=1
            if valid(root,t,rev,False):
                item=read(path/'done.json')
                done+=1
                counts['done']+=1
                branches[b,'done']+=1
                last=max(last,item.get('finished',''))
                if item['numeric_failure']:
                    numeric[item['numeric_failure']]+=1
                continue
            if state in ('异常','完成') or (sealed and state not in ('等上游','等资源','运行')):
                issues.append(f'{stage} {jid}_{i} {state}，缺少有效记录 {path}')
            if state=='运行':
                p=read(path/'progress.json')
                if p and p.get('array')==jid:
                    if CPU:
                        resource=f"  {p['cpu_threads']} 线程" if p.get('cpu_threads') else ""
                        if p.get('peak_rss_mb'):
                            resource+=f"  峰值内存 {p['peak_rss_mb']:.0f} MiB"
                    else:
                        resource=f"  峰值 {p['peak_gpu_mb']:.0f} MiB"
                    active.append((p['updated'],f"{stage} {jid}_{i} {b}  {p['step']}/{t['endpoint']} 步  "
                                   f"已用 {p['elapsed_s']:.1f} 秒"+resource))
        counts['reuse']+=c['reused']
        rows.append(f"  {stage} {LABELS[stage]}   {done}/{len(plan['tasks'])}  复用 {c['reused']}  "
                    +('已核验' if sealed else '待核验'))
    warnings=list(errors)
    payload=None
    complete=read(root/'complete.json')
    if complete:
        try:
            if counts['done']!=counts['plan'] or counts['done']!=complete['fits'] or 'final' not in registered:
                raise ValueError('端点数与回执不符')
            payload=package(root,rev,collect)
        except (KeyError,OSError,ValueError,TypeError) as exc:
            warnings.append('汇总核验失败 '+str(exc))
    ready=payload is not None and not warnings
    failed=[s+'.'+role for (s,role),value in cpu.items() if value=='异常']
    pilot=read(root/'pilot/accepted.json')
    final=cpu.get(('final','finish'),'待上游')
    summary=('完成，已独立复算' if ready else '状态待核实' if warnings else '存在异常，检查日志'
             if issues or failed else '正在汇总' if final=='运行' else '运行或排队' if queue else '等待调度更新')
    state=dict(run_id=root.name,revision=rev,scheduler_ok=not errors,remote_complete=ready,
               recomputed=payload is not None,summary=summary,verified=counts['done'],counts=counts,
               numerical=sum(numeric.values()),infrastructure=len(issues)+len(failed),
               warnings=warnings,pilot_passed=bool(pilot.get('ok')),jobs=[j['id'] for j in meta['jobs']])
    lines=[summary+' | '+root.name+' | '+datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
           f"{'CPU' if CPU else 'GPU'} 预检 {'通过' if state['pilot_passed'] else cpu.get(('pilot','pilot'),'待提交')}   "
           f"汇总 {final}   最后写入 {last or '暂无'}",
           f"正式记录 {counts['done']}/2075  当前已登记 {counts['plan']}  复用 L0 {counts['reuse']}",
           f"数值失败 {state['numerical']} {dict(numeric) or ''}  任务缺口或调度异常 {state['infrastructure']}  "
           f"历史异常日志 {len(list((root/'errors').glob('*.json')))}",
           *rows,'  '+'  '.join(f"{b} {branches[b,'done']}/{v}" for (b,k),v in branches.items() if k=='plan'),
           'Slurm 作业与依赖',*detail]
    if registered:
        dec=next(reversed(registered.values()))['decisions']
        if dec.get('u4'):
            lines.append(f"仅按开发 A 选择   U4★ {dec['u4']}   U★ {dec.get('u_star','待定')}   L★ {dec.get('l_star','待定')}")
    lines.extend(f"{msg}  {stamp}" for stamp,msg in sorted(active,reverse=True)[:3])
    lines.extend([*failed,*issues[:5],*warnings,'日志 '+str(root/'logs')+'   作业登记 '+str(root/'jobs.json')])
    if ready:
        path=root/'compact'/('report.md' if report else 'memory.md')
        lines.extend(['报告 '+str(root/'compact/report.md'),path.read_text(encoding='utf8')])
    elif report:
        lines.append('完成 A 锁定、B 评分与独立复算后自动生成报告。')
    if collect:
        lines.append('NFLOW_STATUS:'+json.dumps(state,ensure_ascii=True,separators=(',',':')))
        if ready:
            lines.append('NFLOW_BUNDLE:'+base64.b64encode(payload).decode('ascii'))
    return '\n'.join(lines),state


def main():
    p=argparse.ArgumentParser(description='在当前 MSI 终端查看 U 初始化与十启动实验。退出监控不影响训练。')
    p.add_argument('--collect',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--watch','-w',action='store_true',help='每分钟刷新，结束时显示结论')
    p.add_argument('--report',action='store_true',help='复算后显示完整报告')
    args=p.parse_args()
    if args.watch and args.collect:
        p.error('Cannot combine watch and collect')
    while True:
        meta=registry(ROOT)
        q,a,e=query([j['id'] for j in meta['jobs']])
        starts=estimated_starts(q) if CPU else None
        output,state=snapshot(ROOT,meta,q,a,e,args.collect,args.report,starts)
        if args.watch and sys.stdout.isatty():
            print('\033[2J\033[H',end='')
        print(output,flush=True)
        if not args.watch or state['remote_complete'] or (not q and state['infrastructure']):
            return 2 if state['warnings'] else 0
        time.sleep(60)


if __name__=='__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
