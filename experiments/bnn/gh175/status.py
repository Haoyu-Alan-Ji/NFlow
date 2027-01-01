"""Read-only progress on MSI. Only a verified compact report is downloadable."""
import argparse
import base64
from collections import Counter
import datetime
import io
import json
import sys
import tempfile
import time
import zipfile

from ..finetune.status import kind, normalized, query, read, sha
from ..u_init.status import estimated_starts
from ..rwf_gating.status import export
from . import design as d
from .protocol import ROOT, RUN, folder, valid, replay_dir, replay_valid
from .schedule import COUNTS, TOTAL, GUARDS


REQUIRED = set("""report.md summary.json overview.csv runs.csv candidates.csv choices.csv by_data.csv
paired.csv paired_summary.csv failures.csv resources.csv dynamics.csv.gz interactions.csv.gz prefixes.csv
factorial.csv cohorts.csv factorial.svg retention.svg""".split())
MAX_FILE = 192_000_000
MAX_TOTAL = 384_000_000
LABEL = {'pilot':'独立预检', 'handoff':'自动接续', 'data':'准备数据', 'selection':'锁定 A 选择',
         'replay':'锁定后重放', 'final':'复算与报告', 'fit-check':'拟合核对', 'replay-check':'重放核对',
         'prefix':'共享前缀', 'prefix-check':'前缀核对', 'X':'交叉配置续训'}


def check_files(names):
    if set(names) != REQUIRED:
        raise ValueError('轻量结果名称或必需表不符')


def decision_counts(doc):
    fields = ('groups','decisions','candidates','new_decisions','history_decisions')
    return tuple(doc.get(k) for k in fields) == (60,60,300,35,25)


def valid_counts(doc):
    return (decision_counts(doc) and doc.get('fits') == TOTAL and doc.get('history_fits') == 125
            and doc.get('prefixes') == COUNTS['prefix'])


def lock_valid(lock, rev):
    return lock.get('revision') == rev and decision_counts(lock)


def package(root, revision, download, target=None):
    raw = (root/'complete.json').read_bytes()
    receipt = json.loads(raw)
    files = receipt['files']
    check_files(files)
    lock = read(root/'decisions/frozen.json')
    prior = read(root/'prior.json')
    if (receipt['run_id'] != RUN or receipt['revision'] != revision or not receipt['recomputed']
            or not valid_counts(receipt) or not lock_valid(lock, revision)
            or any(not prior.get(k) or receipt.get(k) != prior[k] for k in (
                'prior_selection_sha','old_selection_sha','single_selection_sha'))
            or receipt['frozen_sha'] != sha(root/'decisions/frozen.json')
            or receipt['selection_sha'] != lock['choices_sha256']
            or receipt['selection_sha'] != sha(root/'decisions/choices.json.gz')):
        raise ValueError('独立复算、A 锁定或回执不匹配')
    compact = root/'compact'
    total = len(raw)
    buffer = target if target is not None else io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr('complete.json', raw)
        for name, expected in sorted(files.items()):
            path = compact/name
            size = path.stat().st_size
            total += size
            if (path.is_symlink() or size > MAX_FILE or total > MAX_TOTAL or sha(path) != expected):
                raise ValueError('结果摘要或大小不符 '+name)
            if download:
                z.write(path, name, compress_type=zipfile.ZIP_STORED if name.endswith('.gz')
                        else zipfile.ZIP_DEFLATED)
    if target is not None:
        target.seek(0)
        return target
    return buffer.getvalue()


def scheduler(jobs, queue, history, starts):
    expected = {j['id']: dict(j, count=max(j['indices'], default=0)+1) for j in jobs}
    slots = {}
    for source in (history, queue):
        for record in normalized(source, expected):
            slots[record['id'], record['task']] = record
    lines, current, workers = [], {}, {}
    for j in jobs:
        jid, role, stage = j['id'], j['role'], j['stage']
        counts, reasons = Counter(), Counter()
        for i in j['indices'] or ['']:
            r = slots.get((jid, str(i)))
            status = kind(r) if r else '待查'
            counts[status] += 1
            if r and status in ('等资源', '异常', '等上游'):
                reasons[r['state'] if status == '异常' else r['reason']] += 1
            if j['indices']:
                workers[jid, i] = status
            else:
                current[stage if role == 'guard' else role] = status
        name = LABEL['handoff' if role == 'handoff' else stage]
        if j.get('round_no'):
            name += f" 补跑{j['round_no']}"
        detail = ' '.join(k+str(n) for k, n in counts.items())
        why = ' '.join(f'{k}×{n}' for k, n in reasons.most_common(3))
        stamp = ' 预计开跑 '+starts[jid]+'（可能变化）' if jid in starts else ''
        lines.append(f"  {name} #{j['attempt']}  {jid}  {detail}  {why}  限{j['minutes']}分钟  "
                     f"{j['dependency']}{stamp}".rstrip())
    return lines, current, workers


def snapshot(root, reg, queue, history, errors, collect=False, report=False, starts=None, target=None):
    jobs, rev = reg['jobs'], reg['revision']
    lines, current, workers = scheduler(jobs, queue, history, starts or {})
    manifest = read(root/'manifest.json')
    tasks, prefixes = manifest['tasks'], manifest['prefixes']
    if (tasks != d.tasks() or prefixes != d.prefixes()
            or reg['run_id'] != RUN or any(j['id'] == '' for j in jobs)):
        raise ValueError('清单与批次不符')
    issues = []
    warnings = list(errors)
    names = {j['id']:j['name'] for j in jobs}
    if any(r['name'] != names.get(r['id']) for r in queue+history):
        warnings.append('调度作业名与登记不符。')
    if reg.get('pending'):
        warnings.append('有尚未确认的提交，请先核对作业登记。')
    if reg.get('batch') and not reg['batch'].get('released'):
        warnings.append('正式作业链尚未放行。')
    assigned = {}
    plans = {}
    for j in jobs:
        if not j['indices']:
            continue
        n = j['attempt']
        if n not in plans:
            plans[n] = read(root/f'plans/{n}.json')
        for slot in j['indices']:
            indices = plans[n][j['stage']][slot]
            for i in indices:
                assigned[j['stage'], i] = (j['id'], slot, workers[j['id'], slot])
    counts, numeric, by_name = Counter(), Counter(), Counter()
    prefix_failures = 0
    latest, active = '', []
    batch = reg.get('batch') or {}
    attempt = batch.get('attempt')
    controllers = {j['stage'] if j['role']=='guard' else j['role'] for j in jobs
                   if j['attempt'] == attempt or not attempt}
    alert = {k for k in controllers if current.get(k) == '异常'}
    guards = {}
    for k in GUARDS:
        row = read(root/f'guard/{k}.json')
        if row and row.get('attempt') == attempt:
            guards[k] = row
            if row.get('state') == 'error':
                alert.add(k)
    awaiting = 0
    lock = read(root/'decisions/frozen.json')
    locked = lock_valid(lock, rev)
    if (root/'decisions/frozen.json').exists() and not locked:
        warnings.append('A 决定数与本批不符')
    for i, t in (*enumerate(prefixes), *enumerate(tasks)):
        label = t['group']
        stage = label
        dest = folder(root,t)
        if valid(root,t,rev,False):
            row = read(dest/'done.json')
            counts[label] += 1
            latest = max(latest, row.get('finished',''))
            by_name[t['name']] += 1
            if label == 'prefix':
                prefix_failures += bool(row.get('numeric_failure'))
                continue
            if row.get('numeric_failure'):
                numeric[row['numeric_failure']] += 1
            if not locked:
                continue
            if replay_valid(root,t,rev,False):
                counts['replay'] += 1
                continue
            stage = 'replay'
            dest = replay_dir(root,t)
        jid, slot, state = assigned.get((stage,i), ('','','待提交'))
        check = next(k for k,stages in GUARDS.items() if stage in stages)
        if state in ('完成','异常') or (not jid and current.get('finish') == '完成'):
            if current.get(check) in ('运行','等资源','等上游') and check not in alert:
                awaiting += 1
            else:
                issues.append(f'{stage} {jid}_{slot} 缺少有效回执 {d.key(t)}')
        if state == '运行':
            p = read(dest/'progress.json')
            if p and (p.get('array'),p.get('array_task')) == (jid,str(slot)):
                step = '' if stage == 'replay' else f"{p['step']}/{t['endpoint']} 步  "
                active.append((p.get('updated',''), f"{jid}_{slot} {LABEL[stage]} "
                               f"{t['name']}  数据 {t['data_seed']} / 启动 {t['r']}  {step}"
                               f"已用 {p.get('elapsed_s',0):.1f} 秒  内存峰值 {p.get('peak_rss_mb',0):.0f} MiB"))
    verified = counts['X']
    pilot_ok = bool(read(root/'pilot/receipt.json').get('ok'))
    pilot_count = len(d.NEW) if pilot_ok else sum(valid(root/'pilot',t,rev,False) for t in d.pilots())
    pilot_prefixes = len(d.PREFIXES) if pilot_ok else sum(
        valid(root/'pilot',t,rev,False) for t in d.prefixes(True))
    payload = None
    if (root/'complete.json').is_file():
        try:
            if not locked or counts['prefix'] != len(prefixes) or verified != TOTAL or counts['replay'] != TOTAL:
                raise ValueError('训练、重放与独立复算回执不符')
            payload = package(root, rev, collect, target)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            warnings.append(str(exc))
    infrastructure = len(issues) + len(alert)
    ready = payload is not None and not warnings and not infrastructure
    summary = ('完成，已独立复算' if ready else '状态待核实' if warnings else '有异常，请检查日志'
               if infrastructure else '正在复算与汇总' if current.get('finish') == '运行'
               else '运行或排队' if queue else '等待调度更新')
    state = dict(run_id=RUN, revision=rev, scheduler_ok=not errors, remote_complete=ready,
                 recomputed=payload is not None, summary=summary, verified=verified, counts=dict(counts),
                 decisions=60 if locked else 0, candidates=300 if locked else 0,
                 new_decisions=35 if locked else 0, history_decisions=25 if locked else 0,
                 prefixes=counts['prefix'], prefix_failures=prefix_failures, by_name=dict(by_name),
                 pilot_prefixes=pilot_prefixes,
                 numerical=sum(numeric.values()), infrastructure=infrastructure, locked=locked,
                 warnings=warnings, pilot_passed=pilot_ok, pilot_count=pilot_count, guards=guards,
                 awaiting_guard=awaiting, jobs=[j['id'] for j in jobs])
    stamp = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    output = [f"{summary}  |  {RUN}  |  {stamp}",
              f"CPU 预检 {'通过' if pilot_ok else current.get('pilot','未登记')}  "
              f"预检前缀 {pilot_prefixes}/5  预检终点 {pilot_count}/{len(d.NEW)}   最新训练记录 {latest or '暂无'}",
              f"共享前缀 {counts['prefix']}/{len(prefixes)}  新增终点 {verified}/{TOTAL}  验证 A 五选一 {state['decisions']}/60  重放 {counts['replay']}/{TOTAL}",
              '  '.join(f'{k} {by_name[k]}/25' for k in (*d.PREFIXES, *d.NEW)),
              f"前缀失败 {prefix_failures}  终点数值失败 {state['numerical']} {dict(numeric) or ''}  缺口或异常 {infrastructure}  等待核对 {awaiting}  "
              f"历史异常日志 {len(list((root/'errors').glob('*.json')))}",
              'Slurm 作业与依赖，数组计数按分片', *lines]
    for k,row in guards.items():
        output.append(f"{LABEL[k]} {row['state']}  {row['updated']}  已核对 {row['done']}/{row['total']}  "
                      f"已补跑 {row['retried']}  需检查 {row['exhausted']}  {row.get('detail','')}")
    output.extend(f'{msg}  {at}' for at, msg in sorted(active, reverse=True)[:4])
    output.extend([*sorted(alert), *issues[:5], *warnings, '日志 '+str(root/'logs')+'   登记 '+str(root/'jobs.json')])
    if ready:
        output.append('已复核 125 条历史轨迹、25 条历史决定和 35 条新增决定。')
        path = root/'compact/report.md'
        output.append('报告 '+str(path))
        if report:
            output.append(path.read_text(encoding='utf8'))
    elif report:
        output.append('等待全部 A 锁定、重放和独立复算。')
    if collect:
        output.append('NFLOW_STATUS:'+json.dumps(state, ensure_ascii=True, separators=(',', ':')))
        if ready and target is None:
            output.append('NFLOW_BUNDLE:'+base64.b64encode(payload).decode('ascii'))
    return '\n'.join(output), state


def main():
    from ..u_init.status import registry
    parser = argparse.ArgumentParser(description='MSI 上查询 GH175 初始化、学习率与输入门槛交叉实验。退出监控不会取消实验。')
    parser.add_argument('--collect', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--watch', '-w', action='store_true', help='每分钟刷新进度')
    parser.add_argument('--report', action='store_true', help='完成后显示报告')
    args = parser.parse_args()
    if args.watch and args.collect:
        parser.error('Cannot combine watch and collect')
    while True:
        meta = registry(ROOT)
        if meta['run_id'] != RUN:
            raise ValueError('Wrong run directory')
        q, a, errors = query([j['id'] for j in meta['jobs']])
        if args.collect:
            with tempfile.TemporaryFile(dir=ROOT) as target:
                output, state = snapshot(ROOT, meta, q, a, errors, True, args.report, estimated_starts(q), target)
                print(output, flush=True)
                if state['remote_complete']:
                    export(target)
                return 2 if state['warnings'] else 0
        output, state = snapshot(ROOT, meta, q, a, errors, False, args.report, estimated_starts(q))
        if args.watch and sys.stdout.isatty():
            print('\033[2J\033[H', end='')
        print(output, flush=True)
        if not args.watch or state['remote_complete'] or (not q and state['infrastructure']):
            return 2 if state['warnings'] else 0
        time.sleep(60)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
