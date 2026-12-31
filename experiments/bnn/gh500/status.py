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
from .protocol import ROOT, RUN, folder, valid, replay_valid
from .schedule import COUNTS, TOTAL, band


REQUIRED = set("""report.md summary.json overview.csv runs.csv choices.csv candidates.csv policy.csv
policy_by_data.csv paired.csv paired_by_data.csv failures.csv costs.csv resources.csv trajectory.csv.gz
trace_summary.csv inclusion.csv.gz interactions.csv.gz degrees.csv focus9320.csv missed.csv recovery.csv alignment.csv pair_support.csv""".split())
MAX_FILE = 512_000_000
MAX_TOTAL = 1_200_000_000
LABEL = dict(pilot='独立预检', handoff='自动接续', data='准备数据', selection='锁定 A 选择',
             replay='三对交互差分', final='复算与报告',
             guard='尾部检测与重投', **{k:k for k in COUNTS})


def check_files(names):
    if set(names) != REQUIRED:
        raise ValueError('轻量结果名称或必需表不符')


def valid_counts(doc):
    return all((doc[k+'fits'], doc[k+'groups'], doc[k+'decisions']) == counts for k,counts in
               (('',(600,120,120)), ('new_', (500,100,100)), ('history_', (100,20,20))))


def lock_valid(lock, rev):
    return (lock.get('revision'), lock.get('groups'), lock.get('decisions'), lock.get('history_groups'),
            lock.get('history_decisions')) == (rev, 100, 100, 20, 20)


def package(root, revision, download, target=None):
    raw = (root/'complete.json').read_bytes()
    receipt = json.loads(raw)
    files = receipt['files']
    check_files(files)
    lock = read(root/'decisions/frozen.json')
    if (receipt['run_id'] != RUN or receipt['revision'] != revision or not receipt['recomputed']
            or not valid_counts(receipt) or not lock_valid(lock, revision)
            or receipt['prior_selection_sha'] != read(root/'prior.json')['selection_sha']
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
                current[role] = status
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
    tasks = read(root/'manifest.json')['tasks']
    if tasks != d.tasks() or any(j['id'] == '' for j in jobs):
        raise ValueError('清单与批次不符')
    issues = []
    warnings = list(errors)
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
                assigned[j['role'], i] = (j['id'], slot, workers[j['id'], slot])
    counts, numeric, activations = Counter(), Counter(), Counter()
    latest = ''
    active = []
    alert = {k for k in ('pilot', 'handoff', 'prepare', 'guard', 'freeze', 'finish') if current.get(k) == '异常'}
    guard = read(root/'guard/status.json')
    batch = reg.get('batch') or {}
    if guard and guard['attempt'] != batch.get('attempt'):
        guard = {}
    recovering = current.get('guard') in ('运行','等资源','等上游') and guard.get('state') != 'error'
    if guard.get('state') == 'error':
        alert.add('guard')
    awaiting = 0
    if reg.get('batch', {}).get('released'):
        alert.discard('handoff')
    lock = read(root/'decisions/frozen.json')
    locked = lock_valid(lock, rev)
    if (root/'decisions/frozen.json').exists() and not locked:
        warnings.append('A 决定数与本批不符')
    for i, t in enumerate(tasks if assigned or (root/'complete.json').exists() else ()):
        label = band(t['config'])
        if valid(root, t, rev, False):
            row = read(folder(root, t)/'done.json')
            counts[label] += 1
            activations[t['activation']] += 1
            latest = max(latest, row.get('finished',''))
            if row.get('numeric_failure'):
                numeric[row['numeric_failure']] += 1
            if not locked:
                continue
            if replay_valid(root, t, rev, False):
                counts['replay'] += 1
                continue
            role = 'replay'
        else:
            role = 'worker'
        jid, slot, state = assigned.get((role, i), ('', '', '待提交'))
        if state in ('完成', '异常') or (not jid and current.get('finish') == '完成'):
            if role == 'worker' and recovering:
                awaiting += 1
            else:
                issues.append(f'{role} {jid}_{slot} 缺少有效回执 {d.key(t)}')
        if role == 'worker' and state == '运行':
            p = read(folder(root, t)/'progress.json')
            if p and str(p.get('array', jid)) == jid:
                memory = f"内存峰值 {p.get('peak_rss_mb',0):.0f} MiB"
                active.append((p.get('updated',''), f"{jid}_{slot} {t['name']} {t['gate']} {d.key(t)}  "
                               f"{p['step']}/2000 步  已用 {p.get('elapsed_s',0):.1f} 秒  {memory}"))
    verified = sum(counts[k] for k in COUNTS)
    pilot_ok = bool(read(root/'pilot/receipt.json').get('ok'))
    pilot_count = 20 if pilot_ok else sum(valid(root/'pilot', t, rev, False) for t in d.pilots())
    payload = None
    if (root/'complete.json').is_file():
        try:
            if not locked or verified != TOTAL or counts['replay'] != TOTAL:
                raise ValueError('训练、差分与独立复算回执不符')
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
                 activations=dict(activations), decisions=100 if locked else 0,
                 history_decisions=20 if locked else 0,
                 numerical=sum(numeric.values()), infrastructure=infrastructure, locked=locked,
                 warnings=warnings, pilot_passed=pilot_ok, pilot_count=pilot_count, guard=guard,
                 awaiting_guard=awaiting, jobs=[j['id'] for j in jobs])
    stamp = datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    output = [f"{summary}  |  {RUN}  |  {stamp}",
              f"CPU 预检 {'通过' if pilot_ok else current.get('pilot','未登记')}  "
              f"预检拟合 {pilot_count}/20   最新正式训练记录 {latest or '暂无'}",
              f"新增拟合 {verified}/{TOTAL}   验证集 A 五选一{'已锁定 100/100，历史 20 池沿用原锁' if locked else '待锁定'}   交互差分 {counts['replay']}/{TOTAL}",
              '  '.join(f'{LABEL[k]} {counts[k]}/{n}' for k,n in COUNTS.items()),
              '  '.join(f'{k} {activations[k]}/250' for k in d.ACTIVATIONS),
              f"数值失败 {state['numerical']} {dict(numeric) or ''}  缺口或异常 {infrastructure}  "
              f"历史异常日志 {len(list((root/'errors').glob('*.json')))}",
              'Slurm 作业与依赖，数组计数按分片', *lines]
    if guard:
        output.append(f"尾部检测 {guard['state']}  {guard['updated']}  疑似卡顿 {len(guard['suspects'])}  "
                      f"已请求取消 {guard['cancelled']}  已补跑 {guard['retried']}  "
                      f"待核对 {awaiting}  补跑耗尽 {guard['exhausted']}  {guard.get('detail','')}")
        for s in guard['suspects'][:5]:
            output.append(f"  {s['job']}  第{s['step']}步  {s['reason']}  连续{s['checks']}次  "
                          f"距上次更新 {s['idle_s']} 秒")
    output.extend(f'{msg}  {at}' for at, msg in sorted(active, reverse=True)[:4])
    output.extend([*sorted(alert), *issues[:5], *warnings, '日志 '+str(root/'logs')+'   登记 '+str(root/'jobs.json')])
    if ready:
        output.append('合并分析 600 次，含原批 100 次，120 个 GH 五选一池。')
        path = root/'compact/report.md'
        output.append('报告 '+str(path))
        if report:
            output.append(path.read_text(encoding='utf8'))
    elif report:
        output.append('等待全部 A 锁定、交互差分和独立复算。')
    if collect:
        output.append('NFLOW_STATUS:'+json.dumps(state, ensure_ascii=True, separators=(',', ':')))
        if ready and target is None:
            output.append('NFLOW_BUNDLE:'+base64.b64encode(payload).decode('ascii'))
    return '\n'.join(output), state


def main():
    from ..u_init.status import registry
    parser = argparse.ArgumentParser(description='MSI 上查询 GH 窗口、容量与步长实验。退出监控不会取消实验。')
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
