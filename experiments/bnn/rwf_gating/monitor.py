"""Collect the RWF study after MSI recomputation and rebuild every A choice from lightweight files."""
import argparse
import base64
from collections import defaultdict
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from ..msi_bnn.client import msi_host
from ..msi_bnn.common import now, read, sha, write
from ..u_init.monitor import _save_new, _group, _table, _number
from . import CPU, RUN, REMOTE, design as d
from .deploy import LOCAL
from .status import check_files, MAX_FILE, MAX_TOTAL


WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / 'results/bnn/rwf_gating' / RUN
MODULE = 'experiments.bnn.rwf_gating.'


def verify_choices(files):
    """Rebuild all masks from completion, numerical flags and unrounded A scores only."""
    tasks = {(_group(t), t['r']): t for t in d.tasks()}
    groups = defaultdict(list)
    failures = 0
    for row in _table(files, 'runs.csv'):
        key, r = _group(row), int(row['r'])
        t = tasks.pop((key, r), None)
        if (not t or int(row['run_seed']) != t['run_seed'] or not 0 <= int(row['steps']) <= 2000
                or (not row['numeric_failure'] and int(row['steps']) != 2000)):
            raise ValueError('重复、未知或不完整的启动')
        failures += bool(row['numeric_failure'])
        mse = _number(row['mse_a'])
        starts = groups[key]
        if not row['numeric_failure'] and mse is not None:
            starts.append((mse, r))
    if tasks or len(groups) != 240:
        raise ValueError('启动清单不完整')
    for starts in groups.values():
        starts.sort()
    masks = {key: bytearray(1024) for key in groups}
    winners = {}
    for row in _table(files, 'subset_choices.csv.gz'):
        key, mask = _group(row), int(row['mask'])
        if (key not in groups or not 0 < mask < 1024 or mask.bit_count() != int(row['k'])
                or masks[key][mask]):
            raise ValueError('重复或无效的启动子集')
        masks[key][mask] = 1
        mse, r = next(((v, i) for v, i in groups[key] if mask & (1 << i)), (None, None))
        if row['r'] != ('' if r is None else str(r)) or _number(row['mse_a']) != mse:
            raise ValueError('A 最小误差选择与回传结果不同')
        if mask in (31, 1023):
            winners[key, mask] = row['r']
    if any(sum(seen) != 1023 for seen in masks.values()):
        raise ValueError('A 子集选择不完整')
    for row in _table(files, 'winners.csv'):
        key, mask = _group(row), int(row['mask'])
        if (winners.pop((key, mask), None) != row['r']
                or row['mode'] != {31: 'first5', 1023: 'best10'}.get(mask)):
            raise ValueError('前五或十选一与锁定结果不符')
    if winners:
        raise ValueError('缺少固定前五或十选一记录')
    return failures


def verify_tables(files, doc):
    summary = json.loads(files['summary.json'])
    expected = (2400, 240, 245520)
    if ((summary['runs'], summary['groups'], summary['subsets']) != expected
            or (doc['fits'], doc['groups'], doc['subsets']) != expected
            or summary['run_id'] != RUN or summary['revision'] != doc['revision']
            or not files['report.md'].decode('utf8').strip()
            or verify_choices(files) != summary['numeric_failures']):
        raise ValueError('报告或样本量不完整')
    configs = {(c['scenario'], c['id']) for c in d.configs()}
    overview = [(r['scenario'], r['config_id']) for r in _table(files, 'overview.csv')]
    if set(overview) != configs or len(overview) != 24:
        raise ValueError('正式配置与概览不符')
    for name, column, sizes in [
            ('policy.csv', 'mode', dict(single=100, first5=10, best10=10, enum5=2520)),
            ('k_summary.csv', 'k', {str(k): 10*math.comb(10, k) for k in range(1,11)})]:
        expected = {(key, mode): n for key in configs for mode, n in sizes.items()}
        for row in _table(files, name):
            key = (row['scenario'], row['config_id'])
            n = expected.pop((key, row[column]), None)
            if n != int(row['planned_n']) or not 0 <= int(row['corrected_n']) <= int(row['success_n']) <= n:
                raise ValueError('统计分母或成功次数不符 '+name)
        if expected:
            raise ValueError('缺失预算记录 '+name)


def incoming(payload, revision):
    """Decode the base64 envelope incrementally. Never materialize the full bundle in RAM."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LOCAL) as stage:
        temp = Path(stage)
        archive = temp/'received.zip'
        with archive.open('wb') as f:
            for line in ([payload] if isinstance(payload,(bytes,str)) else payload):
                f.write(base64.b64decode(line.strip(), validate=True))
                if f.tell() > MAX_TOTAL + 4_000_000:
                    raise ValueError('结果包超过轻量文件上限')
        return unpack(archive, revision)


def unpack(archive, revision):
    temp = archive.parent
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist()) - {'complete.json'}
        check_files(names)
        if ('complete.json' not in z.namelist() or len(z.namelist()) != len(names)+1
                or sum(x.file_size for x in z.infolist()) > MAX_TOTAL
                or any(x.file_size > MAX_FILE for x in z.infolist())):
            raise ValueError('结果包文件名称或大小异常')
        doc = json.loads(z.read('complete.json'))
        if (doc['run_id'] != RUN or doc['revision'] != revision or doc['recomputed'] is not True
                or set(doc['files']) != names):
            raise ValueError('批次、版本或独立复算回执不符')
        for name in sorted(names):
            with z.open(name) as source, (temp/name).open('xb') as target:
                shutil.copyfileobj(source, target, length=1<<20)
            if sha(temp/name) != doc['files'][name]:
                raise ValueError('文件摘要不符 '+name)
    checks = ('runs.csv','subset_choices.csv.gz','winners.csv','overview.csv','policy.csv',
              'k_summary.csv','summary.json','report.md')
    files = {k:(temp/k).read_bytes() for k in checks}
    verify_tables(files, doc)
    receipt = LOCAL/'received.json'
    try:
        if ((receipt.exists() and read(receipt) != doc)
                or any((RESULT/k).exists() and sha(RESULT/k) != doc['files'][k] for k in names)):
            raise FileExistsError('本机文件不同')
        RESULT.mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            if not (RESULT/name).exists():
                os.link(temp/name, RESULT/name)
            if sha(RESULT/name) != doc['files'][name]:
                raise FileExistsError(name)
        write(receipt, doc, True)
    except FileExistsError:
        pending = LOCAL/'pending-results.zip'
        if not pending.exists():
            os.link(archive, pending)
        raise FileExistsError(f'保留本地不同版本，待合并文件见 {LOCAL}') from None
    return doc


def update_notes(doc):
    """Add a result pointer once; never rewrite an edited note."""
    tag, end = f'<!-- {RUN}-verified -->', f'<!-- /{RUN}-verified -->'
    loc = f'../results/bnn/rwf_gating/{RUN}'
    device = 'CPU' if CPU else 'GPU'
    published = (RESULT.parent/'README.md').is_file() and (RESULT/'receipt.json').is_file()
    link = '../results/bnn/rwf_gating/README.md' if published else loc+'/report.md'
    report = f'[RWF 与分层门控 {device} 报告]({link})'
    summary = read(RESULT/'summary.json')
    blocks = {
        'STATE': (f'{report}已从 MSI 回传并核验。24 个配置，2,400 个正式启动，'
                  f'数值失败 {summary["numeric_failures"]} 次。运行源码摘要 {doc["revision"]}。'),
        'REPORT': (f'{report} · [配置概览]({loc}/overview.csv) · [逐次结果]({loc}/runs.csv) · '
                   f'[固定前五与十次选择]({loc}/winners.csv) · [配对差]({loc}/paired.csv)\n\n'
                   '按未舍入 A 误差独立重建了 240 组共 245,520 个非空子集的选择，均与回传文件一致。'),
        'ONGOING': (f'{report}已完成独立复算与本地回传。推断单位为 10 份独立数据。'
                    '后续方向需结合交互恢复、预测、失败分型与计算代价讨论。'),
    }
    receipt = LOCAL/'notes.json'
    conflicts = []
    for name, body in blocks.items():
        path = WORK/'codex'/(name+'.md')
        mark = f'{tag}\n## {doc["finished"][:10]} · RWF 与分层门控回传\n\n{body}\n{end}'
        raw = path.read_bytes() if path.is_file() else b''
        text = raw.decode('utf8').replace('\r\n', '\n')
        if mark in text:
            continue
        if (not raw or tag in text or end in text or receipt.exists() or '<<<<<<<' in text
                or path.read_bytes() != raw):
            conflicts.append(name)
            _save_new(LOCAL/('pending-'+name+'.md'), (mark+'\n').encode())
            continue
        suffix = ('\n' if raw.endswith(b'\n') else '\n\n') + mark + '\n'
        with path.open('ab') as f:
            f.write(suffix.replace('\n', '\r\n' if b'\r\n' in raw else '\n').encode())
    if conflicts:
        print('已有人工修改，保留原文。待合并文件', LOCAL, conflicts)
        return False
    if not receipt.exists():
        write(receipt, dict(updated=now(), files=list(blocks), run_id=RUN), True)
    return True


def request(action, session):
    if action not in ('status', 'recover'):
        raise ValueError(action)
    if session:
        rc = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', MODULE+'deploy', action],
                            cwd=WORK, stdout=subprocess.DEVNULL).returncode
        if rc and not (LOCAL/(action+'.done')).exists():
            raise RuntimeError('当前部署连接已断开')
        return rc, (LOCAL/(action+'.output')).open('rb')
    target = 'status --collect' if action == 'status' else 'schedule recover'
    command = (f"""bash -lc 'umask 077 && cd "$HOME/{REMOTE}/src" && source ../activate.sh """
               f"""&& python -Bu -m {MODULE}{target}'""")
    output = tempfile.TemporaryFile(dir=LOCAL)
    try:
        proc = subprocess.run(['ssh.exe', '-T', '-o', 'StrictHostKeyChecking=yes', '-o',
                               'ConnectTimeout=25', msi_host(), command], stdout=output)
        output.seek(0)
        return proc.returncode, output
    except BaseException:
        output.close()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', action='store_true', default=os.getenv('NFLOW_RWF_SESSION') == RUN)
    parser.add_argument('--recover', action='store_true', help='resume gaps only')
    args = parser.parse_args()
    rc, stream = request('recover' if args.recover else 'status', args.session)
    with stream:
        return receive(stream, rc, args.recover)


def receive(stream, rc, recover=False):
    for line in stream:
        if line.startswith(b'NFLOW_STATUS:'):
            break
        print(line.decode('utf8','replace').rstrip())
    else:
        if recover:
            return rc
        print('缺少调度回执。')
        return rc or 2
    if rc:
        print('连接或调度状态异常，不能确认整批完成。')
        return rc
    state = json.loads(line.split(b':',1)[1])
    revision = read(LOCAL/'source.json')['revision']
    if state['run_id'] != RUN or state['revision'] != revision or not state['scheduler_ok']:
        raise ValueError('批次、运行快照或调度状态不匹配')
    write(LOCAL/'last-status.json', dict(state, queried=now()))
    if state['remote_complete']:
        if stream.readline().strip() != b'NFLOW_BUNDLE:':
            raise ValueError('缺少回传包')
        doc = incoming(stream, revision)
        print('本机已收取并核验', RESULT/'report.md')
        print('研究记录已更新' if update_notes(doc) else '研究记录待合并')
    else:
        print('等待 MSI 独立复算与回传。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
