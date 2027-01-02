"""Verify all full-pool and subset X6 choices after collecting lightweight results."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from ..msi_bnn.client import msi_host
from ..msi_bnn.common import now, read, sha, write
from ..u_init.monitor import _table, _number
from . import RUN, BASE, PRIOR, PRIOR_REV, REMOTE, design as d
from .deploy import LOCAL
from .status import check_files, decision_counts, valid_counts, MAX_FILE, MAX_TOTAL


WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / 'results/bnn/x6ten' / RUN
MODULE = 'experiments.bnn.x6ten.'


PRIOR_DIR = WORK/'results/bnn/gh175'/PRIOR


def _key(row):
    return row['name'],int(row['data_seed']),int(row['r']),int(row['run_seed'])


def _index(files,name):
    data = {}
    for row in _table(files,name):
        k = _key(row)
        if k in data:
            raise ValueError('重复轨迹 '+name)
        data[k] = row
    return data


def _published(directory, batch, rev, expected_lock, names):
    receipt = read(directory/'receipt.json')
    if (receipt['run_id'] != batch or receipt['revision'] != rev or not receipt['recomputed']
            or receipt['selection_sha'] != expected_lock):
        raise ValueError('历史锁定摘要或批次不符 '+batch)
    tables = {}
    for name in names:
        path = directory/name
        try:
            raw = path.read_bytes()
        except (FileNotFoundError,PermissionError):
            # A Git checkout may omit the local CSV. Read only the frozen baseline.
            raw = subprocess.check_output(['git','show',BASE+':'+path.relative_to(WORK).as_posix()],cwd=WORK)
        expected = receipt['published_tables_sha256'][name]
        if all(hashlib.sha256(v).hexdigest() != expected for v in (raw,raw.replace(b'\r\n',b'\n'))):
            raise ValueError('历史表摘要不符 '+name)
        tables[name] = raw
    return tables


def _historical(candidates, choices, doc):
    """Check the 25 original X6 fits and the five fixed ordinary decisions."""
    published = _published(PRIOR_DIR, PRIOR, PRIOR_REV, doc['prior_selection_sha'],
                          ('runs.csv','choices.csv'))
    original = _index(published,'runs.csv')
    for t in d.historical():
        k = _key(t)
        row, source = candidates[k], original['X6',*k[1:]]
        if (any(row[h]!=source[h] for h in ('physical_id','source_run','steps','numeric_failure','eligible','all_hidden'))
                or _number(row['mse_a'])!=_number(source['mse_a'])):
            raise ValueError('历史 X6 候选与 GH175 不符')
    old = {int(c['data_seed']):c for c in _table(published,'choices.csv') if c['name']=='X6'}
    if set(old)!=set(d.CONFIRM):
        raise ValueError('历史 X6 选择不全')
    for seed, ref in old.items():
        row = choices['W1',seed,'five_plain']
        if (any(row[v]!=ref[v] for v in ('r','run_seed','physical_id','source_run','missing'))
                or _number(row['mse_a'])!=_number(ref['mse_a'])):
            raise ValueError('固定五选一与 GH175 不符')


def _compare(rows, expected, keys, fields):
    """Compare an exact set of decisions, including all pairs of overlapping subsets."""
    def key(row):
        return tuple(str(row[k]) for k in keys)
    pending = {key(r):r for r in expected}
    if len(pending) != len(expected):
        raise ValueError('重复的决定标识')
    for row in rows:
        ref = pending.pop(key(row), None)
        if not ref or any(row[k] != ('' if ref[k] is None else str(ref[k])) for k in fields):
            raise ValueError('选模结果与 A 损失和可观测隐藏结构不一致')
    if pending:
        raise ValueError('缺少选模结果')


def verify_tables(files, doc):
    """Use the unrounded A loss, original index and full-hidden flag to redo every selection."""
    from . import selection
    summary = json.loads(files['summary.json'])
    if (doc['run_id'] != RUN or not valid_counts(doc) or doc['recomputed'] is not True
            or not decision_counts(summary)
            or (summary['runs'],summary['new_runs'],summary['history_runs']) != (200,175,25)
            or summary['planned_updates'] != d.UPDATES or summary['run_id'] != RUN
            or summary['revision'] != doc['revision'] or summary['device'] != 'cpu'
            or not files['report.md'].decode('utf8').strip()):
        raise ValueError('批次、设备或规模不匹配')
    runs, candidates = _index(files,'runs.csv'), _index(files,'candidates.csv')
    resources = _index(files,'resources.csv')
    grid = d.candidates()
    if (set(runs)!=set(map(_key,grid)) or set(candidates)!=set(runs)
            or set(resources)!=set(map(_key,d.tasks()))
            or sum(int(r['updates']) for r in resources.values())!=summary['updates']):
        raise ValueError('候选与新计算轨迹或更新数不完整')
    rows = []
    for t in grid:
        k = _key(t)
        run, c = runs[k], candidates[k]
        steps, loss = int(c['steps']), _number(c['mse_a'])
        past = t['source_run']==PRIOR
        revision = PRIOR_REV if past else doc['revision']
        identity = ('group','scenario','config_id','pool_id','physical_id','source_run','fixed5')
        if (any(str(t[v]) != c[v] for v in identity)
                or c['source_revision']!=revision or not 0 <= steps <= t['endpoint']
                or (not c['numeric_failure'] and steps!=t['endpoint'])
                or (loss is not None and (c['numeric_failure'] or loss < 0))
                or c['eligible']!=str(loss is not None)
                or c['all_hidden'] not in ('True','False','')
                or (loss is not None and not c['all_hidden'])):
            raise ValueError('拟合配置、原始编号、资格或验证 A 损失不符')
        if not past:
            r = resources[k]
            if (r['physical_id']!=t['physical_id'] or r['numeric_failure']!=c['numeric_failure']
                    or not 0<=int(r['updates'])<=t['updates']
                    or (not r['numeric_failure'] and int(r['updates'])!=t['updates'])):
                raise ValueError('新增拟合或更新数不符')
        if any(c[v]!=run[v] for v in identity+('steps','numeric_failure','mse_a','eligible','source_revision')):
            raise ValueError('候选和逐次结果不符')
        rows.append(dict(t, steps=steps, numeric_failure=c['numeric_failure'], eligible=loss is not None,
                         mse_a=loss, all_hidden=c['all_hidden']=='True' if c['all_hidden'] else None,
                         source_revision=revision))
    expected, subsets = selection.decisions(rows)
    actual = list(_table(files,'choices.csv'))
    fields = ('rule','r','run_seed','missing','rank_a','switched')
    _compare(actual, expected, ('name','data_seed','mode'), fields+('physical_id','source_run','mse_a'))
    _compare(_table(files,'subsets.csv.gz'), subsets, ('name','data_seed','subset','rule'), fields)
    choices = {(r['name'],int(r['data_seed']),r['mode']):r for r in actual}
    _historical(candidates, choices, doc)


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
    checks = ('runs.csv','choices.csv','candidates.csv','subsets.csv.gz','summary.json','report.md','resources.csv')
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
    parser.add_argument('--session', action='store_true', default=os.getenv('NFLOW_X6TEN_SESSION') == RUN)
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
        incoming(stream, revision)
        print('本机已收取并核验', RESULT/'report.md')
    else:
        print('等待 MSI 独立复算与回传。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
