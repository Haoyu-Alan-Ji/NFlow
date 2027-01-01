"""Return only the verified GH study and check all A winners locally."""
import argparse
import base64
from collections import defaultdict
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
from . import RUN, BASE, PRIOR, PRIOR_REV, OLD, OLD_REV, REMOTE, design as d
from .deploy import LOCAL
from .status import check_files, decision_counts, valid_counts, MAX_FILE, MAX_TOTAL


WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / 'results/bnn/gh425' / RUN
MODULE = 'experiments.bnn.gh425.'


OLD_DIR = WORK/'results/bnn/gh500'/OLD
PRIOR_DIR = WORK/'results/bnn/gh103'/PRIOR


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


def _historical(runs,choices,doc):
    """Verify the two archived locks, and A1 by the original sign before ranking."""
    old = _published(OLD_DIR,OLD,OLD_REV,doc['old_selection_sha'],('runs.csv','choices.csv'))
    prior = _published(PRIOR_DIR,PRIOR,PRIOR_REV,doc['prior_selection_sha'],
                       ('runs.csv','choices.csv','reference.csv'))
    baseline = _index(prior,'reference.csv')
    old_runs = _index(old,'runs.csv')
    prior_runs = _index(prior,'runs.csv')
    for t in d.historical():
        name,s,r,seed = _key(t)
        row = runs[_key(t)]
        initial = baseline['S-L1',s,r,seed]
        sign = _number(initial['tau0'])
        if sign != d.original_m(seed):
            raise ValueError('输入阈值原始符号或随机流不符')
        if name=='L1' or (name=='A1' and sign>=0):
            source = old_runs['S-L1',s,r,seed]
        else:
            source = prior_runs['1' if name=='A1' else '2B',s,r,seed]
        if (any(row[k]!=source[k] for k in ('steps','numeric_failure','eligible'))
                or _number(row['mse_a'])!=_number(source['mse_a'])):
            raise ValueError('历史轨迹与原始 A 预测不符')
    seen = set()
    for tables,old_name,name in ((old,'S-L1','L1'),(prior,'2B','C5')):
        for original in _table(tables,'choices.csv'):
            if original['name']!=old_name:
                continue
            key = name,int(original['data_seed'])
            row = choices.get(key)
            if (not row or key in seen or any(row[k]!=original[k] for k in
                    ('r','run_seed','mode','missing','pool_size','n_valid','reason'))
                    or _number(row['mse_a'])!=_number(original['mse_a'])):
                raise ValueError('历史选择不符')
            seen.add(key)
    if len(seen)!=10:
        raise ValueError('历史选择不全')


def _check_pairs(files,runs):
    pairs = _index(files,'paired.csv')
    if set(pairs) != {key for key in runs if key[0]!='L1'}:
        raise ValueError('缺少或重复配对')
    for key,pair in pairs.items():
        row,original = runs[key],runs[('L1',*key[1:])]
        same = row['physical_id']==original['physical_id']
        if (pair['baseline']!='L1' or pair['same_trajectory']!=str(same)
                or any(pair[field]!=row[field] or pair['old_'+field]!=original[field]
                       for field in ('physical_id','mse_a','selected','corrected','r2','K'))):
            raise ValueError('配对未使用同一启动及 L1 参照')
        old,new = original['corrected']=='True',row['corrected']=='True'
        if pair['gained']!=str(new and not old) or pair['lost']!=str(old and not new):
            raise ValueError('配对成败变动不符')


def verify_tables(files, doc):
    """Rebuild all 100 five-start decisions from the exported A losses."""
    summary = json.loads(files['summary.json'])
    if (doc['run_id'] != RUN or not valid_counts(doc) or doc['recomputed'] is not True
            or not decision_counts(summary)
            or (summary['runs'],summary['new_runs'],summary['history_runs']) != (500,425,64)
            or summary['physical_runs'] != 489 or summary['planned_updates'] != d.UPDATES or summary['run_id'] != RUN
            or summary['revision'] != doc['revision'] or summary['device'] != 'cpu'
            or not files['report.md'].decode('utf8').strip()):
        raise ValueError('批次、设备或规模不匹配')
    runs = _index(files,'runs.csv')
    candidates = _index(files,'candidates.csv')
    resources = _index(files,'resources.csv')
    tasks = d.tasks()
    if (set(resources)!=set(map(_key,tasks)) or sum(int(x['updates']) for x in resources.values())!=summary['updates']
            or sum(bool(x['numeric_failure']) for x in resources.values())!=summary['numeric_failures']):
        raise ValueError('新增轨迹、实际更新数或数值失败数不符')
    for t in tasks:
        r = resources[_key(t)]
        if (int(r['planned_updates'])!=t['updates'] or not 0<=int(r['updates'])<=t['updates']
                or (not r['numeric_failure'] and int(r['updates'])!=t['updates'])):
            raise ValueError('新增拟合或续训步数不符')
    grid = d.candidates()
    if set(runs)!=set(map(_key,grid)) or set(candidates)!=set(runs):
        raise ValueError('正式轨迹或候选位置不符')
    _check_pairs(files,runs)
    pools = defaultdict(list)
    for t in grid:
        k = _key(t)
        row = runs[k]
        mse = _number(row['mse_a'])
        identity = ('group','config_id','pool_id','physical_id','source_run')
        source = 'new' if t['source_run']==RUN else 'recombined' if t['name']=='A1' else 'history'
        rev = doc['revision'] if source=='new' else OLD_REV if t['source_run']==OLD else PRIOR_REV
        if (any(str(t[v]) != row[v] for v in identity)
                or row['source']!=source or row['source_revision']!=rev
                or not 0 <= int(row['steps']) <= 2000 or (not row['numeric_failure'] and int(row['steps']) != 2000)
                or (mse is not None and (row['numeric_failure'] or mse < 0))
                or (k in resources and row['numeric_failure'] != resources[k]['numeric_failure'])):
            raise ValueError('拟合配置、物理身份、失败标记或 A 损失不符')
        c = candidates[k]
        fields = identity + ('steps','numeric_failure','mse_a','selected','rank_a','eligible','source','source_revision')
        if any(c[v]!=row[v] for v in fields) or c['eligible']!=str(mse is not None):
            raise ValueError('候选与逐次结果不匹配')
        pools[t['pool_id']].append(c)
    choices = {}
    for row in _table(files,'choices.csv'):
        pool = pools.pop(row['pool_id'],None)
        if not pool or len(pool)!=5 or int(row['pool_size'])!=5 or row['mode']!='gh5':
            raise ValueError('重复、未知或非五选一决定')
        ordered = sorted((c for c in pool if c['mse_a']),key=lambda c:(float(c['mse_a']),int(c['r'])))
        ranks = {c['r']:str(i) for i,c in enumerate(ordered,1)}
        for c in pool:
            rank = ranks.get(c['r'],'')
            if c['rank_a'] != rank or c['selected'] != str(rank=='1'):
                raise ValueError('候选排序或选中标记不一致')
        w = ordered[0] if ordered else None
        if (any(row[v] != pool[0][v] for v in ('group','name','config_id','data_seed'))
                or int(row['n_valid']) != len(ordered) or row['missing'] != str(w is None)
                or row['reason'] != ('' if w else 'no_eligible_candidate')
                or any(row[v] != (w[v] if w else '') for v in
                       ('r','run_seed','mse_a','physical_id','source_run','source_revision'))):
            raise ValueError('五选一胜者或缺失原因不一致')
        choices[row['name'],int(row['data_seed'])] = row
    groups = {name:25 for name in d.ALL}
    for row in _table(files,'overview.csv'):
        if groups.pop(row['name'],None) != int(row['planned']):
            raise ValueError('概览口径不符')
    if groups or pools or len(choices)!=100:
        raise ValueError('缺少汇总或决定')
    _historical(runs,choices,doc)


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
    checks = ('runs.csv','choices.csv','candidates.csv','overview.csv','summary.json','report.md',
              'paired.csv','resources.csv')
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
    parser.add_argument('--session', action='store_true', default=os.getenv('NFLOW_GH425_SESSION') == RUN)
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
