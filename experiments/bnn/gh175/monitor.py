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
from . import RUN, BASE, PRIOR, PRIOR_REV, OLD, OLD_REV, SINGLE, SINGLE_REV, REMOTE, design as d
from .deploy import LOCAL
from .status import check_files, decision_counts, valid_counts, MAX_FILE, MAX_TOTAL


WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / 'results/bnn/gh175' / RUN
MODULE = 'experiments.bnn.gh175.'


SINGLE_DIR = WORK/'results/bnn/gh425'/SINGLE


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
    """GH425 already indexes all five historical cells with their original physical keys."""
    single = _published(SINGLE_DIR,SINGLE,SINGLE_REV,doc['single_selection_sha'],('runs.csv','choices.csv'))
    receipt = read(SINGLE_DIR/'receipt.json')
    if any(doc[k]!=receipt[k] for k in ('prior_selection_sha','old_selection_sha')):
        raise ValueError('历史 GH500 或 GH103 锁定摘要不符')
    prior_runs = _index(single,'runs.csv')
    for t in d.historical():
        row, source = runs[_key(t)], prior_runs[_key(t)]
        if (any(row[k]!=source[k] for k in
                ('physical_id','source_run','steps','numeric_failure','eligible','rank_a','selected'))
                or _number(row['mse_a'])!=_number(source['mse_a'])):
            raise ValueError('历史轨迹与 GH425 的原始 A 记录不符')
    seen = set()
    for original in _table(single,'choices.csv'):
        if original['name'] not in d.HISTORY:
            continue
        key = original['name'],int(original['data_seed'])
        row = choices.get(key)
        if (not row or key in seen or any(row[k]!=original[k] for k in
                ('r','run_seed','mode','missing','pool_size','n_valid','reason','physical_id','source_run'))
                or _number(row['mse_a'])!=_number(original['mse_a'])):
            raise ValueError('历史选择不符')
        seen.add(key)
    if len(seen)!=25:
        raise ValueError('历史选择不全')


def _check_pairs(files,runs,choices):
    from .stats import CONTRASTS
    expected = {(a,b,s,r,s+r) for a,b in CONTRASTS for s in d.CONFIRM for r in d.starts(s)}
    by_data = {(a,b,s) for a,b in CONTRASTS for s in d.CONFIRM}
    if len(expected)!=775 or len(by_data)!=155:
        raise ValueError('交叉配对数不符')
    for pair in _table(files,'paired.csv'):
        key = _key(pair)
        base = pair['baseline']
        if (base,*key) not in expected:
            raise ValueError('未知或重复配对')
        expected.remove((base,*key))
        row,original = runs[key],runs[(base,*key[1:])]
        if (pair['same_trajectory']!='False' or any(
                pair[field]!=row[field] or pair['old_'+field]!=original[field]
                for field in ('physical_id','mse_a','selected','corrected','r2','K'))):
            raise ValueError('配对未使用相同数据与启动编号')
        old,new = original['corrected']=='True',row['corrected']=='True'
        missing = any(x['unknown']=='True' or x['scorable']!='True' for x in (row,original))
        outcome = dict(gained=new and not old, lost=old and not new, both=old and new, neither=not old and not new)
        if (pair['missing_pair']!=str(missing)
                or any(pair[k]!=str(v and not missing) for k,v in outcome.items())):
            raise ValueError('配对成败变动或缺失不符')
    for row in _table(files,'by_data.csv'):
        a,b,s = row['baseline'],row['name'],int(row['data_seed'])
        if (a,b,s) not in by_data:
            raise ValueError('未知或重复的逐份对照')
        by_data.remove((a,b,s))
        if any(row[k]!=choices[b,s][k] or row['old_'+k]!=choices[a,s][k]
               for k in ('r','run_seed','missing','mse_a','pool_success')):
            raise ValueError('逐份对照未使用已锁定的胜者或池内成功数')
    if expected or by_data:
        raise ValueError('缺少配对或逐份对照')


def _resources(files,name,tasks,updates,failures):
    resources = _index(files,name)
    if (set(resources)!=set(map(_key,tasks)) or sum(int(x['updates']) for x in resources.values())!=updates
            or sum(bool(x['numeric_failure']) for x in resources.values())!=failures):
        raise ValueError('新增轨迹、实际更新数或数值失败数不符 '+name)
    for t in tasks:
        r = resources[_key(t)]
        if r['physical_id']!=t['physical_id']:
            raise ValueError('资源表中的物理来源不符 '+name)
        if t['group']=='prefix':
            branches=','.join(k for k in d.NEW if d.PARENT[k]==t['name'])
            if r['branches']!=branches or r['reconstructed']!=d.MATCH.get(t['name'],''):
                raise ValueError('前缀来源或分支不符')
        elif r['prefix_id']!=d.prefix_for(t)['physical_id']:
            raise ValueError('终点使用的前缀不符')
        if (int(r['planned_updates'])!=t['updates'] or not 0<=int(r['updates'])<=t['updates']
                or (not r['numeric_failure'] and int(r['updates'])!=t['updates'])):
            raise ValueError('新增拟合或续训步数不符 '+name)
    return resources


def verify_tables(files, doc):
    """Rebuild all 60 five-start decisions from the exported A losses."""
    summary = json.loads(files['summary.json'])
    if (doc['run_id'] != RUN or not valid_counts(doc) or doc['recomputed'] is not True
            or not decision_counts(summary)
            or (summary['runs'],summary['new_runs'],summary['history_runs']) != (300,175,125)
            or summary['prefixes'] != 125 or summary['updates'] != summary['endpoint_updates']+summary['prefix_updates']
            or summary['physical_runs'] != 300 or summary['planned_updates'] != d.UPDATES or summary['run_id'] != RUN
            or summary['revision'] != doc['revision'] or summary['device'] != 'cpu'
            or not files['report.md'].decode('utf8').strip()):
        raise ValueError('批次、设备或规模不匹配')
    runs = _index(files,'runs.csv')
    candidates = _index(files,'candidates.csv')
    resources = _resources(files,'resources.csv',d.tasks(),summary['endpoint_updates'],summary['numeric_failures'])
    _resources(files,'prefixes.csv',d.prefixes(),summary['prefix_updates'],summary['prefix_failures'])
    grid = d.candidates()
    if set(runs)!=set(map(_key,grid)) or set(candidates)!=set(runs):
        raise ValueError('正式轨迹或候选位置不符')
    pools = defaultdict(list)
    for t in grid:
        k = _key(t)
        row = runs[k]
        mse = _number(row['mse_a'])
        identity = ('group','config_id','pool_id','physical_id','source_run')
        source = 'new' if t['source_run']==RUN else 'history'
        rev = {RUN:doc['revision'], OLD:OLD_REV, PRIOR:PRIOR_REV, SINGLE:SINGLE_REV}[t['source_run']]
        if (any(str(t[v]) != row[v] for v in identity)
                or row['source']!=source or row['source_revision']!=rev
                or not 0 <= int(row['steps']) <= 2000 or (not row['numeric_failure'] and int(row['steps']) != 2000)
                or (mse is not None and (row['numeric_failure'] or mse < 0))
                or (k in resources and any(row[v]!=resources[k][v] for v in ('numeric_failure','prefix_id')))):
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
        if int(row['pool_success']) != sum(runs[_key(c)]['corrected']=='True' for c in pool):
            raise ValueError('池内成功计数不符')
        choices[row['name'],int(row['data_seed'])] = row
    groups = {name:25 for name in d.ALL}
    for row in _table(files,'overview.csv'):
        if groups.pop(row['name'],None) != int(row['planned']):
            raise ValueError('概览口径不符')
    if (groups or pools or len(choices)!=60
            or sum(row['missing']=='True' for row in choices.values())!=summary['missing_pools']):
        raise ValueError('缺少汇总或决定')
    _check_pairs(files,runs,choices)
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
              'paired.csv','resources.csv','prefixes.csv','by_data.csv')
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
    parser.add_argument('--session', action='store_true', default=os.getenv('NFLOW_GH175_SESSION') == RUN)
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
