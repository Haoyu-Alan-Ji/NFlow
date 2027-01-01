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
from . import RUN, PRIOR, PRIOR_REV, REMOTE, design as d
from .deploy import LOCAL
from .status import check_files, valid_counts, MAX_FILE, MAX_TOTAL


WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / 'results/bnn/gh103' / RUN
MODULE = 'experiments.bnn.gh103.'


PRIOR_DIR = WORK/'results/bnn/gh500'/PRIOR


def _key(row):
    return (row['group'],int(row['source_data_seed']),int(row['target_data_seed']),
            int(row['source_r']),int(row['run_seed']))


def _index(files,name):
    data = {}
    for row in _table(files,name):
        k = _key(row)
        if k in data:
            raise ValueError('重复轨迹 '+name)
        data[k] = row
    return data


def _historical(files,doc):
    """Cross-check the 50 S-L1/S-H2 references and 10 locked winners against GH500."""
    receipt = read(PRIOR_DIR/'receipt.json')
    if (receipt['run_id'] != PRIOR or receipt['revision'] != PRIOR_REV or not receipt['recomputed']
            or receipt['selection_sha'] != doc['prior_selection_sha']):
        raise ValueError('历史 GH 锁定摘要或批次不符')
    tables = {}
    for name in ('runs.csv','choices.csv'):
        raw = (PRIOR_DIR/name).read_bytes()
        expected = receipt['published_tables_sha256'][name]
        if all(hashlib.sha256(v).hexdigest() != expected for v in (raw,raw.replace(b'\r\n',b'\n'))):
            raise ValueError('上一轮已发布结果摘要不符 '+name)
        tables[name] = raw
    refs = _index(files,'reference.csv')
    expected = {(t['name'],t['data_seed'],t['r']):t for t in d.prior_tasks()}
    winners = {}
    for row in _table(tables,'runs.csv'):
        key = row['name'],int(row['data_seed']),int(row['r'])
        if key[0] not in ('S-L1','S-H2'):
            continue
        t = expected.pop(key,None)
        if not t:
            raise ValueError('历史 GH 轨迹重复或未登记')
        k = t['recipe'],key[1],key[1],key[2],t['run_seed']
        ref = refs.get(k)
        if (not ref or ref['config_id'] != t['config_id'] or row['config_id'] != t['config_id']
                or ref['recipe'] != t['recipe'] or row['run_seed'] != str(t['run_seed'])
                or _number(ref['mse_a']) != _number(row['mse_a'])
                or any(ref[v] != row[v] for v in ('steps','numeric_failure','selected','rank_a','eligible'))):
            raise ValueError('历史 GH 参照与已发布记录不符')
        if ref['selected']=='True':
            if key[:2] in winners:
                raise ValueError('历史 GH 重复选择')
            winners[key[:2]] = ref
    if expected or len(refs) != 50:
        raise ValueError('历史参照不全')
    groups = {(t['name'],t['data_seed']) for t in d.prior_tasks()}
    for row in _table(tables,'choices.csv'):
        key = row['name'],int(row['data_seed'])
        if key[0] not in ('S-L1','S-H2'):
            continue
        w = winners.get(key)
        if (key not in groups or row['mode']!='gh5' or row['missing'] != str(w is None)
                or row['run_seed'] != (w['run_seed'] if w else '')
                or row['r'] != (w['source_r'] if w else '')
                or _number(row['mse_a']) != (_number(w['mse_a']) if w else None)):
            raise ValueError('历史选择不符')
        groups.remove(key)
    if groups:
        raise ValueError('历史选择不全')


def verify_tables(files, doc):
    """Rebuild 19 independent A-only pools. No 3B start belongs to a pool."""
    summary = json.loads(files['summary.json'])
    if (doc['run_id'] != RUN or not valid_counts(doc) or doc['recomputed'] is not True
            or (summary['runs'],summary['groups'],summary['decisions'],summary['candidates']) != (103,19,19,95)
            or (summary['history_runs'],summary['history_decisions'],summary['paired_rows']) != (50,10,103)
            or summary['planned_updates'] != d.UPDATES or summary['run_id'] != RUN
            or summary['revision'] != doc['revision'] or summary['device'] != 'cpu'
            or not files['report.md'].decode('utf8').strip()):
        raise ValueError('批次、设备或规模不匹配')
    _historical(files,doc)
    tasks = d.tasks()
    runs = _index(files,'runs.csv')
    candidates = _index(files,'candidates.csv')
    pairs = _index(files,'paired.csv')
    resources = _index(files,'resources.csv')
    if (set(runs) != set(map(_key,tasks)) or set(pairs) != set(runs)
            or sum(bool(r['numeric_failure']) for r in runs.values()) != summary['numeric_failures']
            or sum(r['paired']=='True' for r in pairs.values()) != summary['paired']):
        raise ValueError('正式轨迹、配对或数值失败数不符')
    for t in tasks+d.prefixes():
        r = resources.pop(_key(t),None)
        if (not r or int(r['planned_updates']) != t['updates'] or not 0<=int(r['updates'])<=t['updates']):
            raise ValueError('训练步数或共享前缀记录不符')
    if resources or sum(int(r['updates']) for r in _table(files,'resources.csv')) != summary['updates']:
        raise ValueError('更新数不符')
    pools = defaultdict(list)
    for t in tasks:
        k = _key(t)
        row = runs[k]
        mse = _number(row['mse_a'])
        if (any(str(t[v]) != row[v] for v in ('config_id','recipe','pool_id'))
                or not 0 <= int(row['steps']) <= 2000 or (not row['numeric_failure'] and int(row['steps']) != 2000)
                or (mse is not None and (row['numeric_failure'] or mse < 0))):
            raise ValueError('拟合配置、失败标记或 A 损失不符')
        if not t['pool_id']:
            if row['selected']=='True' or row['rank_a']:
                raise ValueError('3B 不得参与选模')
            continue
        c = candidates.pop(k,None)
        fields = ('pool_id','steps','numeric_failure','mse_a','selected','rank_a','eligible','config_id','recipe')
        if not c or any(c[v] != row[v] for v in fields) or c['eligible'] != str(mse is not None):
            raise ValueError('候选与逐次结果不匹配')
        pools[t['pool_id']].append(c)
    if candidates or len(pools)!=19:
        raise ValueError('选模候选不符')
    for row in _table(files,'choices.csv'):
        pool = pools.pop(row['pool_id'],None)
        if not pool or len(pool)!=5 or int(row['pool_size'])!=5:
            raise ValueError('重复、未知或非五选一决定')
        ordered = sorted((c for c in pool if c['mse_a']),key=lambda c:(float(c['mse_a']),int(c['source_r'])))
        ranks = {c['source_r']:str(i) for i,c in enumerate(ordered,1)}
        for c in pool:
            rank = ranks.get(c['source_r'],'')
            if c['rank_a'] != rank or c['selected'] != str(rank=='1'):
                raise ValueError('候选排序或选中标记不一致')
        w = ordered[0] if ordered else None
        if (any(row[v] != pool[0][v] for v in ('group','source_data_seed','target_data_seed'))
                or int(row['n_valid']) != len(ordered) or row['missing'] != str(w is None)
                or row['reason'] != ('' if w else 'no_eligible_candidate')
                or any(row[v] != (w[v] if w else '') for v in ('source_r','run_seed','mse_a'))):
            raise ValueError('五选一胜者或缺失原因不一致')
    groups = {'L1':25,'H2':25,'1':25,'2A':25,'2B':25,'3A':20,'3B':8}
    for row in _table(files,'overview.csv'):
        if groups.pop(row['group'],None) != int(row['planned']):
            raise ValueError('概览口径不符')
    if groups or pools:
        raise ValueError('缺少汇总或决定')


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
              'reference.csv','paired.csv','resources.csv')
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
    parser.add_argument('--session', action='store_true', default=os.getenv('NFLOW_GH103_SESSION') == RUN)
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
