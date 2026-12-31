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
from ..u_init.monitor import _save_new, _table, _number
from . import RUN, PRIOR, REMOTE, design as d
from .deploy import LOCAL
from .status import check_files, valid_counts, MAX_FILE, MAX_TOTAL


WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / 'results/bnn/gh500' / RUN
MODULE = 'experiments.bnn.gh500.'


PRIOR_DIR = WORK/'results/bnn/activation600'/PRIOR


def _key(row):
    return row['name'], int(row['data_seed']), int(row['r'])


def _historical(doc):
    """Read only the two published tables needed to validate the original 20 GH winners."""
    receipt = read(PRIOR_DIR/'receipt.json')
    if (receipt['run_id'] != PRIOR or not receipt['recomputed'] or
            receipt['selection_sha'] != doc['prior_selection_sha']):
        raise ValueError('历史 GH 锁定摘要或批次不符')
    tables = {}
    for name in ('runs.csv','choices.csv'):
        raw = (PRIOR_DIR/name).read_bytes()
        # A Windows checkout can use CRLF for these published UTF-8 CSVs.
        expected = receipt['published_tables_sha256'][name]
        if (hashlib.sha256(raw).hexdigest() != expected and
                hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() != expected):
            raise ValueError('上一轮已发布结果摘要不符 '+name)
        tables[name] = raw
    expected = {_key(t):t for t in d.prior_tasks()}
    old = {}
    for row in _table(tables,'runs.csv'):
        k = _key(row)
        if k not in expected:
            continue
        t = expected[k]
        if (k in old or any(row[v] != str(t[v]) for v in ('gate','activation','recipe','config_id','run_seed'))):
            raise ValueError('历史拟合身份重复或不符')
        old[k] = row
    groups = {k[:2] for k in expected}
    winners = {}
    for row in _table(tables,'choices.csv'):
        k = row['name'],int(row['data_seed'])
        if row['mode'] != 'gh5' or k not in groups:
            continue
        if k in winners:
            raise ValueError('历史五选一重复')
        winners[k] = row
    if old.keys() != expected.keys() or winners.keys() != groups:
        raise ValueError('历史 GH 拟合或锁定决定不完整')
    return {_key(d.historical(t)):(old[k],winners[k[:2]]) for k,t in expected.items()}


def verify_tables(files, doc):
    """Rebuild all 120 ordinary five-way decisions from full-precision A losses."""
    summary = json.loads(files['summary.json'])
    if (doc['run_id'] != RUN or not valid_counts(doc) or doc['recomputed'] is not True
            or (summary['runs'],summary['groups'],summary['decisions']) != (600,120,120)
            or (summary['new_runs'],summary['new_groups'],summary['new_decisions']) != (500,100,100)
            or (summary['history_runs'],summary['history_decisions']) != (100,20)
            or summary['run_id'] != RUN or summary['revision'] != doc['revision']
            or summary['device'] != 'cpu' or not files['report.md'].decode('utf8').strip()):
        raise ValueError('批次、设备或规模不匹配')
    prior = _historical(doc)
    roster = {_key(t):t for t in d.tasks()+list(map(d.historical,d.prior_tasks()))}
    names = {t['name']:t for t in roster.values()}
    identity = ('name','activation','recipe','gate','config_id','run_seed')
    runs = {}
    for row in _table(files,'runs.csv'):
        k = _key(row)
        t = roster.pop(k,None)
        origin = ('history', PRIOR) if k in prior else ('new', RUN)
        mse = _number(row['mse_a'])
        if (not t or any(str(t[v]) != row[v] for v in identity) or (row['origin'],row['batch']) != origin
                or not 0 <= int(row['steps']) <= 2000 or (not row['numeric_failure'] and int(row['steps']) != 2000)
                or (mse is not None and (row['numeric_failure'] or mse < 0))):
            raise ValueError('未知、重复或不完整的 GH 拟合')
        if k in prior:
            ref = prior[k][0]
            if (mse != _number(ref['mse_a']) or any(row[v] != ref[v] for v in ('steps','numeric_failure'))):
                raise ValueError('历史 A 损失或状态不一致')
        runs[k] = row
    if roster or sum(bool(r['numeric_failure']) for r in runs.values()) != summary['numeric_failures']:
        raise ValueError('拟合清单与失败数不符')
    pools = defaultdict(list)
    for row in _table(files,'candidates.csv'):
        k = _key(row)
        run = runs.pop(k,None)
        fields = (*identity,'origin','batch','steps','numeric_failure','selected','rank_a','eligible')
        if (not run or _number(row['mse_a']) != _number(run['mse_a']) or
                any(row[v] != run[v] for v in fields)):
            raise ValueError('候选与拟合不匹配')
        pools[k[:2]].append(row)
    if runs or len(pools) != 120:
        raise ValueError('候选池不完整')
    for row in _table(files,'choices.csv'):
        k = row['name'],int(row['data_seed'])
        pool = pools.pop(k,None)
        if not pool or len(pool) != 5 or row['mode'] != 'gh5' or int(row['pool_size']) != 5:
            raise ValueError('重复、未知或非五选一决定')
        ordered = sorted((c for c in pool if c['mse_a']),key=lambda c:(float(c['mse_a']), int(c['r'])))
        ranks = {c['r']:str(i) for i,c in enumerate(ordered,1)}
        for c in pool:
            rank = ranks.get(c['r'],'')
            if c['rank_a'] != rank or c['selected'] != str(rank == '1') or c['eligible'] != str(bool(rank)):
                raise ValueError('候选排序或选中标记不一致')
        w = ordered[0] if ordered else None
        if (any(row[v] != pool[0][v] for v in ('activation','recipe','origin','batch'))
                or int(row['n_valid']) != len(ordered) or row['missing'] != str(w is None)
                or row['reason'] != ('' if w else 'no_eligible_candidate')
                or any(row[v] != (w[v] if w else '') for v in ('r','run_seed','mse_a'))
                or any(row[v] != pool[0][v] for v in ('gate','config_id'))
                or (w and any(row[v] != w[v] for v in ('steps','numeric_failure')))):
            raise ValueError('五选一胜者或缺失原因不一致')
        if _key(pool[0]) in prior:
            old = prior[_key(pool[0])][1]
            if (any(row[v] != old[v] for v in ('r','run_seed','gate','config_id')) or
                    _number(row['mse_a']) != _number(old['mse_a'])):
                raise ValueError('历史五选一锁定决定发生变化')
    for row in _table(files,'overview.csv'):
        t = names.pop(row['name'],None)
        if (not t or any(row[v] != t[v] for v in ('activation','recipe'))
                or (row['origin'],row['batch']) != (('history',PRIOR) if t['recipe'] in d.HISTORY else ('new',RUN))
                or (int(row['single_planned_n']),int(row['gh5_planned_n'])) != (25,5)):
            raise ValueError('概览口径不符')
    if names or pools:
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
    checks = ('runs.csv','choices.csv','candidates.csv','overview.csv','summary.json','report.md')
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
    loc = f'../results/bnn/gh500/{RUN}'
    published = (RESULT.parent/'README.md').is_file() and (RESULT/'receipt.json').is_file()
    link = '../results/bnn/gh500/README.md' if published else loc+'/report.md'
    report = f'[GH 训练、容量与交互恢复报告]({link})'
    summary = read(RESULT/'summary.json')
    blocks = {
        'STATE': (f'{report}已从 MSI 回传并核验。新增 500 次正式拟合，复用 100 次历史 GH，合并为 120 个五选一池。'
                  f'数值失败 {summary["numeric_failures"]} 次。运行源码摘要 {doc["revision"]}。'),
        'REPORT': (f'{report} · [24 组概览]({loc}/overview.csv) · [逐次结果]({loc}/runs.csv) · '
                   f'[选模]({loc}/choices.csv) · [逐份配对]({loc}/paired_by_data.csv)\n\n'
                   'MSI 按 A 逐行预测复算 100 个新池。本地核对 120 条五选一决定，其中历史 20 条还与原批次锁定记录比对。'),
        'ONGOING': (f'{report}已完成独立复算和本地回传。独立单位为五份数据。'
                    '本轮限于常规交互场景，不能外推高频或据此决定最终配置。'),
    }
    receipt = LOCAL/'notes.json'
    conflicts = []
    for name, body in blocks.items():
        path = WORK/'codex'/(name+'.md')
        mark = f'{tag}\n## {doc["finished"][:10]} · Smooth GH 窗口、容量与步长回传\n\n{body}\n{end}'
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
    parser.add_argument('--session', action='store_true', default=os.getenv('NFLOW_GH_SESSION') == RUN)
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
