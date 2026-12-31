"""Return only the verified activation study and check all A winners locally."""
import argparse
import base64
from collections import defaultdict
import io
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
from . import RUN, REMOTE, design as d
from .deploy import LOCAL
from .status import check_files, MAX_FILE, MAX_TOTAL


WORK = Path(__file__).resolve().parents[3]
RESULT = WORK / 'results/bnn/activation600' / RUN
MODULE = 'experiments.bnn.activation600.'


def verify_tables(files, doc):
    """Recreate the 260 winners from unrounded A scores, paired SEs and gate counts.
    The per-row paired SEs are independently re-derived from raw validation files on MSI.
    """
    summary=json.loads(files['summary.json'])
    expected=(600,60,260)
    if ((doc['fits'],doc['groups'],doc['decisions'])!=expected or not doc['recomputed']
            or (summary['runs'],summary['groups'],summary['decisions'])!=expected
            or summary['run_id']!=RUN or summary['revision']!=doc['revision']
            or summary['device']!='cpu' or not files['report.md'].decode('utf8').strip()):
        raise ValueError('批次、设备或规模不匹配')
    tasks={(t['name'],t['data_seed'],t['r']):t for t in d.tasks()}
    identity=('gate','activation','recipe','config_id','run_seed')
    roster=dict(tasks)
    pools=defaultdict(list)
    failures=0
    for row in _table(files,'runs.csv'):
        k=(row['name'],int(row['data_seed']),int(row['r']))
        t=roster.pop(k,None)
        if (not t or any(str(t[v])!=row[v] for v in identity)
                or not 0<=int(row['steps'])<=2000 or (not row['numeric_failure'] and int(row['steps'])!=2000)):
            raise ValueError('未知、重复或不完整的拟合')
        t['mse_a']=_number(row['mse_a'])
        t.update(steps=row['steps'],numeric_failure=row['numeric_failure'])
        failures+=bool(t['numeric_failure'])
    if roster or failures!=summary['numeric_failures']:
        raise ValueError('拟合清单与失败数不符')
    for row in _table(files,'candidates.csv'):
        k=(row['name'],int(row['data_seed']),int(row['r']))
        t=tasks.pop(k,None)
        if (not t or _number(row['mse_a'])!=t['mse_a'] or (t['numeric_failure'] and t['mse_a'] is not None)
                or any(str(t[v])!=row[v] for v in (*identity,'steps','numeric_failure'))):
            raise ValueError('候选不匹配')
        pools[k[:2]].append(row)
    if tasks or len(pools)!=60:
        raise ValueError('候选池不完整')
    chosen={}
    for (name,seed),rows in pools.items():
        valid=[r for r in rows if r['mse_a']]
        order=lambda r: (float(r['mse_a']),int(r['r']))
        best=min(valid,key=order,default=None)
        eligible=[]
        for c in valid:
            gap=order(c)[0]-order(best)[0]
            se=_number(c['paired_se'])
            if (gap!=_number(c['delta_mse']) or se is None or se<0 or (c is best and se!=0)
                    or c['in_band']!=str(gap<=se)):
                raise ValueError('配对标准误带不一致')
            structural=(c['structure_valid']=='True' and c['all_selected']=='False'
                        and float(c['path_rate'])>0)
            if c['structure_eligible']!=str(structural):
                raise ValueError('结构筛选不一致')
            if gap<=se and structural:
                eligible.append(c)
        for mode in (('first5','best10','sparse10') if name.endswith('-A')
                     else ('first5','best10','sparse10','gx5','gh5')):
            subset=valid
            if mode=='first5':
                subset=[r for r in valid if int(r['r'])<5]
            elif mode in ('gx5','gh5'):
                subset=[r for r in valid if r['gate']==mode[:2].upper()]
            w=min(subset,key=order,default=None)
            if mode=='sparse10' and eligible:
                w=min(eligible,key=lambda r:(float(r['hidden_density']),*order(r)))
            fallback=mode=='sparse10' and not eligible and best is not None
            reason='no_valid_A' if w is None else 'fallback_no_valid_structure' if fallback else ''
            expected_row={field:w[field] if w else '' for field in ('r','gate','config_id','run_seed','mse_a')}
            chosen[name,seed,mode]=dict(expected_row,activation=rows[0]['activation'],recipe=rows[0]['recipe'],
                                        missing=str(w is None),fallback=str(fallback),reason=reason)
    if len(chosen)!=260:
        raise ValueError('决定数量不符')
    for row in _table(files,'choices.csv'):
        k=(row['name'],int(row['data_seed']),row['mode'])
        expected_row=chosen.pop(k,None)
        if not expected_row or any(row.get(field)!=value for field,value in expected_row.items()):
            raise ValueError('胜者或回退标记不一致')
    names={t['name'] for t in d.tasks()}
    for row in _table(files,'overview.csv'):
        if row['name'] not in names or [int(row[k+'_planned_n']) for k in
                    ('single','first5','best10','sparse10')]!=[50,5,5,5]:
            raise ValueError('概览口径不符')
        names.remove(row['name'])
    if names or chosen:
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
    loc = f'../results/bnn/activation600/{RUN}'
    published = (RESULT.parent/'README.md').is_file() and (RESULT/'receipt.json').is_file()
    link = '../results/bnn/activation600/README.md' if published else loc+'/report.md'
    report = f'[激活函数与训练配置报告]({link})'
    summary = read(RESULT/'summary.json')
    blocks = {
        'STATE': (f'{report}已从 MSI 回传并核验。600 次正式拟合，60 个池和 260 条决定。'
                  f'数值失败 {summary["numeric_failures"]} 次。运行源码摘要 {doc["revision"]}。'),
        'REPORT': (f'{report} · [12 组概览]({loc}/overview.csv) · [逐次结果]({loc}/runs.csv) · '
                   f'[选模]({loc}/choices.csv) · [逐份配对]({loc}/paired_by_data.csv)\n\n'
                   'MSI 按 A 逐行预测重建配对标准误，本地按原精度候选损失、配对标准误和同抽结构核对 260 条决定。'),
        'ONGOING': (f'{report}已完成独立复算和本地回传。独立单位为五份数据。'
                    '本轮限于常规交互场景，不能外推高频或据此决定最终配置。'),
    }
    receipt = LOCAL/'notes.json'
    conflicts = []
    for name, body in blocks.items():
        path = WORK/'codex'/(name+'.md')
        mark = f'{tag}\n## {doc["finished"][:10]} · Smooth 预测激活与训练配置回传\n\n{body}\n{end}'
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
    parser.add_argument('--session', action='store_true', default=os.getenv('NFLOW_ACT_SESSION') == RUN)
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
