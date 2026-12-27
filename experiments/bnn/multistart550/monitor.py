"""Windows client. SSH credentials remain with OpenSSH; no Slurm writes on status."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from . import RUN, REMOTE
from ..msi_bnn.client import msi_host
from .deploy import LOCAL
from .status import COMPACT, REQUIRED
from .protocol import tasks,key
from ..msi_bnn.common import sha, read, write, now

WORK = Path(__file__).resolve().parents[3]
RESULT = WORK/'results/bnn/multistart550'/RUN


def atomic(path, raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(raw)
    Path(f.name).replace(path)


def incoming(payload, revision):
    raw=base64.b64decode(payload,validate=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=set(z.namelist())-{'complete.json'}
        if (not REQUIRED<=names<=COMPACT or len(z.namelist())!=len(names)+1 or
                any(x.file_size>64000000 for x in z.infolist())):
            raise ValueError('Unexpected archive content')
        doc=json.loads(z.read('complete.json'))
        if (doc['run_id']!=RUN or doc['revision']!=revision or not doc['recomputed'] or
                doc['fits']!=550 or set(doc['files'])!=names):
            raise ValueError('Remote verification missing')
        files={name:z.read(name) for name in names}
        if any(hashlib.sha256(content).hexdigest()!=doc['files'][name] for name,content in files.items()):
            raise ValueError('Compact file digest mismatch')
    from itertools import combinations
    expected={(t['scenario'],t['method'],t['d']) for t in tasks()}
    subsets={(*g,' '.join(map(str,sub))) for g in expected
             for k in range(1,6) for sub in combinations(range(5),k)}
    for name,count in [('runs',550),('best5',110),('selection',3410),('best_of_k',3410)]:
        rows=list(csv.DictReader(io.StringIO(files[name+'.csv'].decode('utf8'))))
        group=lambda r:(r['scenario'],int(r['method']),int(r['d']))
        if name=='runs':
            ok={(*group(r),int(r['r'])) for r in rows}=={(*g,r) for g in expected for r in range(5)}
        elif name=='best5':
            ok={group(r) for r in rows}==expected
        else:
            ok={(*group(r),r['subset']) for r in rows}==subsets
        if not ok or len(rows)!=count:
            raise ValueError('Duplicate or missing keys in '+name)
    if any((RESULT/name).exists() and sha(RESULT/name)!=doc['files'][name] for name in files):
        atomic(LOCAL/'pending-results.zip',raw)
        raise FileExistsError('本地已有不同内容，保留原文件。待合并包见 '+str(LOCAL/'pending-results.zip'))
    for name,content in files.items():
        if not (RESULT/name).exists():
            atomic(RESULT/name,content)
        if sha(RESULT/name)!=doc['files'][name]:
            raise ValueError('Local digest mismatch')
    write(LOCAL/'received.json',doc,True)
    return doc


def update_notes(doc):
    tag='<!-- '+RUN+'-verified -->'
    end='<!-- /'+RUN+'-verified -->'
    link='[同数据五启动报告](../results/bnn/multistart550/'+RUN+'/report.md)'
    blocks={'STATE':f'{link}已在 MSI 完成，550 条拟合终态、110 组五选一和 3,410 个子集选择已独立复算。'
            f'远程完成于 {doc["finished"]}。小型结果已收回并通过本地校验，未同步 GitHub。',
            'REPORT':link+' · [逐次表](../results/bnn/multistart550/'+RUN+'/runs.csv) · '
            '[配对差](../results/bnn/multistart550/'+RUN+'/paired.csv)\n\n'+
            '运行快照 '+doc['revision']+'。\n\n'+
            (RESULT/'memory.md').read_text(encoding='utf8').strip(),
            'ONGOING':f'{link}已回传。对照全部可评分与共同成功配对、漏选及高维初始化证据。'
                      '按同数据五次区分启动失败与验证误选，后续对照设计仍待讨论。'}
    conflicts=[]
    for name,body in blocks.items():
        path=WORK/'codex'/(name+'.md')
        mark=tag+'\n## '+doc['finished'][:10]+' · 同数据五启动回传\n\n'+body+'\n'+end
        raw=path.read_bytes()
        text=raw.decode('utf8').replace('\r\n','\n')
        if mark in text:
            continue
        if (tag in text or end in text or (LOCAL/'notes.json').exists() or
                '<<<<<<<' in text or path.read_bytes()!=raw):
            conflicts.append(name)
            atomic(LOCAL/('pending-'+name+'.md'),(mark+'\n').encode())
            continue
        atomic(path,raw.rstrip(b'\r\n')+b'\n\n'+(mark+'\n').encode())
    if conflicts:
        print('已有人工修改。待合并文件',LOCAL,conflicts)
        return False
    if not (LOCAL/'notes.json').exists():
        write(LOCAL/'notes.json',dict(updated=now(),files=list(blocks),run_id=RUN),True)
    return True


def request(action,session):
    if session:
        rc=subprocess.run([sys.executable,'-B','-X','utf8','-m','experiments.bnn.multistart550.deploy',action],
                          cwd=WORK,stdout=subprocess.DEVNULL).returncode
        if rc and not (LOCAL/(action+'.done')).exists():
            raise RuntimeError('当前部署连接已断开')
        return rc,(LOCAL/(action+'.output')).read_text(encoding='utf8')
    command=None
    if action in ('recover','verify','status'):
        command=("bash -lc 'umask 077 && cd \"$HOME/"+REMOTE+"/src\" && source ../activate.sh && python -Bu -m "
                 "experiments.bnn.multistart550."+("status --collect" if action=='status' else "schedule "+action)+"'")
    proc=subprocess.run(['ssh.exe','-T','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=25',
                         msi_host(),command],stdout=subprocess.PIPE)
    return proc.returncode,proc.stdout.decode('utf8','replace')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',action='store_true',default=os.getenv('NFLOW_MS550_SESSION')==RUN,
                        help='reuse the initial authenticated console')
    parser.add_argument('--recover',action='store_true',help='submit only gaps and reattach report')
    args=parser.parse_args()
    if args.recover:
        rc,msg=request('recover',args.session)
        print(msg)
        return rc
    rc,msg=request('status',args.session)
    human,sep,rest=msg.partition('NFLOW_STATUS:')
    print(human.rstrip())
    if not sep or rc:
        print('SSH 或调度状态异常，不能确认整批完成。')
        return rc or 2
    meta,_,payload=rest.partition('NFLOW_BUNDLE:')
    state=json.loads(meta)
    revision=read(LOCAL/'source.json')['revision']
    if (state['run_id']!=RUN or state['revision']!=revision or not state['scheduler_ok']):
        raise ValueError('批次、代码版本或调度状态不匹配')
    write(LOCAL/'last-status.json',dict(state,queried=now()))
    if state['remote_complete']:
        doc=incoming(payload.strip(),revision)
        print('本地已收取并核验',RESULT/'report.md')
        print('研究记录已更新' if update_notes(doc) else '研究记录待合并')
    else:
        print('本地尚未收取本批结果，研究记录等待远端复算。')
    print('监控命令不执行 GitHub 同步。')
    return 0


if __name__=='__main__':
    sys.exit(main())
