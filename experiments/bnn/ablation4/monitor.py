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
from .status import COMPACT
from ..msi_bnn.common import sha, read, write, now

WORK = Path(__file__).resolve().parents[3]
RESULT = WORK/'results/bnn/ablation4'/RUN


def atomic(path, raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(raw)
    Path(f.name).replace(path)


def incoming(payload, revision):
    raw=base64.b64decode(payload,validate=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if (set(z.namelist())!=COMPACT|{'complete.json'} or len(z.namelist())!=len(COMPACT)+1 or
                any(x.file_size>5000000 for x in z.infolist())):
            raise ValueError('Unexpected archive content')
        doc=json.loads(z.read('complete.json'))
        if (doc['run_id']!=RUN or doc['revision']!=revision or not doc['recomputed'] or
                doc['fits']!=400 or set(doc['files'])!=COMPACT):
            raise ValueError('Remote verification missing')
        files={name:z.read(name) for name in COMPACT}
        if any(hashlib.sha256(content).hexdigest()!=doc['files'][name] for name,content in files.items()):
            raise ValueError('Compact file digest mismatch')
    for name,field,first,end in [('runs','seed',400,500),('best5_selection','group5',1,21),
                                 ('best5','group5',1,21),('groups10','group10',1,11)]:
        rows=list(csv.DictReader(io.StringIO(files[name+'.csv'].decode('utf8'))))
        if sorted((int(r['method']),int(r[field])) for r in rows)!=[
                (m,i) for m in range(1,5) for i in range(first,end)]:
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
    link='[四行消融报告](../results/bnn/ablation4/'+RUN+'/report.md)'
    blocks={'STATE':f'{link}已在 MSI 完成，400 条拟合记录、80 条选择和 40 条分组汇总已独立复算。'
            f'远程完成于 {doc["finished"]}。小型结果已收回并通过本地校验，未同步 GitHub。',
            'REPORT':link+' · [逐次表](../results/bnn/ablation4/'+RUN+'/runs.csv) · '
            '[配对差](../results/bnn/ablation4/'+RUN+'/paired.csv)\n\n'+
            (RESULT/'memory.md').read_text(encoding='utf8').strip(),
            'ONGOING':f'{link}已回传。对照全部可评分配对与共同保留配对，结合未保留原因、低分尾部和耗时解释各行差异。'
                      '跨五份数据择优仍受数据难度影响。其他场景仍待讨论。'}
    conflicts=[]
    for name,body in blocks.items():
        path=WORK/'codex'/(name+'.md')
        mark=tag+'\n## '+doc['finished'][:10]+' · Smooth 四行消融回传\n\n'+body+'\n'+end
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
        rc=subprocess.run([sys.executable,'-B','-X','utf8','-m','experiments.bnn.ablation4.deploy',action],
                          cwd=WORK,stdout=subprocess.DEVNULL).returncode
        if rc and not (LOCAL/(action+'.done')).exists():
            raise RuntimeError('当前部署连接已断开')
        return rc,(LOCAL/(action+'.output')).read_text(encoding='utf8')
    command='python3 -B "$HOME/'+REMOTE+'/src/experiments/bnn/ablation4/status.py" --collect'
    if action in ('recover','verify'):
        command=("bash -lc 'umask 077 && cd \"$HOME/"+REMOTE+"/src\" && source ../activate.sh && python -Bu -m "
                 "experiments.bnn.ablation4.schedule "+action+"'")
    proc=subprocess.run(['ssh.exe','-T','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=25',
                         msi_host(),command],stdout=subprocess.PIPE)
    return proc.returncode,proc.stdout.decode('utf8','replace')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',action='store_true',default=os.getenv('NFLOW_AB4_SESSION')==RUN,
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
    return 0


if __name__=='__main__':
    sys.exit(main())
