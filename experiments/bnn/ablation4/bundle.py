"""Prepare the exact allowed snapshot, without input data, authentication or Git history."""
import csv
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from .deploy import LOCAL
from .protocol import RUN, now, sha, ident, read, write, plan, PILOT, verify
from . import engine

WORK=Path(__file__).resolve().parents[3]
B=Path('experiments/bnn')
PRIOR='iaf_a_20261224_7bc6ed9_a'


def included():
    for folder,modules in (
        (Path('Python/bnn'),'flow model train metrics'),
        (B,'design fit'),
        (B/'msi_bnn','common engine conditioners evaluation'),
        (B/'finetune','engine metrics status'),
        (B/'iaf_group_a','flow'),
        (B/'ablation4','engine models protocol pipeline analysis report status schedule')):
        for name in ['__init__']+modules.split():
            file=folder/(name+'.py')
            if name=='__init__' and not (WORK/file).is_file():
                continue
            yield file
    for f in ('Python/__init__.py','experiments/__init__.py','test/__init__.py','test/bnn/__init__.py'):
        if (WORK/f).is_file():
            yield Path(f)
    yield B/'ablation4/job.sh'
    for t in ('engine','analysis','pipeline','status','schedule'):
        yield Path('test/bnn/test_ablation4_'+t+'.py')


def git(*args):
    return subprocess.check_output(['git',*args],cwd=WORK,encoding='utf8').strip()


def build():
    if (LOCAL/'upload.done').exists():
        raise RuntimeError('Do not replace an uploaded batch')
    LOCAL.mkdir(exist_ok=True,parents=True)
    branch=git('branch','--show-current')
    if branch!='main':
        raise ValueError('Unexpected worktree branch')
    old=read(WORK/'data/bnn/iaf_group_a'/PRIOR/'source.json')
    sources={}
    for f in included():
        k=f.as_posix()
        p=WORK/f
        if k in old['sources'] and sha(p)!=old['sources'][k]:
            raise ValueError('Previous reference changed: '+k)
        target=LOCAL/'src'/f
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(p.read_bytes().replace(b'\r\n',b'\n'))
        sources[k]=sha(target)
    changes=git('status','--short','--untracked-files=all')
    (LOCAL/'worktree.txt').write_text(changes+'\n',encoding='utf8')
    audit=engine.audit(PILOT)
    if not audit['anchor']['checked']:
        raise ValueError('Missing original 05 comparison')
    write(LOCAL/'reference.json',audit)
    manifest=plan()
    write(LOCAL/'manifest.json',manifest)
    with (LOCAL/'tasks.csv').open('w',encoding='utf8',newline='') as f:
        tasks=manifest['tasks']
        flat=[{**{k:v for k,v in t.items() if k!='streams'},**t['streams']} for t in tasks]
        writer=csv.DictWriter(f,fieldnames=list(flat[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(flat)
    files={k:sha(LOCAL/k) for k in ('manifest.json','tasks.csv','reference.json','site.json')}
    meta=dict(run_id=RUN,created=now(),branch=branch,head=git('rev-parse','HEAD'),
              dirty=bool(changes),worktree_sha=sha(LOCAL/'worktree.txt'),prior=PRIOR,prior_revision=old['revision'],
              sources=sources,revision=ident(sources),artifacts=files)
    write(LOCAL/'source.json',meta)
    verify(LOCAL)
    checksum={**{'src/'+k:v for k,v in sources.items()},**files,'source.json':sha(LOCAL/'source.json')}
    (LOCAL/'checksums.txt').write_bytes(''.join(d+'  '+k+'\n' for k,d in checksum.items()).encode())
    with tarfile.open(LOCAL/'source.tar.gz','w:gz') as tar:
        for k in [*checksum,'checksums.txt']:
            tar.add(LOCAL/k,arcname=k,recursive=False)
    print(meta['revision'],len(sources),'source files',len(tasks),'tasks',sha(LOCAL/'source.tar.gz'))
    print('05 reference',audit['anchor'])
    for row in audit['methods']['4']['layers']:
        print(row['layer'],row['boundaries'],row['hidden_degrees'],row['mask_sha256'])


if __name__=='__main__':
    build()
