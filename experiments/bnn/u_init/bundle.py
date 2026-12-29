"""Freeze an isolated MSI snapshot. No SSH settings or generated training data."""
import argparse
import shutil
from pathlib import Path
import re
import subprocess
import tarfile

from .deploy import LOCAL
from . import CPU,GPU_RUN
from .protocol import BASE,PRIOR,RUN,source_plan,now,write,read,sha,ident,verify

WORK=Path(__file__).resolve().parents[3]
B=Path('experiments/bnn')


def included():
    for folder,modules in (
        (Path('Python/bnn'),'flow model train metrics'),
        (B,'design fit'),
        (B/'msi_bnn','common client conditioners evaluation'),
        (B/'finetune','status'),
        (B/'ablation4','engine models'),
        (B/'multistart550','engine models diagnostics datasets protocol pipeline'),
        (B/'depth_tuning','engine models diagnostics design selection protocol pipeline analysis stats report'),
        (B/'u_init','engine heads initialization scoring diagnostics design selection protocol pipeline analysis stats report '
                          'status monitor schedule deploy bundle')):
        for name in ['__init__']+modules.split():
            yield folder/(name+'.py')
    for f in ('Python/__init__.py','experiments/__init__.py','test/__init__.py','test/bnn/__init__.py'):
        if (WORK/f).is_file():
            yield Path(f)
    for f in ('job.sh','inventory.sh','uinit-status','MSI-status.cmd','MSI-recover.cmd','README.md'):
        yield B/'u_init'/f
    if CPU:
        yield B/'u_init'/'cpu_walltime.py'
        for f in ('cpu-status','MSI-CPU-status.cmd','MSI-CPU-recover.cmd'):
            yield B/'u_init'/f
    for f in sorted((WORK/'test/bnn').glob('test_u_init*.py')):
        yield f.relative_to(WORK)


def git(*args):
    return subprocess.check_output(['git',*args],cwd=WORK,encoding='utf8').strip()


def build(repilot=False):
    if ((LOCAL/'submit.done').exists() and (LOCAL/'submit.done').read_text().strip()=='0') or ((LOCAL/'upload.done').exists() and not repilot):
        raise RuntimeError('Do not replace an uploaded batch')
    branch=git('branch','--show-current')
    if branch!='main':
        raise ValueError('Unexpected worktree branch')
    head=git('rev-parse','HEAD')
    old=read(WORK/'data/bnn/depth_tuning'/PRIOR/'source.json')
    if old['revision'] not in (LOCAL/'inventory.output').read_text(encoding='utf8'):
        raise ValueError('Remote reference not confirmed')
    if read(LOCAL/'site.json')['inventory_sha256']!=sha(LOCAL/'inventory.output'):
        raise ValueError('Verify site settings after reconnect')
    sources={}
    for f in included():
        k=f.as_posix()
        target=LOCAL/'src'/f
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((WORK/f).read_bytes().replace(b'\r\n',b'\n'))
        sources[k]=sha(target)
        if k in old['sources'] and sources[k]!=old['sources'][k]:
            raise ValueError('Previous reference changed: '+k)
    changes=git('status','--short','--untracked-files=all')
    (LOCAL/'worktree.txt').write_text(changes+'\n',encoding='utf8')
    tests=(LOCAL/'local-tests.log').read_text(encoding='utf8')
    count=re.search(r'Ran (\d+) tests.*\s+OK\b',tests)
    if not count:
        raise RuntimeError('Missing local tests')
    write(LOCAL/'tests.json',dict(passed=int(count[1]),log_sha256=sha(LOCAL/'local-tests.log'),
          cases=re.findall(r'^(test_\w+) .*? \.\.\. ok',tests,re.M)))
    if head!=BASE:
        raise RuntimeError('Unexpected main version')
    cal=WORK/'data/bnn/depth_tuning'/PRIOR/'calibration.json'
    if sha(cal)!=old['artifacts']['calibration.json']:
        raise ValueError('Changed population calibration')
    shutil.copyfile(cal,LOCAL/'calibration.json')
    shutil.copyfile(LOCAL/'src'/B/'u_init'/('cpu-status' if CPU else 'uinit-status'),LOCAL/'monitor')
    manifest=source_plan()
    if CPU:
        gpu=LOCAL.parent/GPU_RUN
        original=read(gpu/'manifest.json')
        if (original['device']!='cuda' or manifest!={**original,'run_id':RUN,'device':'cpu'}
                or sha(gpu/'calibration.json')!=sha(LOCAL/'calibration.json')):
            raise ValueError('CPU replication must match the GPU design and calibration')
    write(LOCAL/'manifest.json',manifest)
    files={k:sha(LOCAL/k) for k in ('manifest.json','site.json','monitor','calibration.json','tests.json')}
    meta=dict(run_id=RUN,created=now(),branch=branch,head=head,plan_head=BASE,tests=int(count[1]),
              dirty=bool(changes),worktree_sha=sha(LOCAL/'worktree.txt'),prior=PRIOR,
              prior_revision=old['revision'],
              sources=sources,revision=ident(sources),artifacts=files)
    write(LOCAL/'source.json',meta)
    verify(LOCAL)
    checksum={**{'src/'+k:v for k,v in sources.items()},**files,'source.json':sha(LOCAL/'source.json')}
    (LOCAL/'checksums.txt').write_bytes(''.join(d+'  '+k+'\n' for k,d in checksum.items()).encode())
    with tarfile.open(LOCAL/'source.tar.gz','w:gz') as tar:
        for k in [*checksum,'checksums.txt']:
            tar.add(LOCAL/k,arcname=k,recursive=False)
    print(meta['revision'],len(sources),'sources',len(manifest['dev1']['tasks']),'tasks',sha(LOCAL/'source.tar.gz'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repilot',action='store_true')
    build(parser.parse_args().repilot)
