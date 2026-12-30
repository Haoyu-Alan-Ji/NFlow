"""Freeze an isolated MSI snapshot. No SSH settings or generated training data."""
import argparse
import shutil
from pathlib import Path
import re
import subprocess
import tarfile

from . import CPU, GPU_RUN
from .deploy import LOCAL
from ..u_init.bundle import included as reference_files
from .protocol import BASE,PRIOR,RUN,source_plan,now,write,read,sha,ident,verify

WORK=Path(__file__).resolve().parents[3]
B=Path('experiments/bnn')


def included():
    for path in reference_files():
        if path.suffix=='.py' and path.parts[0]!='test':
            yield path
    for path in sorted((WORK/B/'rwf_gating').iterdir()):
        if path.suffix in ('.py','.cmd','.sh','.md') or path.name=='rwf-status':
            yield path.relative_to(WORK)
    for path in sorted((WORK/'test/bnn').glob('test_rwf*.py')):
        yield path.relative_to(WORK)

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
    for path in ('u_init/heads.py','u_init/design.py','multistart550/datasets.py','ablation4/models.py',
                 'depth_tuning/models.py','multistart550/models.py','msi_bnn/conditioners.py'):
        k=(B/path).as_posix()
        if git('diff','--name-only','ed6b352e818f4d5f8ed8010be2d0e4abe0787c26','--',k):
            raise ValueError('Published GPU reference drift: '+k)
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
    shutil.copyfile(LOCAL/'src'/B/'rwf_gating'/'rwf-status',LOCAL/'monitor')
    manifest=source_plan()
    if CPU:
        gpu=LOCAL.parent/GPU_RUN
        expected={**read(gpu/'manifest.json'),'run_id':RUN,'device':'cpu'}
        if ident(manifest)!=ident(expected) or sha(LOCAL/'calibration.json')!=sha(gpu/'calibration.json'):
            raise ValueError('Design, random streams or calibration changed during CPU migration')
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
    print(meta['revision'],len(sources),'sources',len(manifest['tasks']),'tasks',sha(LOCAL/'source.tar.gz'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repilot',action='store_true')
    build(parser.parse_args().repilot)

