"""Create a deployable, verifiable CPU snapshot using checked-in reference modules."""
import argparse
from pathlib import Path
import re
import shutil
import tarfile
from ..activation600.bundle import included as references, git, WORK, B
from . import BASE, RUN, PRIOR, design as d
from .deploy import LOCAL
from .protocol import now, read, write, sha, ident, source_plan, verify


def included():
    for path in references():
        if path.suffix=='.py' and path.parts[0]!='test':
            yield path
    for path in sorted((WORK/B/'gh500').iterdir()):
        if path.suffix in ('.py','.sh','.cmd','.md') or path.name=='gh-status':
            yield path.relative_to(WORK)
    for path in sorted((WORK/'test/bnn').glob('test_gh500*.py')):
        yield path.relative_to(WORK)


def historical_seeds(doc):
    """Search explicit seeds, not row counts, fit IDs or CPU timings."""
    found=set()
    targets={d.PILOT}  # formal indices deliberately match the original GH subset
    def visit(x,name=''):
        if isinstance(x,dict):
            for k,v in x.items():
                if k.isdecimal() and int(k) in targets:
                    found.add(int(k))
                visit(v,k)
        elif isinstance(x,list):
            for v in x:
                visit(v,name)
        elif isinstance(x,int) and ('seed' in name or name in ('base','pilot','confirm')) and x in targets:
            found.add(x)
    visit(doc)
    return sorted(found)


def history():
    result={}
    for path in LOCAL.parents[1].glob('*/*/manifest.json'):
        if path.parent!=LOCAL:
            result[path.parent.name]=historical_seeds(read(path))
    return result


def build(repilot=False):
    if ((LOCAL/'submit.done').exists() or ((LOCAL/'upload.done').exists() and not repilot)):
        raise RuntimeError('Protect an existing MSI deployment')
    if git('branch','--show-current')!='main' or git('rev-parse','HEAD')!=BASE:
        raise RuntimeError('Check current base before freezing')
    ref=WORK/'data/bnn/activation600'/PRIOR
    old=read(ref/'source.json')
    receipt=read(ref/'received.json')
    inventory=(LOCAL/'inventory.output').read_text(encoding='utf8')
    if (old['revision']!=receipt['revision'] or not receipt['recomputed'] or
            old['revision'] not in inventory or 'inspection-finished' not in inventory or
            read(LOCAL/'site.json')['inventory_sha256']!=sha(LOCAL/'inventory.output')):
        raise RuntimeError('Verify MSI inventory, prior and site')
    from .history import validate_tables
    info=validate_tables(WORK/'results/bnn/activation600'/PRIOR)
    for k in ('revision','selection_sha','frozen_sha'):
        if info[k]!=receipt[k] or info[k] not in inventory:
            raise ValueError('Historical source or decision mismatch')
    for k in ('source.json','calibration.json'):
        if 'old digest '+k+' '+sha(ref/k) not in inventory:
            raise ValueError('Prior source/calibration mismatch')
    if 'prior tasks 100' not in inventory or 'previous replay True' not in inventory:
        raise ValueError('Archived GH subset unavailable')
    write(LOCAL/'prior.json',info)
    hist=history()
    if any(hist.values()) or any(line.startswith('registered seeds in proposed range')
            and not line.endswith('[]') for line in inventory.splitlines()):
        raise ValueError('Review seed use before submission')
    if 'Batch directory already exists' in inventory or 'Possible duplicate GH batch' in inventory:
        raise RuntimeError('Check the existing remote deployment first')
    write(LOCAL/'seed-check.json',hist)
    sources={}
    if git('diff','--name-only',BASE,'--','Python/bnn','experiments/bnn',':!experiments/bnn/gh500'):
        raise ValueError('Check changes to the baseline')
    for f in included():
        k=f.as_posix()
        dst=LOCAL/'src'/f
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((WORK/f).read_bytes().replace(b'\r\n',b'\n'))
        sources[k]=sha(dst)
    changes=git('status','--short','--untracked-files=all')
    (LOCAL/'worktree.txt').write_text(changes+'\n',encoding='utf8')
    log=LOCAL/'local-tests.log'
    tests=log.read_text(encoding='utf8')
    count=re.search(r'Ran (\d+) tests.*\s+OK\b',tests)
    if not count:
        raise RuntimeError('Local tests missing or failed')
    write(LOCAL/'tests.json',dict(passed=int(count[1]),log_sha256=sha(log),
        cases=re.findall(r'^(test_\w+) .*? \.\.\. ok',tests,re.M)))
    if sha(ref/'calibration.json')!=old['artifacts']['calibration.json']:
        raise ValueError('Changed population calibration')
    shutil.copyfile(ref/'calibration.json',LOCAL/'calibration.json')
    shutil.copyfile(LOCAL/'src'/B/'gh500'/'gh-status',LOCAL/'monitor')
    manifest=source_plan()
    write(LOCAL/'manifest.json',manifest)
    files={k:sha(LOCAL/k) for k in ('manifest.json','site.json','monitor','calibration.json','tests.json','prior.json')}
    meta=dict(run_id=RUN,created=now(),branch='main',head=BASE,tests=int(count[1]),
              dirty=bool(changes),worktree_sha=sha(LOCAL/'worktree.txt'),prior=PRIOR,
              prior_revision=old['revision'],sources=sources,revision=ident(sources),artifacts=files)
    write(LOCAL/'source.json',meta)
    verify(LOCAL)
    checksum={**{'src/'+k:v for k,v in sources.items()},**files,'source.json':sha(LOCAL/'source.json')}
    (LOCAL/'checksums.txt').write_bytes(''.join(h+'  '+k+'\n' for k,h in checksum.items()).encode())
    with tarfile.open(LOCAL/'source.tar.gz','w:gz') as tar:
        for k in [*checksum,'checksums.txt']:
            tar.add(LOCAL/k,arcname=k,recursive=False)
    print(meta['revision'],len(sources),'sources',len(manifest['tasks']),'tasks',sha(LOCAL/'source.tar.gz'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repilot',action='store_true')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        from . import engine, analysis, guard, schedule, status, monitor, history, pipeline, stats, report
        from .protocol import ROOT
        meta=verify()
        if ident(source_plan())!=ident(read(ROOT/'manifest.json')):
            raise ValueError('Changed task plan')
        print('Isolated source verified',meta['revision'],meta['tests'])
    else:
        build(args.repilot)
