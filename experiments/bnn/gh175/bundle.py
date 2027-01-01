"""Create a deployable, verifiable CPU snapshot using checked-in reference modules."""
import argparse
from pathlib import Path
import re
import shutil
import tarfile
from ..gh425.bundle import included as references, git, WORK, B
from . import BASE, RUN, SINGLE, PRIOR, OLD, design as d
from .deploy import LOCAL
from .protocol import now, read, write, sha, ident, source_plan, verify


def included():
    for path in references():
        if path.suffix=='.py' and path.parts[0]!='test':
            yield path
    for path in sorted((WORK/B/'gh175').iterdir()):
        if path.suffix in ('.py','.sh','.cmd','.md') or path.name=='gh175-status':
            yield path.relative_to(WORK)
    for path in sorted((WORK/'test/bnn').glob('test_gh175*.py')):
        yield path.relative_to(WORK)


def build(repilot=False):
    if ((LOCAL/'submit.done').exists() or ((LOCAL/'upload.done').exists() and not repilot)):
        raise RuntimeError('Protect an existing MSI deployment')
    if git('branch','--show-current')!='main' or git('rev-parse','HEAD')!=BASE:
        raise RuntimeError('Check current base before freezing')
    from .history import validate_tables
    info=validate_tables(WORK/'results/bnn/gh500'/OLD,WORK/'results/bnn/gh103'/PRIOR,WORK/'results/bnn/gh425'/SINGLE)
    inventory=(LOCAL/'inventory.output').read_text(encoding='utf8')
    if ('inspection-finished' not in inventory or 'GH175 existing False False' not in inventory or
            'GH425 saved training states 0 []' not in inventory or
            read(LOCAL/'site.json')['inventory_sha256']!=sha(LOCAL/'inventory.output')):
        raise RuntimeError('Check for an existing deployment and validate the site')
    for label,tag,run,counts in [('old','gh500',OLD,25),('prior','gh103',PRIOR,25),('single','gh425',SINGLE,75)]:
        ref=WORK/'data/bnn'/tag/run
        old=read(ref/'source.json')
        receipt=read(ref/'received.json')
        if (old['revision']!=receipt['revision'] or not receipt['recomputed'] or
                f'{tag} verified {counts} fits' not in inventory):
            raise RuntimeError('Verify historical fit and prefix counts')
        for key in ('revision','selection_sha','frozen_sha'):
            if info[label][key]!=receipt[key] or info[label][key] not in inventory:
                raise ValueError('Historical source or decision mismatch')
        for key in ('source.json','calibration.json'):
            if tag+' digest '+key+' '+sha(ref/key) not in inventory:
                raise ValueError('Prior source/calibration mismatch')
        if any(sha(LOCAL.parents[1]/other/run_id/'calibration.json')!=sha(ref/'calibration.json')
               for other,run_id in [('gh500',OLD),('gh103',PRIOR),('gh425',SINGLE)]):
            raise ValueError('Historical calibration drift')
        for filename,expected in old['sources'].items():
            if filename.endswith('.py'):
                from hashlib import sha256
                if sha256((WORK/filename).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=expected:
                    raise ValueError('Historical implementation drift '+filename)
    if d.PILOT in {t['run_seed'] for t in d.candidates()} or d.PILOT in d.CONFIRM:
        raise ValueError('Pilot overlaps the formal grid')
    write(LOCAL/'prior.json',info)
    sources={}
    if git('diff','--name-only',BASE,'--','Python/bnn','experiments/bnn',':!experiments/bnn/gh175'):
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
    shutil.copyfile(LOCAL/'src'/B/'gh175'/'gh175-status',LOCAL/'monitor')
    manifest=source_plan()
    write(LOCAL/'manifest.json',manifest)
    files={k:sha(LOCAL/k) for k in ('manifest.json','site.json','monitor','calibration.json','tests.json','prior.json')}
    meta=dict(run_id=RUN,created=now(),branch='main',head=BASE,tests=int(count[1]),
              dirty=bool(changes),worktree_sha=sha(LOCAL/'worktree.txt'),prior=PRIOR,
              single=SINGLE,single_revision=info['single']['revision'],
              prior_revision=info['prior']['revision'],old=OLD,old_revision=info['old']['revision'],sources=sources,revision=ident(sources),artifacts=files)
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
