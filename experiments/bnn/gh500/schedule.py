"""One MSI CPU batch for 500 new GH fits on Smooth."""
import getpass
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from ..rwf_gating import schedule as slurm
from . import design as d
from .protocol import ROOT, RUN, read, write, now, sha, ident, verify, folder, valid, replay_valid

COUNTS = {k: 50 for k in d.RECIPES}
CHUNK = {**{k: 1 for k in COUNTS}, 'replay': 5}
TRAIN = {'pilot', 'worker', 'replay'}
TOTAL = sum(COUNTS.values())


def band(cfg):
    return cfg['recipe']


def budget(site, receipt):
    """Estimate full training costs and space from all twenty measured CPU pilots."""
    pilots = d.pilots()
    if not receipt['ok'] or len(pilots) != 20 or len(receipt['rows']) != len(pilots):
        raise ValueError('Incomplete preflight')
    cost = {}
    for t, obs in zip(pilots, receipt['rows'], strict=True):
        cfg = t['config']
        key = band(cfg)
        peak = obs['peak_rss_mb']
        if (obs['device'] != 'cpu' or obs['cpu_threads'] != site['worker_cpus']
                or obs['mkl_cbwr'] != 'AVX2' or not 0 < peak < site['worker_mem_gb']*1024*.9
                or obs.get('gpu','CPU') != 'CPU' or obs.get('peak_gpu_mb',0) != 0
                or any(obs[k] != v for k,v in cfg.items())
                or not all(math.isfinite(obs[k]) and obs[k] > 0 for k in
                           ('steady_p90_s','fit_bytes','probes','replay_s','replay_bytes','fit_wall_s'))
                or not all(math.isfinite(obs[k]) and obs[k] >= 0 for k in ('train_s','diag_s','score_s'))):
            raise ValueError('Invalid pilot specification, CPU settings, timing or files')
        # H1 and H2 add distinct release probes. Both schedules include the 375 anchor.
        n_probes = len(d.checkpoints(cfg))
        if obs['probes'] != len(d.checkpoints(cfg, True)) or len(d.diff(cfg)) != len(d.diff(cfg, True)):
            raise ValueError('Pilot probe or interaction coverage mismatch')
        probe = obs['diag_s']/obs['probes']
        profile = dict(step_s=obs['steady_p90_s'], probe_s=probe,
                       fit_s=obs['steady_p90_s']*2000 + probe*n_probes + obs['score_s'],
                       replay_s=obs['replay_s'], peak_mb=peak,
                       bytes=obs['fit_bytes']*max(1,n_probes/obs['probes']) + obs['replay_bytes'])
        cost[key] = {k:max(v,cost.get(key,{}).get(k,0)) for k,v in profile.items()}
    if set(cost) != set(COUNTS) or cost['D2']['peak_mb'] <= 0:
        raise ValueError('Missing measured pilot profile')
    hours = {k:n*cost[k]['fit_s']/3600 for k,n in COUNTS.items()}
    replay = sum(n*cost[k]['replay_s'] for k,n in COUNTS.items())/3600
    reserve = math.ceil(12 + 1.4*sum(n*cost[k]['bytes'] for k,n in COUNTS.items())/1e9)
    arrays = [math.ceil(n/CHUNK[k]) for k,n in {**COUNTS,'replay':TOTAL}.items()]
    if (site['group_gb'] < reserve or site['group_files'] < 50000 or
            site['available_gb'] < 12 or site['available_files'] < 10000 or
            site['max_submitted'] < sum(arrays)+5 or site['max_array'] < max(arrays)):
        raise RuntimeError(f'Need {reserve} GB and 50000 project files, 12 GB and 10000 home files, '
                           f'{sum(arrays)+5} job slots and arrays of {max(arrays)} elements')
    threads = site['worker_cpus']
    if (threads*TOTAL + 1 > site['account_cpus']
            or site['worker_mem_gb']*TOTAL + 4 > site['account_mem_gb']):
        raise RuntimeError('CPU or memory quota too small for the arrays and guard')
    return dict(cost=cost, counts=COUNTS, hours_by_band=hours, replay_hours=replay,
                reserve_gb=reserve, reserve_files=50000, shard_sizes=CHUNK,
                fit_hours=sum(hours.values()), threads=threads, core_hours=(sum(hours.values())+replay)*threads)


def setup(meta):
    import torch, numpy, scipy
    from .protocol import source_plan
    if slurm.ROOT != ROOT:
        raise ValueError('The Slurm helper must share the frozen source tree')
    if (torch.__version__ != '2.2.2+cu121' or torch.version.cuda != '12.1'
            or numpy.__version__ != '1.26.4' or sys.version_info[:2] != (3, 11)
            or ident(read(ROOT/'manifest.json')) != ident(source_plan())):
        raise RuntimeError('Runtime or frozen plan changed')
    site = read(ROOT/'site.json')
    account = site['account']
    if not re.fullmatch('[A-Za-z0-9._-]+', account) or account in ('.', '..'):
        raise ValueError('Unexpected project')
    base = Path('/projects/standard')/account/'shared'
    if base.resolve(strict=True) != base or not base.is_dir():
        raise ValueError('Project path unavailable')
    archive = base/(getpass.getuser() + '-NFlow-' + RUN + '-' + meta['revision'][:12])
    if os.path.lexists(archive):
        # A failed pilot may have used the same source before the site settings
        # changed. Never borrow a pre-existing archive or replace its symlinks.
        archive = archive.with_name(archive.name + '-' + sha(ROOT/'source.json')[:10])
    archive.mkdir(mode=0o700)
    if (archive.resolve() != archive or archive.stat().st_uid != os.getuid()
            or archive.stat().st_mode & 0o077):
        raise ValueError('Private archive unavailable')
    for key in ('fits', 'replay', 'data'):
        (archive/key).mkdir(mode=0o700)
        (ROOT/key).symlink_to(archive/key, target_is_directory=True)
    env = dict(python=sys.executable, version=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
               numpy=numpy.__version__, scipy=scipy.__version__, revision=meta['revision'],
               activation=sha(ROOT/'activate.sh'), device='cpu', archive=str(archive))
    write(ROOT/'environment.json', env, True)
    print(env)
    monitor = ROOT/'monitor'
    monitor.chmod(0o700)
    shortcut = ROOT.parents[1]/'gh-status'
    if not os.path.lexists(shortcut):
        shortcut.symlink_to(monitor)
    print('Monitor', shortcut if shortcut.resolve() == monitor else monitor)


def shard_plan(tasks, revision, attempt):
    """Freeze global task *indices*. Recovery never edits the manifest or strips failed starts."""
    if (tasks != d.tasks() or len(tasks) != TOTAL or len({d.key(t) for t in tasks}) != TOTAL or
            any(sum(band(t['config']) == k for t in tasks) != n for k, n in COUNTS.items())):
        raise ValueError('Formal manifest mismatch')
    if any(t['gate'] != 'GH' or t['recipe'] not in COUNTS for t in tasks):
        raise ValueError('Historical and non-GH runs are never scheduled')
    todo = {k: [] for k in CHUNK}
    for i, t in enumerate(tasks):
        path = folder(ROOT, t)/'done.json'
        if attempt == 1 and (path.exists() or (ROOT/'replay'/d.key(t)/'done.json').exists()):
            raise ValueError('Unexpected results before first submission')
        missing = attempt == 1 or not valid(ROOT, t, revision)
        label = band(t['config'])
        if missing:
            if path.is_file():
                try:
                    done = read(path)
                except (ValueError, OSError):
                    done = {}
                if done.get('numeric_failure'):
                    raise RuntimeError('Numerical outcome retained. Check damaged archive ' + str(path))
            todo[label].append(i)
        if missing or not replay_valid(ROOT, t, revision):
            todo['replay'].append(i)
    return {k: [ids[i:i+CHUNK[k]] for i in range(0, len(ids), CHUNK[k])] for k, ids in todo.items()}


def deadline(site, cost, label, size, attempt):
    # Replay shards combine multiple recipes. Estimate for the slowest one.
    secs = (max(c['replay_s'] for c in cost.values()) if label == 'replay' else cost[label]['fit_s'])
    extra = min(2, attempt - 1)
    floor = (3 if label == 'replay' else 12)*60
    minutes = max(floor*(4+extra)//4, math.ceil(30+(secs+10)*size*(4+extra)/60))
    return min(minutes, site['cpu_max_minutes'])


def spec(role, stage, attempt, site, revision, dep='', array_size=0, minutes=None, digest='-',
         *, slots=(), round_no=0, exclude=()):
    """Every task is bound to a specific run, attempt and recorded shard plan."""
    if role not in TRAIN | {'handoff', 'prepare', 'freeze', 'finish', 'guard'}:
        raise ValueError('Unexpected Slurm role')
    if (role in ('worker', 'replay')) != bool(array_size) or not 0 <= array_size <= site['max_array']:
        raise ValueError('Array bounds')
    indices = list(range(array_size))
    array = f"0-{array_size-1}" if array_size else ''
    label = f'{role}-{stage}-{attempt}'
    if slots or round_no or exclude:
        from ..u_init.schedule import ranges
        indices = sorted(slots)
        if (role != 'worker' or stage not in COUNTS or dep or round_no not in (1, 2)
                or not indices or any(type(i) is not int or not 0 <= i < array_size for i in indices)
                or len(indices) != len(set(indices))
                or any(not re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]*', host) for host in exclude)):
            raise ValueError('Invalid CPU retry')
        array = ranges(indices)
        label += f'-retry{round_no}-' + ident(indices)[:10]
    name = 'nfgh'+revision[:7]+'-'+label
    log = str(ROOT/'logs'/(label + ('-%A_%a' if array else '-%j') + '.log'))
    minutes = minutes or dict(pilot=site['pilot_minutes'], handoff=25, prepare=180,
                              guard=95*60, freeze=360, finish=site['cpu_minutes']).get(role)
    if not minutes or not 0 < minutes <= site['cpu_max_minutes']:
        raise ValueError('Allocation time out of range')
    cpus, mem = site['cpu_cpus'], site['cpu_mem_gb']
    if site['cpu_partition'] != 'msismall':
        raise ValueError('Unexpected CPU partition')
    if role in TRAIN:
        cpus, mem = site['worker_cpus'], site['worker_mem_gb']
    if role == 'handoff':
        cpus, mem = 2, 8
    if role == 'guard':
        cpus, mem = 1, 4
    args = ['sbatch', '--parsable', '--job-name='+name, '--nodes=1', '--ntasks=1', '--no-requeue',
            '--account='+site['account'], '--partition='+site['cpu_partition'],
            '--chdir='+str(ROOT/'src'), '--output='+log, '--error='+log, '--time='+str(minutes),
            '--mem='+str(mem)+'G', '--cpus-per-task='+str(cpus)]
    if array:
        args.append('--array='+array)
    if exclude:
        args.append('--exclude='+','.join(sorted(set(exclude))))
    if dep:
        args += ['--dependency='+dep, '--kill-on-invalid-dep=yes']
    elif role in ('prepare', 'pilot') or round_no:
        args.append('--hold')
    args += [str(ROOT/'src/experiments/bnn/gh500/job.sh'), str(ROOT), role, stage, str(attempt), digest]
    job = dict(name=name, role=role, stage=stage, attempt=attempt, dependency=dep, array=array,
               indices=indices, minutes=minutes, command=args,
               partition=site['cpu_partition'], account=site['account'], log=log)
    job.update(kind='cpu', round_no=round_no, exclude=sorted(set(exclude)))
    return job


# These common Slurm operations only use the supplied registry, command and
# archive root. They never call the old study's manifest, launch or recovery code.
def accept(reg, job):
    if (slurm.ROOT != ROOT or reg['run_id'] != RUN or ROOT.name != RUN
            or not job['name'].startswith('nfgh'+reg['revision'][:7]+'-')):
        raise ValueError('Refusing a submission outside this GH batch')
    return slurm.accept(reg, job)


def retry(reg, site, stage, slots, round_no, exclude=()):
    """Reissue terminal, missing CPU slots. The guard holds submit.lock through release."""
    batch = reg['batch']
    attempt = batch['attempt']
    if (stage not in COUNTS or not slots or round_no not in (1, 2)
            or reg['run_id'] != RUN or not batch.get('released')
            or not any(j['role'] == 'guard' and j['attempt'] == attempt and
                       j['id'] == os.environ['SLURM_JOB_ID'] for j in reg['jobs'])):
        raise ValueError('Unregistered CPU guard or invalid retry')
    plan = read(ROOT/f'plans/{attempt}.json')
    if ident(plan) != batch['digest'] or any(len(ids) != 1 for ids in plan[stage]):
        raise ValueError('Wrong CPU plan for replacement array')
    cost = read(ROOT/'budget.json')['cost']
    job = spec('worker', stage, attempt, site, reg['revision'], array_size=len(plan[stage]),
               minutes=deadline(site, cost, stage, 1, attempt + round_no), digest=batch['digest'],
               slots=slots, round_no=round_no, exclude=exclude)
    for prior in reg['jobs']:
        if (prior['attempt'] == attempt and prior['stage'] == stage and prior['name'] != job['name']
                and prior.get('round_no', 0) >= round_no and set(prior['indices']).intersection(slots)):
            raise ValueError('Overlapping CPU retries')
    replacement = accept(reg, job)
    slurm.release(reg, replacement, [replacement])
    return replacement


def submit_pilot(reg, site):
    status = reg.setdefault('pilot', {})
    if status.get('released'):
        print('Pilot already registered.')
        return
    pilot = accept(reg, spec('pilot', 'pilot', 0, site, reg['revision']))
    auto = accept(reg, spec('handoff', 'pilot', 0, site, reg['revision'], 'afterok:'+pilot['id']))
    slurm.release(reg, status, [pilot, auto])


def launch(reg, site):
    """Submit the full chain behind a held CPU job; verify every dependency before releasing."""
    batch = reg['batch']
    attempt = batch['attempt']
    plan = read(ROOT/f'plans/{attempt}.json')
    if ident(plan) != batch['digest']:
        raise ValueError('Changed array assignments')
    cost = read(ROOT/'budget.json')['cost']
    chain = []

    def add(role, label, dep='', parts=None):
        size, minutes = 0, None
        if parts:
            size = len(parts)
            minutes = deadline(site, cost, label, max(map(len, parts)), attempt)
        job = accept(reg, spec(role, label, attempt, site, reg['revision'], dep,
                               size, minutes, batch['digest']))
        chain.append(job)
        return job['id']

    prep = add('prepare', 'data')
    workers = [add('worker', k, 'afterok:'+prep, plan[k]) for k in COUNTS if plan[k]]
    if workers:
        # The guard covers both original and dynamically added replacement arrays.
        # Waiting only on the original arrays could freeze a partial A selection.
        guard = add('guard', 'guard', 'afterok:'+prep)
        before_lock = 'afterok:'+guard
    else:
        before_lock = 'afterok:'+prep
    lock = add('freeze', 'selection', before_lock)
    if plan['replay']:
        replay = add('replay', 'replay', 'afterok:'+lock, plan['replay'])
        add('finish', 'final', 'afterok:'+lock+',afterany:'+replay)
    else:
        add('finish', 'final', 'afterok:'+lock)
    slurm.release(reg, batch, chain)


def submit(reg, site, action, tasks):
    if (ROOT/'complete.json').exists():
        print('Already complete. No additional training submitted.')
        return
    prior = reg.get('batch')
    if prior:
        if not prior.get('released'):
            return launch(reg, site)
        if action != 'recover':
            print('Already released. Use recover only for gaps.')
            return
    states = slurm.completed(reg, action == 'handoff')
    receipt = read(ROOT/'pilot/receipt.json')
    if (receipt['revision'] != reg['revision']
            or not any(j['role'] == 'pilot' and j['id'] == receipt['job'] for j in reg['jobs'])
            or states.get((receipt['job'], '')) != 'COMPLETED'):
        raise RuntimeError('No validated pilot for this snapshot')
    costs = budget(site, receipt)
    write(ROOT/'pilot/accepted.json', receipt, True)
    write(ROOT/'budget.json', costs, True)
    attempt = prior['attempt'] + 1 if prior else 1
    plan = shard_plan(tasks, reg['revision'], attempt)
    write(ROOT/f'plans/{attempt}.json', plan, True)
    reg['batch'] = dict(attempt=attempt, digest=ident(plan),
                        counts={k:sum(map(len, v)) for k, v in plan.items()})
    write(ROOT/'jobs.json', reg)
    return launch(reg, site)


def execute(meta, tasks, role):
    """Never run training, pilot or evaluation outside its registered compute allocation."""
    from . import pipeline
    stage, attempt, digest = sys.argv[2:5]
    array = role in ('worker', 'replay')
    jid = os.environ['SLURM_ARRAY_JOB_ID' if array else 'SLURM_JOB_ID']
    reg = read(ROOT/'jobs.json')
    job = next((j for j in reg['jobs'] if j['id'] == jid), None)
    if (reg['run_id'] != RUN or reg['revision'] != meta['revision'] or not job
            or job['stage'] != stage or job['role'] != role or job['attempt'] != int(attempt)):
        raise RuntimeError('Unregistered Slurm allocation')
    if role == 'pilot':
        return pipeline.pilot_run(meta)
    batch = reg['batch']
    plan = read(ROOT/f"plans/{batch['attempt']}.json")
    if (digest != batch['digest'] or batch['attempt'] != int(attempt) or ident(plan) != digest
            or not read(ROOT/'pilot/accepted.json')['ok']):
        raise ValueError('Wrong batch plan or unverified pilot')
    if role == 'prepare':
        return pipeline.prepare(ROOT)
    if role == 'guard':
        from . import guard
        return guard.run(meta, tasks, reg, read(ROOT/'site.json'))
    if role == 'freeze':
        return pipeline.freeze(ROOT, meta)
    if role in ('replay', 'finish') and not (ROOT/'decisions/frozen.json').is_file():
        raise ValueError('A selection not locked')
    if role == 'finish':
        return pipeline.finish(ROOT, meta)
    slot = int(os.environ['SLURM_ARRAY_TASK_ID'])
    if (not array or (stage == 'replay') != (role == 'replay')
            or not 0 <= slot < len(plan[stage]) or slot not in job['indices']):
        raise ValueError('Wrong array slot')
    for i in plan[stage][slot]:
        t = tasks[i]
        print(role, stage, i, d.key(t), flush=True)
        if role == 'worker':
            if band(t['config']) != stage:
                raise ValueError('Wrong training band')
            pipeline.fit_one(ROOT, t, meta)
        else:
            if t['scenario'] != 'smooth_p200_r0_w1':
                raise ValueError('Not an interaction replay task')
            pipeline.replay_one(ROOT, t, meta)


def main():
    import fcntl
    action = sys.argv[1]
    meta = verify()
    if slurm.ROOT != ROOT or ROOT.name != RUN:
        raise ValueError('Wrong source root for the GH study')
    if action == 'environment':
        return setup(meta)
    env = read(ROOT/'environment.json')
    archive = Path(env['archive'])
    if (sha(ROOT/'activate.sh') != env['activation'] or env['revision'] != meta['revision']
            or env['device'] != 'cpu'
            or archive.resolve(strict=True) != archive or archive.stat().st_uid != os.getuid()
            or any((ROOT/k).resolve(strict=True) != archive/k for k in ('data','fits','replay'))):
        raise ValueError('Environment or archive changed')
    site = read(ROOT/'site.json')
    tasks = read(ROOT/'manifest.json')['tasks']
    if tasks != d.tasks():
        raise ValueError('Unexpected historical or non-GH run in the training plan')
    if action in TRAIN | {'prepare', 'freeze', 'finish', 'guard'} and not (action == 'pilot' and len(sys.argv) == 2):
        return execute(meta, tasks, action)
    with (ROOT/'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = ROOT/'jobs.json'
        reg = read(path) if path.exists() else dict(run_id=RUN, revision=meta['revision'], jobs=[])
        if reg['revision'] != meta['revision'] or reg['run_id'] != RUN:
            raise ValueError('Wrong batch')
        if action == 'pilot':
            return submit_pilot(reg, site)
        if action == 'verify':
            slurm.verify_jobs(reg)
            return subprocess.run([str(ROOT/'monitor')], check=True)
        if action not in ('submit', 'recover', 'handoff'):
            raise ValueError(action)
        return submit(reg, site, action, tasks)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if os.getenv('SLURM_JOB_ID'):
            write(ROOT/'errors'/(sys.argv[1]+'-'+os.environ['SLURM_JOB_ID']+'.json'),
                  dict(stage=sys.argv[1], job=os.environ['SLURM_JOB_ID'], array=os.getenv('SLURM_ARRAY_JOB_ID'),
                       task=os.getenv('SLURM_ARRAY_TASK_ID'), updated=now(), error=repr(exc)[:1200]))
        raise
