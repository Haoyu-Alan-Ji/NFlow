"""MSI controller for one frozen RWF study on either CPUs or GPUs."""
import getpass
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from ..finetune.status import call, query, normalized, FAILED
from . import CPU, design as d
from .protocol import ROOT, RUN, read, write, now, sha, ident, verify, folder, valid, replay_valid


COUNTS = {'osc': 1300, 'high2': 400, 'high3': 700}
CPU_CHUNK = {'osc': 1, 'high2': 1, 'high3': 1, 'replay': 5}
CHUNK = CPU_CHUNK if CPU else {'osc': 3, 'high2': 3, 'high3': 3, 'replay': 20}
GPU = {'pilot', 'worker', 'replay'}


def band(cfg):
    return 'osc' if cfg['p'] == 200 else 'high' + str(len(cfg['hidden']))


def budget(site, receipt):
    """Keep measured costs separate from queue deadlines and storage reservations."""
    pilots = d.pilots()
    if (not receipt['ok'] or len(pilots) != 24 or len(receipt['rows']) != len(pilots)
            or (not CPU and not 0 < receipt['total_mb'] < 1e6)):
        raise ValueError('Incomplete preflight')
    cost = {}
    for t, obs in zip(pilots, receipt['rows'], strict=True):
        cfg = t['config']
        key = band(cfg)
        if CPU:
            peak = obs['peak_rss_mb']
            hardware = (obs['device'] == 'cpu' and obs['gpu'] == 'CPU' and obs['peak_gpu_mb'] == 0
                        and obs['cpu_threads'] == site['worker_cpus'] == 6 and obs['mkl_cbwr'] == 'AVX2'
                        and 0 < peak < site['worker_mem_gb'] * 1024 * .9)
        else:
            peak = obs['peak_gpu_mb']
            hardware = 'A100' in obs['gpu'] and 0 < peak < receipt['total_mb'] * .95
        if (not hardware or any(obs[k] != v for k, v in cfg.items())
                or not 0 < obs['steady_p90_s'] < 60 or obs['fit_bytes'] <= 0 or obs['probes'] <= 0
                or not all(math.isfinite(obs[k]) and obs[k] >= 0 for k in
                           ('train_s', 'diag_s', 'fit_wall_s', 'score_s', 'replay_s', 'replay_bytes'))
                or (key == 'osc' and min(obs['replay_s'], obs['replay_bytes']) <= 0)):
            raise ValueError('Pilot signature, timing, archive or device memory invalid')
        n = 24 if key == 'osc' else 22
        # Probe costs scaled to the complete schedule. Keep each fitted model's files
        # and all five difference probes, with room for longer trajectories and retries.
        profile = dict(step_s=obs['steady_p90_s'], probe_s=obs['diag_s']/obs['probes'],
                       fit_s=obs['steady_p90_s']*2000 + obs['diag_s']*n/obs['probes'] + obs['score_s'],
                       replay_s=obs['replay_s'], peak_mb=peak,
                       bytes=obs['fit_bytes'] * max(1, n/obs['probes']) + obs['replay_bytes'])
        cost[key] = {k: max(v, cost.get(key, {}).get(k, 0)) for k, v in profile.items()}
    hours = {k: n*cost[k]['fit_s']/3600 for k, n in COUNTS.items()}
    replay = COUNTS['osc'] * cost['osc']['replay_s']/3600
    reserve = math.ceil(12 + 1.4*sum(n*cost[k]['bytes'] for k, n in COUNTS.items())/1e9)
    arrays = [math.ceil(n / CHUNK[k]) for k, n in {**COUNTS, 'replay': COUNTS['osc']}.items()]
    if (site['group_gb'] < reserve or site['group_files'] < 100000 or
            site['available_gb'] < 12 or site['available_files'] < 20000 or
            site['max_submitted'] < sum(arrays) + 5 or site['max_array'] < max(arrays)):
        raise RuntimeError(f'Insufficient project, home or Slurm quota. Need {reserve} GB project space, '
                           f'100000 project files, 12 GB home, 20000 home files, {sum(arrays)+5} jobs.')
    costs = dict(cost=cost, counts=COUNTS, hours_by_band=hours, replay_hours=replay,
                 reserve_gb=reserve, reserve_files=100000, shard_sizes=CHUNK)
    if CPU:
        threads = site['worker_cpus']
        workers = sum(COUNTS.values())
        if (threads*workers + 1 > site['account_cpus']
                or site['worker_mem_gb']*workers + 4 > site['account_mem_gb']):
            raise RuntimeError('CPU or memory quota too small for the worker arrays and guard')
        costs.update(fit_hours=sum(hours.values()), threads=threads,
                     core_hours=(sum(hours.values()) + replay)*threads)
    else:
        costs.update(gpu_hours=sum(hours.values()) + replay)
    return costs


def setup(meta):
    import torch, numpy, scipy
    from .protocol import source_plan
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
               activation=sha(ROOT/'activate.sh'), device='cpu' if CPU else 'cuda', archive=str(archive))
    write(ROOT/'environment.json', env, True)
    print(env)
    monitor = ROOT/'monitor'
    monitor.chmod(0o700)
    shortcut = ROOT.parents[1]/('rwf-cpu-status' if CPU else 'rwf-status')
    if not os.path.lexists(shortcut):
        shortcut.symlink_to(monitor)
    print('Monitor', shortcut if shortcut.resolve() == monitor else monitor)


def shard_plan(tasks, revision, attempt):
    """Freeze global task *indices*. Recovery never edits the manifest or strips failed starts."""
    if (len(tasks) != 2400 or len({d.key(t) for t in tasks}) != 2400 or
            any(sum(band(t['config']) == k for t in tasks) != n for k, n in COUNTS.items())):
        raise ValueError('Formal manifest mismatch')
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
        if label == 'osc' and (missing or not replay_valid(ROOT, t, revision)):
            todo['replay'].append(i)
    return {k: [ids[i:i+CHUNK[k]] for i in range(0, len(ids), CHUNK[k])] for k, ids in todo.items()}


def deadline(site, cost, label, size, attempt):
    # Include Python startup / archive I/O and wide headroom for node variability.
    secs = cost['osc']['replay_s'] if label == 'replay' else cost[label]['fit_s']
    if CPU:
        # The previous CPU study had slow outliers well beyond pilot-based timing.
        # Budget each retry independently, including any manual recovery of replay.
        extra = min(2, attempt - 1)
        floor = {'osc': 12, 'high2': 24, 'high3': 24, 'replay': 3}[label] * 60
        minutes = max(floor*(4+extra)//4, math.ceil(30 + (secs+10)*size*(4+extra)/60))
        return min(minutes, site['cpu_max_minutes'])
    floor = 30 if label in ('osc', 'replay') else 50
    minutes = max(floor, math.ceil(10 + (secs+10)*size*(3 if attempt == 1 else 5)/60))
    if minutes > site['gpu_max_minutes']:
        raise RuntimeError(f'Pilot timing requires {minutes} minutes for one {label} shard')
    return minutes


def spec(role, stage, attempt, site, revision, dep='', array_size=0, minutes=None, digest='-',
         *, slots=(), round_no=0, exclude=()):
    """Every task is bound to a specific run, attempt and recorded shard plan."""
    kind = 'gpu' if role in GPU and not CPU else 'cpu'
    if role not in GPU | {'handoff', 'prepare', 'freeze', 'finish'} and not (CPU and role == 'guard'):
        raise ValueError('Unexpected Slurm role')
    if (role in ('worker', 'replay')) != bool(array_size) or not 0 <= array_size <= site['max_array']:
        raise ValueError('Array bounds')
    indices = list(range(array_size))
    array = f"0-{array_size-1}" if array_size else ''
    if array and not CPU:
        array += f"%{min(array_size, site['concurrency'])}"
    label = f'{role}-{stage}-{attempt}'
    if slots or round_no or exclude:
        from ..u_init.schedule import ranges
        indices = sorted(slots)
        if (not CPU or role != 'worker' or stage not in COUNTS or dep or round_no not in (1, 2)
                or not indices or any(type(i) is not int or not 0 <= i < array_size for i in indices)
                or len(indices) != len(set(indices))
                or any(not re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]*', host) for host in exclude)):
            raise ValueError('Invalid CPU retry')
        array = ranges(indices)
        label += f'-retry{round_no}-' + ident(indices)[:10]
    name = 'nfr'+revision[:7]+'-'+label
    log = str(ROOT/'logs'/(label + ('-%A_%a' if array else '-%j') + '.log'))
    minutes = minutes or dict(pilot=site['pilot_minutes'], handoff=25, prepare=180 if CPU else 120,
                              guard=95*60, freeze=360 if CPU else 180, finish=site['cpu_minutes']).get(role)
    if not minutes or not 0 < minutes <= site.get(kind+'_max_minutes', 5760):
        raise ValueError('Allocation time out of range')
    cpus, mem = site[kind+'_cpus'], site[kind+'_mem_gb']
    if CPU and site['cpu_partition'] != 'msismall':
        raise ValueError('Unexpected CPU partition')
    if CPU and role in GPU:
        cpus, mem = site['worker_cpus'], site['worker_mem_gb']
    if role == 'handoff':
        cpus, mem = 2, 8
    if role == 'guard':
        cpus, mem = 1, 4
    args = ['sbatch', '--parsable', '--job-name='+name, '--nodes=1', '--ntasks=1', '--no-requeue',
            '--account='+site['account'], '--partition='+site[kind+'_partition'],
            '--chdir='+str(ROOT/'src'), '--output='+log, '--error='+log, '--time='+str(minutes),
            '--mem='+str(mem)+'G', '--cpus-per-task='+str(cpus)]
    if kind == 'gpu':
        args += ['--gres=gpu:'+site['gpu_type']+':1', '--tmp=4G']
    if array:
        args.append('--array='+array)
    if exclude:
        args.append('--exclude='+','.join(sorted(set(exclude))))
    if dep:
        args += ['--dependency='+dep, '--kill-on-invalid-dep=yes']
    elif role in ('prepare', 'pilot') or round_no:
        args.append('--hold')
    args += [str(ROOT/'src/experiments/bnn/rwf_gating/job.sh'), str(ROOT), role, stage, str(attempt), digest]
    job = dict(name=name, role=role, stage=stage, attempt=attempt, dependency=dep, array=array,
               indices=indices, minutes=minutes, command=args,
               partition=site[kind+'_partition'], account=site['account'], log=log)
    if CPU:
        job.update(kind=kind, round_no=round_no, exclude=sorted(set(exclude)))
    return job


def accept(reg, job):
    """Do not guess if Slurm accepted an interrupted submission."""
    path = ROOT/'jobs.json'
    prior = next((j for j in reg['jobs'] if j['name'] == job['name']), None)
    if prior:
        if prior['command'] != job['command']:
            raise ValueError('Changed submission')
        return prior
    if reg.get('pending'):
        if reg['pending'] != job:
            raise RuntimeError('Unresolved Slurm request')
        q, a, errors = query([], name=job['name'])
        ids = {r['id'] for r in q+a}
        if errors or len(ids) != 1:
            raise RuntimeError('Unconfirmed sbatch result. Check '+job['name'])
        jid, = ids
    else:
        reg['pending'] = job
        write(path, reg)
        try:
            reply = subprocess.check_output(job['command'], text=True, timeout=90,
                        env={k:v for k, v in os.environ.items() if not k.startswith('SBATCH_')})
        except subprocess.CalledProcessError:
            reg['pending'] = None
            write(path, reg)
            raise
        jid = reply.strip().split(';')[0]
    if not jid.isdigit() or any(j['id'] == jid for j in reg['jobs']):
        raise RuntimeError('Invalid sbatch response '+jid)
    row = dict(job, id=jid, submitted=now())
    reg['jobs'].append(row)
    reg['pending'] = None
    write(path, reg)
    print(job['name'], jid, job['array'], job['minutes'], job['dependency'], flush=True)
    return row


def release(reg, batch, chain):
    from ..u_init.schedule import check_held
    path = ROOT/'jobs.json'
    head = chain[0]
    if not batch.get('checked'):
        snaps = {}
        for job in chain:
            snap = call(['scontrol', '-o', 'show', 'job', job['id']])
            check_held(job, snap)
            snaps[job['id']] = snap
        tag = head['name'] if head.get('round_no') else head['attempt']
        write(ROOT/f"dependencies-{tag}.json", snaps)
        batch['checked'] = now()
        write(path, reg)
    if not batch.get('released'):
        state = call(['scontrol', '-o', 'show', 'job', head['id']])
        if 'JobHeldUser' in state or 'Priority=0 ' in state:
            call(['scontrol', 'release', head['id']])
        batch['released'] = now()
        write(path, reg)


def retry(reg, site, stage, slots, round_no, exclude=()):
    """Reissue terminal, missing CPU slots. The guard holds submit.lock through release."""
    batch = reg['batch']
    attempt = batch['attempt']
    if (not CPU or stage not in COUNTS or not slots or round_no not in (1, 2)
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
    release(reg, replacement, [replacement])
    return replacement


def submit_pilot(reg, site):
    status = reg.setdefault('pilot', {})
    if status.get('released'):
        print('Pilot already registered.')
        return
    pilot = accept(reg, spec('pilot', 'pilot', 0, site, reg['revision']))
    auto = accept(reg, spec('handoff', 'pilot', 0, site, reg['revision'], 'afterok:'+pilot['id']))
    release(reg, status, [pilot, auto])


def verify_jobs(reg):
    """Check submitted names against both Slurm views while accounting catches up."""
    ids = [j['id'] for j in reg['jobs']]
    if not ids or len(ids) != len(set(ids)) or reg.get('pending'):
        raise ValueError('No unique, fully registered Slurm allocation')
    q, a, errors = query(ids)
    if errors:
        raise RuntimeError(str(errors))
    views = []
    for j in reg['jobs']:
        records = [r for r in q+a if r['id'] == j['id']]
        if not records or any(r['name'] != j['name'] for r in records):
            raise ValueError('Missing or mismatched Slurm job '+j['id'])
        reasons = {r['reason'] for r in q if r['id'] == j['id'] and r['state'] == 'PENDING'}
        if reasons & {'JobHeldUser','JobHeldAdmin','DependencyNeverSatisfied','BadConstraints'}:
            raise RuntimeError('Blocked Slurm job '+j['id']+' '+str(reasons))
        views.append(dict(id=j['id'], name=j['name'], reasons=sorted(reasons),
                          states=sorted({r['state'] for r in records})))
    write(ROOT/'verified.json', dict(at=now(), jobs=views))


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
    if CPU and workers:
        # The guard covers both original and dynamically added replacement arrays.
        # Waiting only on the first three arrays could freeze a partial A selection.
        guard = add('guard', 'guard', 'afterok:'+prep)
        before_lock = 'afterok:'+guard
    else:
        before_lock = 'afterany:'+':'.join(workers) if workers else 'afterok:'+prep
    lock = add('freeze', 'selection', before_lock)
    if plan['replay']:
        replay = add('replay', 'replay', 'afterok:'+lock, plan['replay'])
        add('finish', 'final', 'afterok:'+lock+',afterany:'+replay)
    else:
        add('finish', 'final', 'afterok:'+lock)
    release(reg, batch, chain)


def completed(reg, handoff=False):
    """Only recover after *all* previous slots and controllers have ended."""
    registered = reg['jobs']
    if handoff:
        pilot = next(j for j in registered if j['role'] == 'pilot')
        if not any(j['role'] == 'handoff' and j['id'] == os.environ['SLURM_JOB_ID']
                   and j['dependency'] == 'afterok:'+pilot['id'] for j in registered):
            raise RuntimeError('Unregistered handoff')
        registered = [pilot]
    jobs = {j['id']: dict(j, count=max(j['indices'], default=0)+1) for j in registered}
    required = {(j['id'], str(i)) for j in registered for i in (j['indices'] or [''])}
    for _ in range(48 if handoff else 1):
        q, a, errors = query(list(jobs))
        states = {(r['id'], r['task']):r['state'] for r in normalized(a, jobs)}
        if not errors and not q and required <= states.keys() and all(
                states[k] in FAILED | {'COMPLETED'} for k in required):
            return states
        if handoff:
            # Accounting can lag a just-finished pilot.
            time.sleep(10)
    raise RuntimeError('Jobs still active or Slurm accounting incomplete. No new submission.')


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
    states = completed(reg, action == 'handoff')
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
    if role == 'guard' and CPU:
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
            if t['config']['p'] != 200:
                raise ValueError('Not an interaction replay task')
            pipeline.replay_one(ROOT, t, meta)


def main():
    import fcntl
    action = sys.argv[1]
    meta = verify()
    if action == 'environment':
        return setup(meta)
    env = read(ROOT/'environment.json')
    archive = Path(env['archive'])
    if (sha(ROOT/'activate.sh') != env['activation'] or env['revision'] != meta['revision']
            or env['device'] != ('cpu' if CPU else 'cuda')
            or archive.resolve(strict=True) != archive or archive.stat().st_uid != os.getuid()
            or any((ROOT/k).resolve(strict=True) != archive/k for k in ('data','fits','replay'))):
        raise ValueError('Environment or archive changed')
    site = read(ROOT/'site.json')
    tasks = read(ROOT/'manifest.json')['tasks']
    if action in GPU | {'prepare', 'freeze', 'finish', 'guard'} and not (action == 'pilot' and len(sys.argv) == 2):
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
            verify_jobs(reg)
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
