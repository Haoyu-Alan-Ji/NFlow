"""One-off Slurm time extensions for the frozen 2026-12-28 CPU replication.

Run with the batch directory as cwd. This is separate from training and never
edits the frozen snapshot, its original cost estimates, or the job registry.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys


RUN = 'ucpu_20261228_5ff89e6_a'
REV = '11d9211112d78c92498f9ff407b01b8b93bb58dd43cca5c2aa68051e8d1a68b7'
MINUTES = {'osc-2000':720, 'high2-2000':2160, 'high3-2000':2160,
           'prepare':180, 'advance':180, 'finish':480}

# Saved in the run directory as a standalone, standard-library-only Slurm job.
GUARD = r'''
import datetime, json, os, re, subprocess, time
from pathlib import Path


def log(*message):
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'), *message, flush=True)


def minutes(value):
    days, _, clock = value.rpartition('-')
    h, m, s = map(int, clock.split(':'))
    return int(days or 0)*1440 + h*60 + m + int(s > 0)


def fields(line):
    return dict(word.split('=',1) for word in line.split() if '=' in word)


def call(*args):
    return subprocess.check_output(args, universal_newlines=True, timeout=25, stderr=subprocess.STDOUT)


def inspect_job(root, job):
    rows = [fields(s) for s in call('scontrol','-o','show','job',job['id']).splitlines() if s]
    if not rows:
        raise RuntimeError('job not visible')
    for row in rows:
        if (row.get('ArrayJobId',row.get('JobId')) != job['id']
            or row.get('JobName') != job['name'] or row.get('WorkDir') != str(root/'src')
            or row.get('Account') != job['account'] or row.get('Partition') != 'msismall'
            or row.get('UserId','').split('(')[0] != root.parents[2].name):
            raise ValueError('Slurm job identity mismatch')
    return rows


def extend(root, job, limits):
    jid = job['id']
    label = job['band'] if job['role']=='worker' else job['role']
    if (not re.fullmatch(r'[0-9]+',jid) or not job['name'].startswith('nfc11d9211-')
        or job['partition']!='msismall' or job['stage'] not in ('dev1','dev2','dev3','confirm','final')):
        raise ValueError('bad job registration')
    target = limits[label]
    rows = inspect_job(root,job)
    existing = [minutes(r['TimeLimit']) for r in rows]
    if min(existing) >= target:
        log(jid, job['name'], 'confirmed minutes', min(existing))
        return
    if any(r['JobState']!='PENDING' for r in rows) or max(existing) > target:
        log(jid, 'no change, already active or split with different limits', sorted(set(existing)))
        return
    call('scontrol','update','JobId='+jid,'TimeLimit='+str(target))
    observed = min(minutes(r['TimeLimit']) for r in inspect_job(root,job))
    if observed < target:
        raise RuntimeError('time limit not confirmed')
    log(jid, job['name'], 'minutes', min(existing), '->',observed)


def main():
    root = Path.cwd()
    cfg = json.loads((root/'walltime/limits.json').read_text())
    if root != Path.home()/'NFlow/msi_bnn'/cfg['run_id']:
        raise ValueError('batch directory')
    seen = set()
    failures = {}
    path = root/'jobs.json'
    stamp = None
    log('watching CPU job registrations',cfg)
    while not (root/'complete.json').exists():
        stat = path.stat()
        key = (stat.st_ino,stat.st_mtime_ns,stat.st_size)
        if key != stamp:
            reg = json.loads(path.read_text())
            if reg['run_id']!=cfg['run_id'] or reg['revision']!=cfg['revision']:
                raise ValueError('different registration')
            stamp = key
            for job in reg['jobs']:
                jid = job['id']
                if jid in seen or job['attempt'] < 2 or jid in ('11552837','11552838'):
                    continue
                try:
                    extend(root,job,cfg['minutes'])
                except (RuntimeError, subprocess.SubprocessError, OSError) as e:
                    failures[jid] = failures.get(jid,0)+1
                    log(jid,'check failed',str(e)[:240],str(getattr(e,'output',''))[:240])
                    if failures[jid] < 4:
                        stamp = None
                        continue
                seen.add(jid)
                if job['role']=='finish':
                    log('final job registered, exiting')
                    return
        # No Slurm polling. Only stat our small, atomically published registry.
        time.sleep(3)

if __name__=='__main__':
    main()
'''


def install(root):
    import fcntl
    if root != Path.home()/'NFlow/msi_bnn'/RUN:
        raise ValueError('Unexpected location')
    reg = json.loads((root/'jobs.json').read_text())
    site = json.loads((root/'site.json').read_text())
    if (reg['run_id']!=RUN or reg['revision']!=REV or site['cpu_partition']!='msismall'
        or site['cpu_max_minutes']<84*60 or '11552838' not in {j['id'] for j in reg['jobs']}):
        raise ValueError('Unexpected CPU allocation')
    dest = root/'walltime'
    dest.mkdir(exist_ok=True, mode=0o700)
    if dest.is_symlink() or dest.stat().st_uid!=os.getuid():
        raise ValueError('Expected private run directory')
    cfg = dict(run_id=RUN, revision=REV, minutes=MINUTES,
               script_sha=hashlib.sha256(GUARD.encode()).hexdigest())
    with (dest/'install.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name, content in [('guard.py',GUARD),('limits.json',json.dumps(cfg,sort_keys=True))]:
            out=dest/name
            if out.exists():
                if out.read_text()!=content:
                    raise RuntimeError('policy differs from installed version')
            else:
                out.write_text(content)
        receipt=dest/'controller.id'
        if not receipt.exists() and not (root/'complete.json').exists():
            # A lost sbatch reply must not launch a duplicate.
            (dest/'submission').touch(exist_ok=False)
            cmd=['sbatch','--parsable','--partition=msismall','--account='+site['account'],
                 '--job-name=nfc11d9211-time-limits','--nodes=1','--ntasks=1','--cpus-per-task=1',
                 '--mem=512M','--time=3-12:00:00','--no-requeue','--chdir='+str(root),
                 '--output='+str(dest/'guard.log'),'--error='+str(dest/'guard.log'),
                 '--wrap=/usr/bin/env python3 -Bu walltime/guard.py']
            jid=subprocess.check_output(cmd,text=True,timeout=60).strip().split(';')[0]
            if not jid.isdigit():
                raise ValueError('unconfirmed guard id')
            receipt.write_text(jid+'\n')
        if receipt.exists():
            print('CPU limit controller', receipt.read_text().strip(), cfg)


def gpu_progress(root):
    gpu=root.parent/'uinit_20261228_5ff89e6_a'
    if json.loads((gpu/'source.json').read_text())['revision'] != '10b7a9e87577b01fb336e9b85b98cda8f98d194d3c425d737346018bfc022525':
        raise ValueError('Unrecognized GPU batch')
    env=dict(os.environ)
    env.pop('NFLOW_U_CPU',None)
    subprocess.run([str(gpu/'monitor')],env=env,cwd=gpu,timeout=100,check=True)


if __name__=='__main__':
    if sys.argv[1:] != ['install']:
        raise SystemExit('Expected install')
    install(Path.cwd())
    gpu_progress(Path.cwd())
