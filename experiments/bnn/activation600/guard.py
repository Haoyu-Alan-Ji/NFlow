"""Monitor only the registered activation fits; release selection after every valid receipt."""
from collections import defaultdict
import os
from statistics import median
import subprocess
import time

from ..rwf_gating import guard as watchdog
from ..rwf_gating.guard import MAX_RETRIES, POLL, diagnose, seconds, snapshot
from . import design, schedule
from .protocol import ROOT, RUN, encode, folder, ident, now, read, valid, write


def event(action, **fields):
    row = dict(updated=now(), action=action, **fields)
    path = ROOT/'guard/events.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab') as out:
        out.write(encode(row))
    print(row, flush=True)


def allocations(reg, plan):
    """A retry keeps the same plan index. Every earlier allocation must also be terminal."""
    copies = defaultdict(list)
    jobs = {}
    for j in reg['jobs']:
        if j['role'] != 'worker' or j['attempt'] != reg['batch']['attempt']:
            continue
        stage, jid = j['stage'], j['id']
        if (j['kind'] != 'cpu' or not jid.isdigit() or jid in jobs
                or not j['name'].startswith('nfa'+reg['revision'][:7]+'-')
                or stage not in schedule.COUNTS or not j['indices']):
            raise ValueError('Invalid CPU allocation')
        jobs[jid] = dict(j, count=len(plan[stage]))
        for i in j['indices']:
            chain = copies[stage, i]
            if j.get('round_no', 0) != len(chain) or len(chain) > MAX_RETRIES:
                raise ValueError('Ambiguous retry sequence')
            chain.append(jid)
    expected = {(stage, i) for stage in schedule.COUNTS for i in range(len(plan[stage]))}
    if copies.keys() != expected:
        raise ValueError('Incomplete worker registry')
    return jobs, copies


class Guard:
    def __init__(self, tasks, reg, site):
        # The shared heartbeat and single-slot cancellation helpers are bound to
        # the installed snapshot. Never let them act on a neighbouring run.
        if (watchdog.ROOT != ROOT or ROOT.name != RUN or reg['run_id'] != RUN
                or schedule.ROOT != ROOT or tasks != design.tasks()):
            raise ValueError('Unexpected activation registry or manifest')
        self.tasks, self.site = tasks, site
        self.rev = reg['revision']
        self.batch = reg['batch']
        self.plan = read(ROOT/f"plans/{self.batch['attempt']}.json")
        if ident(self.plan) != self.batch['digest']:
            raise ValueError('Changed CPU assignments')
        self.jobs = {}
        for stage in schedule.COUNTS:
            for slot, (idx,) in enumerate(self.plan[stage]):
                t = tasks[idx]
                if (schedule.band(t['config']) != stage or t['endpoint'] != 2000
                        or watchdog.folder(ROOT,t) != folder(ROOT,t)):
                    raise ValueError('Wrong CPU training slot')
                self.jobs[stage, slot] = t
        self.done = set()
        self.times = defaultdict(list)
        self.history = defaultdict(list)
        self.strikes = {}
        self.missing = set()
        self.cancelled = {}
        self.status = dict(attempt=self.batch['attempt'], total=len(self.jobs), done=0, pending=0,
                           running=0, suspects=[], cancelled=0, retried=0, exhausted=0)

    def assess(self, jobs, copies, active, terminal):
        retry, missing, exhausted = defaultdict(list), set(), []
        for key, chain in copies.items():
            if key in self.done or not all((jid, str(key[1])) in terminal for jid in chain):
                continue
            t = self.jobs[key]
            path = folder(ROOT, t)/'done.json'
            if path.is_file():
                rec = read(path)
                if valid(ROOT, t, self.rev):
                    self.done.add(key)
                    if not rec['numeric_failure'] and rec['wall_s'] > 0:
                        for group in (key[0], t['config_id']):
                            self.times[group].append(rec['wall_s'])
                    continue
                if rec.get('numeric_failure'):
                    raise ValueError('Damaged numerical failure archive '+design.key(t))
            # Require two consecutive complete accounting snapshots for the same allocation.
            token = (chain[-1], str(key[1]))
            missing.add(token)
            if token in self.missing:
                if len(chain) > MAX_RETRIES:
                    exhausted.append(key)
                else:
                    retry[key[0], len(chain)].append(key[1])
        self.missing = missing
        self.status.update(done=len(self.done), retried=sum(len(c)-1 for c in copies.values()),
                           running=sum(r['state']=='RUNNING' for r in active.values()),
                           pending=sum(r['state']=='PENDING' for r in active.values()),
                           exhausted=len(exhausted), suspects=[])
        # Wait for the tail. No cancellation of queued jobs, mass resets or final retries.
        strikes = {}
        if len(self.jobs)-len(self.done) <= max(1, min(64, len(self.jobs)//10)):
            for key, chain in copies.items():
                token = (chain[-1], str(key[1]))
                row = active.get(token)
                if (key in self.done or len(chain) > MAX_RETRIES or token in self.cancelled
                        or not row or row['state'] != 'RUNNING'
                        or any((j, token[1]) not in terminal for j in chain[:-1])):
                    continue
                t = self.jobs[key]
                samples = self.times[t['config_id']]
                if len(samples) < 10:
                    samples = self.times[key[0]]
                if len(samples) < 10 or (folder(ROOT, t)/'done.json').exists():
                    continue
                beat = watchdog.progress(t, self.rev, *token)
                diag = diagnose(beat, seconds(row['used']), median(samples), time.time(), self.history[token])
                if not diag:
                    continue
                cause = (token, diag['reason'], diag['step'] if diag['reason'] != 'slow' else None)
                strikes[cause] = self.strikes.get(cause, 0)+1
                suspect = dict(job='_'.join(token), key=design.key(t), checks=strikes[cause], **diag)
                self.status['suspects'].append(suspect)
                if strikes[cause] >= 3:
                    try:
                        node = watchdog.cancel(jobs[token[0]], token[1], t, self.rev, beat)
                    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                        event('cancel_skipped', error=str(exc), **suspect)
                        continue
                    if node is not None:
                        self.cancelled[token] = node
                        event('cancel_requested', node=node, **suspect)
        self.strikes = strikes
        self.status.update(cancelled=len(self.cancelled))
        return retry

    def poll(self, reg):
        jobs, copies = allocations(reg, self.plan)
        try:
            active, terminal = snapshot(jobs)
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            self.strikes.clear()
            self.missing.clear()
            return 'waiting', str(exc)
        retry = self.assess(jobs, copies, active, terminal)
        for (stage, round_no), slots in retry.items():
            nodes = {self.cancelled.get((jid, str(i))) for i in slots for jid in copies[stage, i]}
            exclude = sorted(n for n in nodes if n)[:4]
            # The submitter remembers accepted job IDs and reconciles ambiguous responses.
            # Retry the identical request if Slurm was briefly unreachable during release.
            for n in range(3):
                try:
                    job = schedule.retry(reg, self.site, stage, sorted(slots), round_no, exclude=exclude)
                    break
                except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                    if n == 2:
                        raise
                    event('release_wait', stage=stage, slots=sorted(slots), error=str(exc))
                    time.sleep(15)
            self.status['retried'] += len(slots)
            event('retry', job=job['id'], stage=stage, slots=sorted(slots), round_no=round_no,
                  exclude=exclude)
        if not active and len(self.done) == len(self.jobs):
            return 'complete', ''
        if self.status['exhausted'] and len(self.done)+self.status['exhausted'] == len(self.jobs):
            raise RuntimeError('Two automatic retries exhausted. Inspect missing fits before recovery.')
        return 'monitoring', ''


def run(meta, tasks, reg, site):
    import fcntl
    guard = Guard(tasks, reg, site)
    path = ROOT/'guard/status.json'
    while True:
        try:
            with (ROOT/'submit.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                reg = read(ROOT/'jobs.json')
                if (reg['run_id'] != RUN or reg['revision'] != meta['revision']
                        or reg['batch'] != guard.batch or reg.get('pending')
                        or not any(j['id'] == os.environ['SLURM_JOB_ID'] and j['role'] == 'guard'
                                   and j['attempt'] == guard.batch['attempt'] for j in reg['jobs'])):
                    raise ValueError('Unregistered CPU guard or changed batch')
                state, detail = guard.poll(reg)
        except Exception as exc:
            write(path, dict(guard.status, updated=now(), state='error', detail=str(exc)))
            raise
        write(path, dict(guard.status, updated=now(), state=state, detail=detail))
        if state == 'complete':
            return
        time.sleep(POLL)
