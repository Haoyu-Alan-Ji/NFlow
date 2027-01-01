"""Release each barrier only after all its original and replacement slots have ended."""
from collections import defaultdict
import os
import subprocess
import time

from ..finetune.status import FAILED, normalized, query
from ..rwf_gating.guard import MAX_RETRIES
from . import design, schedule
from .protocol import ROOT, RUN, encode, folder, ident, now, read, valid, replay_dir, replay_valid, write

POLL = 90


def event(action, **fields):
    row = dict(updated=now(), action=action, **fields)
    path = ROOT/'guard/events.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab') as out:
        out.write(encode(row))
    print(row, flush=True)


def allocations(reg, plan, stage):
    """Each replacement preserves its stage, manifest index and original plan slot."""
    copies, jobs = defaultdict(list), {}
    stages = schedule.GUARDS[stage]
    for j in reg['jobs']:
        if j['stage'] not in stages or j['attempt'] != reg['batch']['attempt']:
            continue
        group, jid = j['stage'], j['id']
        if (j['kind'] != 'cpu' or not jid.isdigit() or jid in jobs or not j['indices']
                or j['role'] != ('replay' if group == 'replay' else 'worker')
                or not j['name'].startswith('nfgh103'+reg['revision'][:7]+'-')):
            raise ValueError('Invalid CPU allocation')
        jobs[jid] = dict(j, count=len(plan[group]))
        for i in j['indices']:
            chain = copies[group, i]
            if j['round_no'] != len(chain) or len(chain) > MAX_RETRIES:
                raise ValueError('Ambiguous retry sequence')
            chain.append(jid)
    expected = {(k,i) for k in stages for i in range(len(plan[k]))}
    if not expected or copies.keys() != expected:
        raise ValueError('Incomplete worker registry')
    return jobs, copies


def snapshot(jobs):
    queue, accounting, errors = query(list(jobs))
    if errors or any(r['name'] != jobs[r['id']]['name'] for r in queue+accounting):
        raise RuntimeError('Slurm snapshot unavailable '+str(errors))
    if any(not r['task'].isdigit() for r in queue):
        raise RuntimeError('Expected individual Slurm array elements')
    active = {(r['id'],r['task']):r for r in queue}
    terminal = {(r['id'],r['task']):r['state'] for r in normalized(accounting,jobs)
                if r['state'] in FAILED | {'COMPLETED'} and (r['id'],r['task']) not in active}
    return active, terminal


class Guard:
    def __init__(self, tasks, reg, site, stage):
        if (ROOT.name != RUN or reg['run_id'] != RUN or schedule.ROOT != ROOT or tasks != design.tasks()):
            raise ValueError('Unexpected GH103 registry or manifest')
        self.site, self.stage = site, stage
        self.rev = reg['revision']
        self.batch = reg['batch']
        self.plan = read(ROOT/f"plans/{self.batch['attempt']}.json")
        if ident(self.plan) != self.batch['digest']:
            raise ValueError('Changed CPU assignments')
        self.jobs = {}
        for k in schedule.GUARDS[stage]:
            rows = design.prefixes() if k == 'prefix' else tasks
            for slot, (idx,) in enumerate(self.plan[k]):
                t = rows[idx]
                if idx < 0 or (k != 'replay' and t['group'] != k):
                    raise ValueError('Wrong CPU slot')
                self.jobs[k,slot] = t
        self.done, self.missing = set(), set()
        self.status = dict(attempt=self.batch['attempt'], stage=stage, total=len(self.jobs), done=0,
                           pending=0, running=0, retried=0, exhausted=0, unconfirmed=0)

    def assess(self, copies, active, terminal):
        retry, missing, blocked = defaultdict(list), set(), []
        for key, chain in copies.items():
            group, slot = key
            tokens = [(jid,str(slot)) for jid in chain]
            if key in self.done or any(tok in active or tok not in terminal for tok in tokens):
                continue
            t = self.jobs[key]
            check, dest = (replay_valid,replay_dir) if group == 'replay' else (valid,folder)
            if check(ROOT,t,self.rev):
                # Valid archives include low scores, numerical failures and unpaired prefixes.
                self.done.add(key)
                continue
            tok = tokens[-1]
            missing.add(tok)
            if tok not in self.missing:
                continue
            # Two agreeing polls, all prior copies inactive, an infrastructure exit
            # and no sealed record. No elapsed-time rule, cancellation or seed change.
            if ((dest(ROOT,t)/'done.json').exists() or len(chain) > MAX_RETRIES
                    or not schedule.interrupted(tok, terminal[tok])):
                blocked.append((group,slot,tok,terminal[tok]))
            else:
                retry[group,len(chain)].append(slot)
        self.missing = missing
        self.status.update(done=len(self.done), retried=sum(len(c)-1 for c in copies.values()),
                           running=sum(r['state']=='RUNNING' for r in active.values()),
                           pending=sum(r['state']=='PENDING' for r in active.values()),
                           exhausted=len(blocked), unconfirmed=len(missing), blocked=blocked[:8])
        return retry

    def poll(self, reg):
        jobs, copies = allocations(reg, self.plan, self.stage)
        try:
            active, terminal = snapshot(jobs)
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            self.missing.clear()
            return 'waiting', str(exc)
        retry = self.assess(copies, active, terminal)
        for (group, round_no), slots in retry.items():
            for n in range(3):
                try:
                    job = schedule.retry(reg, self.site, group, sorted(slots), round_no)
                    break
                except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                    if n == 2:
                        raise
                    event('release_wait', stage=group, slots=sorted(slots), error=str(exc))
                    time.sleep(15)
            self.status['retried'] += len(slots)
            event('retry', job=job['id'], stage=group, slots=sorted(slots), round_no=round_no)
        if not active and len(self.done) == len(self.jobs):
            return 'complete', ''
        if self.status['exhausted'] and len(self.done)+self.status['exhausted'] == len(self.jobs):
            raise RuntimeError('Inspect slots before recovery '+str(self.status['blocked']))
        return 'monitoring', ''


def run(meta, tasks, reg, site, stage):
    import fcntl
    guard = Guard(tasks, reg, site, stage)
    path = ROOT/f'guard/{stage}.json'
    while True:
        try:
            with (ROOT/'submit.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                reg = read(ROOT/'jobs.json')
                if (reg['run_id'] != RUN or reg['revision'] != meta['revision']
                        or reg['batch'] != guard.batch or reg.get('pending')
                        or not any(j['id'] == os.environ['SLURM_JOB_ID'] and j['role'] == 'guard' and j['stage'] == stage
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
