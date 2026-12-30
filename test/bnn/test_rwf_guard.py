"""Run the CPU watchdog against simulated Slurm snapshots, using real per-fit receipts."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
import getpass
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.bnn.rwf_gating import guard as g, schedule as s, protocol as p


SITE = dict(account='team', cpu_partition='msismall', cpu_cpus=4, cpu_mem_gb=16,
            cpu_max_minutes=5760, worker_cpus=4, worker_mem_gb=12, pilot_minutes=90,
            cpu_minutes=300, max_array=4000)


def beat(step, elapsed, idle=0):
    return dict(step=step, elapsed_s=elapsed,
                updated=datetime.fromtimestamp(100000-idle, timezone.utc).isoformat())


class Diagnosis(unittest.TestCase):
    def test_timing_and_recovery(self):
        self.assertEqual(g.seconds('1-00:30:00'), 88200)
        self.assertEqual(g.seconds('10:30'), 630)
        self.assertIsNone(g.diagnose({}, 1750, 3600, 100000, []))
        self.assertEqual(g.diagnose({}, 1850, 3600, 100000, [])['reason'], 'no_heartbeat')
        self.assertIsNone(g.diagnose(beat(2000, 5400, 2000), 7400, 3600, 100000, []))
        self.assertIsNone(g.diagnose(beat(450, 1000, 2100), 3100, 28800, 100000, []))
        history = []
        self.assertIsNone(g.diagnose(beat(300, 4000), 4000, 3600, 100000, history))
        diag = g.diagnose(beat(375, 5000), 5000, 3600, 100000, history)
        self.assertEqual(diag['reason'], 'slow')
        self.assertGreater(diag['eta_s'], 20000)
        # Recent speed normalized even though the average still appears slow.
        self.assertIsNone(g.diagnose(beat(700, 6000), 6000, 3600, 100000, history))
        # The slow node will finish well before a new fit can replace it.
        self.assertIsNone(g.diagnose(beat(1900, 20000), 20000, 3600, 100000, [(19000, 1800)]))


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = g.design.tasks()[:12]

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))/p.RUN
        self.enterContext(redirect_stdout(io.StringIO()))
        for module in (s, g):
            self.enterContext(patch.object(module, 'ROOT', self.root))
            self.enterContext(patch.object(module, 'CPU', True))
        self.enterContext(patch.dict(os.environ, SLURM_JOB_ID='91'))
        self.enterContext(patch.object(g.time, 'time', return_value=100000))
        self.enterContext(patch.object(g.time, 'sleep'))
        self.scontrol = self.enterContext(patch.object(g, 'call', side_effect=self.controller))
        self.query = self.enterContext(patch.object(g, 'query'))
        self.sbatch = self.enterContext(patch.object(s.subprocess, 'check_output', side_effect=['92','93']))
        self.release = self.enterContext(patch.object(s, 'call', side_effect=self.release_job))
        plan = dict(osc=[[i] for i in range(12)], high2=[], high3=[], replay=[])
        p.write(self.root/'plans/1.json', plan)
        p.write(self.root/'budget.json', dict(cost=dict(osc=dict(fit_s=3600))))
        worker = s.spec('worker', 'osc', 1, SITE, 'rev', 'afterok:89', 12, 720, p.ident(plan))
        self.reg = dict(run_id=p.RUN, revision='rev', batch=dict(attempt=1, released='ok', digest=p.ident(plan)),
                        jobs=[dict(worker, id='90'), dict(name='guard', role='guard', stage='train',
                                                          id='91', attempt=1)])
        p.write(self.root/'jobs.json', self.reg)
        self.guard = g.Guard(self.tasks, self.reg, SITE)
        self.finished = [self.row('90', i, 'COMPLETED') for i in range(11)]
        self.running = self.row('90', 11, 'RUNNING')
        self.query.return_value = ([self.running], self.finished, [])
        self.task = self.tasks[11]
        self.folder = p.folder(self.root, self.task)
        self.beat = dict(beat(250, 1200, 2400), task=self.task, revision='rev',
                         array='90', array_task='11', job_id='115')
        p.write(self.folder/'progress.json', self.beat)
        for i in range(11):
            self.seal(i, failure=i==0)

    def seal(self, i, failure=False):
        t = self.tasks[i]
        path = p.folder(self.root, t)
        ref = dict(data_hash='data', split_hash='split')
        p.write(p.data_dir(self.root, t)/'data.json', ref)
        for f in p.FILES:
            p.write(path/f, {'task':i})
        p.write(path/'done.json', dict(task=t, revision='rev', stage='confirm', wall_s=3600,
                steps=300 if failure else 2000, numeric_failure='nonfinite' if failure else '',
                files={f:p.sha(path/f) for f in p.FILES}, **ref))

    def row(self, jid, i, state):
        job = next(j for j in self.reg['jobs'] if j['id']==jid)
        return dict(id=jid, name=job['name'], task=str(i), state=state, used='1:00:00')

    def controller(self, args):
        if args[0] == 'scancel':
            self.assertEqual(args, ['scancel', '90_11'])
            return ''
        self.assertEqual(args, ['scontrol', '-o', 'show', 'job', '90_11'])
        return (f"JobName={self.running['name']} JobId=115 ArrayJobId=90 ArrayTaskId=11 "
                f"Partition=msismall Account=team WorkDir={self.root/'src'} NodeList=slow7 "
                f"UserId={getpass.getuser()}(1) JobState=RUNNING")

    def release_job(self, args):
        job = self.reg['jobs'][-1]
        if 'release' in args:
            return ''
        return (f"JobName={job['name']} Partition=msismall Account=team ArrayJobId={job['id']} "
                "ArrayTaskId=11 Reason=JobHeldUser")

    def poll(self, count=1):
        for _ in range(count):
            state, _ = self.guard.poll(self.reg)
        return state

    def test_tail_cancel_retry_and_seal(self):
        self.poll(2)
        self.scontrol.assert_not_called()
        self.poll(2)
        self.assertEqual(self.scontrol.call_count, 2)
        self.assertEqual(self.guard.status['cancelled'], 1)
        self.finished.append(self.row('90', 11, 'CANCELLED'))
        self.poll(2)  # sacct says cancelled, squeue still has the element
        self.sbatch.assert_not_called()
        self.query.return_value = ([], self.finished, [])
        self.poll()
        self.sbatch.assert_not_called()
        self.poll()
        job = self.reg['jobs'][-1]
        self.assertEqual(job['indices'], [11])
        self.assertEqual(job['exclude'], ['slow7'])
        self.assertEqual(job['round_no'], 1)
        self.assertIn('--array=11', job['command'])
        self.assertTrue(job['released'])
        self.assertEqual(p.read(self.root/'jobs.json'), self.reg)
        self.query.return_value = ([self.row('92', 11, 'RUNNING') | {'used':'0:05'}], self.finished, [])
        self.poll(3)  # the previous allocation's stale heartbeat is ignored
        self.assertEqual(self.scontrol.call_count, 2)
        self.seal(11, failure=True)
        self.finished.append(self.row('92', 11, 'COMPLETED'))
        self.query.return_value = ([], self.finished, [])
        self.assertEqual(self.poll(), 'complete')
        self.assertEqual(self.guard.status['done'], 12)
        self.assertEqual(self.sbatch.call_count, 1)

    def test_queue_gaps_failures_and_bounded_retries(self):
        self.running['state'] = 'PENDING'
        self.poll(3)
        self.query.return_value = ([], self.finished, [])
        self.poll(3)  # missing from queue with no final accounting
        self.scontrol.assert_not_called()
        self.sbatch.assert_not_called()
        self.finished.append(self.row('90', 11, 'TIMEOUT'))
        self.poll()
        self.query.return_value = ([], [], ['accounting unavailable'])
        self.assertEqual(self.poll(), 'waiting')
        self.query.return_value = ([], self.finished, [])
        self.poll()
        self.sbatch.assert_not_called()
        self.poll()
        self.finished.append(self.row('92', 11, 'NODE_FAIL'))
        self.poll(2)
        self.assertEqual(self.reg['jobs'][-1]['round_no'], 2)
        self.query.return_value = ([self.row('93', 11, 'RUNNING')], self.finished, [])
        self.poll(4)
        self.scontrol.assert_not_called()
        self.finished.append(self.row('93', 11, 'FAILED'))
        self.query.return_value = ([], self.finished, [])
        with self.assertRaisesRegex(RuntimeError, 'exhausted'):
            self.poll(2)
        self.assertEqual(self.sbatch.call_count, 2)

    def test_no_cancel_after_heartbeat_or_identity_change(self):
        job = self.reg['jobs'][0]
        with patch.object(g, 'call', return_value=self.controller(
                ['scontrol','-o','show','job','90_11']).replace('ArrayTaskId=11','ArrayTaskId=1')) as ctl:
            self.assertIsNone(g.cancel(job,'11',self.task,'rev',self.beat))
            self.assertEqual(ctl.call_count, 1)
        p.write(self.folder/'progress.json', dict(self.beat, step=275))
        self.assertIsNone(g.cancel(job,'11',self.task,'rev',self.beat))
        self.assertEqual(self.scontrol.call_count, 1)

    def test_ambiguous_registry_and_damaged_numerical_result_block_retraining(self):
        self.reg['jobs'].append(dict(self.reg['jobs'][0], id='99'))
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            self.poll()
        self.reg['jobs'].pop()
        (p.folder(self.root, self.tasks[0])/'audit.json').unlink()
        with self.assertRaisesRegex(ValueError, 'numerical failure'):
            self.poll()
        self.sbatch.assert_not_called()
