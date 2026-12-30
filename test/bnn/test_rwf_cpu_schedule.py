"""Simulate Slurm accounting, held CPU arrays and replacement slots without a cluster."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.bnn.rwf_gating import CPU_RUN, design as d, pipeline, schedule as s
from experiments.bnn.rwf_gating.protocol import read, write


SITE = dict(account='team', cpu_partition='msismall', worker_cpus=6, worker_mem_gb=16,
            cpu_cpus=6, cpu_mem_gb=64, pilot_minutes=150, cpu_minutes=600, cpu_max_minutes=5760,
            account_cpus=17000, account_mem_gb=80000, max_array=100000, max_submitted=5000,
            available_gb=146, available_files=620000, group_gb=1600, group_files=4000000)


def pilot():
    return dict(ok=True, revision='test', job='101', rows=[
        dict(t['config'], device='cpu', gpu='CPU', peak_gpu_mb=0, peak_rss_mb=5000, cpu_threads=6,
             mkl_cbwr='AVX2', probes=13, steady_p90_s=1., train_s=12., diag_s=3., fit_wall_s=25.,
             score_s=.5, fit_bytes=28000000, replay_s=2. if t['config']['p']==200 else 0.,
             replay_bytes=600000) for t in d.pilots()])


class CpuController(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))/CPU_RUN
        self.root.mkdir()
        self.enterContext(patch.multiple(s, CPU=True, CHUNK=s.CPU_CHUNK, ROOT=self.root, RUN=CPU_RUN))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.tasks = d.tasks()
        self.reg = dict(run_id=CPU_RUN, revision='test', jobs=[])
        self.releases = []

    def held(self, args):
        jid = args[-1]
        # A job must be registered on disk before release, even for sparse retries.
        jobs = read(self.root/'jobs.json')['jobs']
        job = next(j for j in jobs if j['id']==jid)
        if 'release' in args:
            self.releases.append(jid)
            return ''
        result = (f"JobName={job['name']} Partition=msismall Account=team JobId={jid} "
                  f"Dependency={job['dependency'] or '(null)'} Reason=JobHeldUser")
        if job['indices']:
            result += f" ArrayJobId={jid} ArrayTaskId={job['array']}"
        return result

    def launch(self):
        fake = self.enterContext(patch.object(s.subprocess, 'check_output',
                                             side_effect=[str(i) for i in range(101, 114)]))
        self.enterContext(patch.object(s, 'call', side_effect=self.held))
        write(self.root/'pilot/receipt.json', pilot())
        s.submit_pilot(self.reg, SITE)
        row = dict(id='101', name=self.reg['jobs'][0]['name'], task='', state='COMPLETED')
        with (patch.object(s, 'query', return_value=([], [row], [])),
              patch.dict(os.environ, SLURM_JOB_ID='102')):
            s.submit(self.reg, SITE, 'handoff', self.tasks)
            s.submit(self.reg, SITE, 'submit', self.tasks)
        self.assertEqual(fake.call_count, 10)
        self.assertEqual(self.releases, ['101', '103'])
        return self.reg['jobs']

    def test_cpu_budget_and_pilot_identity(self):
        budget = s.budget(SITE, pilot())
        self.assertAlmostEqual(budget['core_hours'], 6*(budget['fit_hours']+budget['replay_hours']))
        self.assertNotIn('gpu_hours', budget)
        for key, bad in [('gpu','A100'), ('device','cuda'), ('peak_gpu_mb',1), ('mkl_cbwr','AUTO'),
                         ('peak_rss_mb',16000), ('cpu_threads',1), ('gate','EX'), ('replay_s',0)]:
            rec = pilot()
            rec['rows'][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.budget(SITE, rec)
        for key in ('max_array','max_submitted','account_cpus','account_mem_gb'):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                s.budget(dict(SITE, **{key: 1000}), pilot())

    def test_cpu_dependencies_and_allocation(self):
        jobs = self.launch()
        self.assertEqual([j['role'] for j in jobs], ['pilot','handoff','prepare','worker','worker',
                                                     'worker','guard','freeze','replay','finish'])
        self.assertEqual([j['dependency'] for j in jobs[3:7]], ['afterok:103']*4)
        self.assertEqual([j['dependency'] for j in jobs[7:]],
                         ['afterok:107','afterok:108','afterok:108,afterany:109'])
        self.assertEqual([j['array'] for j in jobs if j['array']], ['0-1299','0-399','0-699','0-259'])
        self.assertEqual([j['minutes'] for j in jobs[3:7]], [720,1440,1440,5700])
        for j in jobs:
            self.assertIn('--partition=msismall', j['command'])
            self.assertFalse(any('--gres' in v for v in j['command']))
            if j['role'] in ('pilot','worker','replay'):
                self.assertIn('--cpus-per-task=6', j['command'])
                self.assertIn('--mem=16G', j['command'])
        plan = read(self.root/'plans/1.json')
        self.assertEqual([slot for k in s.COUNTS for slot in plan[k]], [[i] for i in range(2400)])
        self.assertEqual([i for chunk in plan['replay'] for i in chunk], list(range(1300)))

    def test_sparse_replacement_and_accounting(self):
        jobs = self.launch()
        with patch.dict(os.environ, SLURM_JOB_ID='107'):
            slots = [1299, 83, 84]
            r = s.retry(self.reg, SITE, 'osc', slots, 1, exclude=['cn17'])
            self.assertEqual(s.retry(self.reg, SITE, 'osc', slots, 1, exclude=['cn17']), r)
            self.assertEqual(r['indices'], [83,84,1299])
            self.assertEqual(r['array'], '83-84,1299')
            self.assertIn('--exclude=cn17', r['command'])
            self.assertEqual(r['command'][-1], jobs[3]['command'][-1])
            self.assertGreater(r['minutes'], jobs[3]['minutes'])
            self.assertEqual(self.releases, ['101','103','111'])
            for ids, n in [([1300],1), ([2,2],1), ([83],1), ([84],3)]:
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    s.retry(self.reg, SITE, 'osc', ids, n)
        row = dict(id=r['id'], name=r['name'], task='[83-84,1299]', state='COMPLETED')
        with patch.object(s, 'query', return_value=([], [row], [])):
            states = s.completed(dict(jobs=[r]))
            self.assertEqual(set(states), {('111',str(i)) for i in slots})
        with (patch.object(sys, 'argv', ['script','worker','osc','1',r['command'][-1]]),
              patch.dict(os.environ, SLURM_ARRAY_JOB_ID=r['id'], SLURM_ARRAY_TASK_ID='1299'),
              patch.object(pipeline, 'fit_one') as train):
            s.execute(dict(revision='test'), self.tasks, 'worker')
            train.assert_called_once_with(self.root, self.tasks[1299], dict(revision='test'))
            os.environ['SLURM_ARRAY_TASK_ID'] = '0'
            with self.assertRaisesRegex(ValueError, 'Wrong array slot'):
                s.execute(dict(revision='test'), self.tasks, 'worker')
