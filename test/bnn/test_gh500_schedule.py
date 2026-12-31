"""Simulate the 500-fit MSI registration, recovery and verified compact handoff."""
from collections import Counter
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments.bnn.gh500 import RUN, design as d, guard, schedule as s, status
from experiments.bnn.gh500.protocol import folder, read, sha, write


SITE = dict(account='team', cpu_partition='msismall', worker_cpus=6, worker_mem_gb=16,
            cpu_cpus=6, cpu_mem_gb=64, pilot_minutes=150, cpu_minutes=600, cpu_max_minutes=5760,
            account_cpus=17000, account_mem_gb=80000, max_array=100000, max_submitted=5000,
            available_gb=100, available_files=500000, group_gb=1200, group_files=2000000)


def pilot():
    return dict(ok=True, revision='test', job='101', rows=[
        dict(t['config'], device='cpu', peak_rss_mb=5000, cpu_threads=6,
             mkl_cbwr='AVX2', probes=13, steady_p90_s=1., train_s=12., diag_s=3., fit_wall_s=25.,
             score_s=.5, fit_bytes=28000000, replay_s=2., replay_bytes=600000) for t in d.pilots()])


class GHController(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))/RUN
        self.root.mkdir()
        for mod in (s, s.slurm, guard, guard.watchdog):
            self.enterContext(patch.object(mod, 'ROOT', self.root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.tasks = d.tasks()
        self.reg = dict(run_id=RUN, revision='test', jobs=[])
        write(self.root/'manifest.json', dict(tasks=self.tasks))
        self.releases = []

    def held(self, args):
        jid = args[-1]
        job = next(j for j in read(self.root/'jobs.json')['jobs'] if j['id']==jid)
        if 'release' in args:
            self.releases.append(jid)
            return ''
        result = (f"JobName={job['name']} Partition=msismall Account=team JobId={jid} "
                  f"Dependency={job['dependency'] or '(null)'} Reason=JobHeldUser")
        if job['indices']:
            result += f" ArrayJobId={jid} ArrayTaskId={job['array']}"
        return result

    def launch(self):
        fake = self.enterContext(patch.object(s.slurm.subprocess, 'check_output',
                                             side_effect=[str(i) for i in range(101, 125)]))
        self.enterContext(patch.object(s.slurm, 'call', side_effect=self.held))
        write(self.root/'pilot/receipt.json', pilot())
        s.submit_pilot(self.reg, SITE)
        s.submit_pilot(self.reg, SITE)
        row = dict(id='101', name=self.reg['jobs'][0]['name'], task='', state='COMPLETED')
        with (patch.object(s.slurm,'query',return_value=([], [row], [])),
              patch.dict(os.environ, SLURM_JOB_ID='102')):
            s.submit(self.reg, SITE, 'handoff', self.tasks)
            s.submit(self.reg, SITE, 'submit', self.tasks)
        self.assertEqual(fake.call_count,17)
        self.assertEqual(self.releases,['101','103'])
        return self.reg['jobs']

    def test_pilot_budget_and_manifest(self):
        budget = s.budget(SITE,pilot())
        self.assertAlmostEqual(budget['core_hours'],6*(budget['fit_hours']+budget['replay_hours']))
        self.assertAlmostEqual(budget['replay_hours'],500*2/3600)
        self.assertEqual(budget['counts'],dict.fromkeys(d.RECIPES,50))
        self.assertGreater(budget['reserve_gb'],500*28000000/1e9)
        for key,bad in [('device','cuda'),('peak_gpu_mb',1),('mkl_cbwr','AUTO'),('peak_rss_mb',16000),
                        ('cpu_threads',1),('gate','EX'),('activation','CELU'),('replay_s',0)]:
            rec=pilot()
            rec['rows'][0][key]=bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.budget(SITE,rec)
        for key in ('max_array','max_submitted','account_cpus','account_mem_gb','group_gb'):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                s.budget(dict(SITE,**{key:10}),pilot())
        with self.assertRaises(ValueError):
            s.shard_plan([self.tasks[0]]+self.tasks[:-1],'test',1)
        with self.assertRaises(ValueError):
            s.shard_plan([dict(self.tasks[0],gate='GX')]+self.tasks[1:],'test',1)

        with self.assertRaises(ValueError):
            s.shard_plan([d.historical(d.prior_tasks()[0])]+self.tasks[1:],'test',1)
        self.assertGreater(budget['cost']['H2']['fit_s'],budget['cost']['H1']['fit_s'])
        self.assertGreater(budget['cost']['H1']['fit_s'],budget['cost']['L3']['fit_s'])
        rec=pilot()
        next(r for r in rec['rows'] if r['recipe']=='D2')['peak_rss_mb']=16500
        with self.assertRaises(ValueError):
            s.budget(SITE,rec)

    def test_allocations_and_selection_barrier(self):
        jobs=self.launch()
        self.assertEqual([j['role'] for j in jobs],['pilot','handoff','prepare']+['worker']*10+
                         ['guard','freeze','replay','finish'])
        self.assertEqual([j['dependency'] for j in jobs[3:14]],['afterok:103']*11)
        self.assertEqual([j['dependency'] for j in jobs[14:]],
                         ['afterok:114','afterok:115','afterok:115,afterany:116'])
        self.assertEqual([j['array'] for j in jobs if j['array']],['0-49']*10+['0-99'])
        self.assertEqual([j['minutes'] for j in jobs[3:14]],[720]*10+[5700])
        for j in jobs:
            self.assertTrue(j['name'].startswith('nfghtest-'))
            self.assertIn('--partition=msismall',j['command'])
            self.assertFalse(any('--gres' in v for v in j['command']))
            self.assertIn('gh500',j['command'][-6])
            if j['role'] in ('pilot','worker','replay'):
                self.assertIn('--cpus-per-task=6',j['command'])
                self.assertIn('--mem=16G',j['command'])
        plan=read(self.root/'plans/1.json')
        for k in d.RECIPES:
            ids=[i for (i,) in plan[k]]
            self.assertEqual(ids,[i for i,t in enumerate(self.tasks) if t['recipe']==k])
            self.assertEqual(Counter(self.tasks[i]['activation'] for i in ids),dict.fromkeys('SG',25))
        self.assertEqual([i for slot in plan['replay'] for i in slot],list(range(500)))
        with patch.object(s.slurm,'query',return_value=([{}],[],[])), self.assertRaises(RuntimeError):
            s.submit(self.reg,SITE,'recover',self.tasks)
        with patch.object(s.slurm,'ROOT',self.root.parent), self.assertRaises(ValueError):
            s.accept(self.reg,jobs[0])

    def test_sparse_retry_and_heartbeat(self):
        jobs=self.launch()
        plan=read(self.root/'plans/1.json')
        with patch.dict(os.environ,SLURM_JOB_ID='114'):
            slots=[49,23,24]
            r=s.retry(self.reg,SITE,'L3',slots,1,exclude=['cn17'])
            self.assertEqual(s.retry(self.reg,SITE,'L3',slots,1,exclude=['cn17']),r)
            self.assertEqual(r['array'],'23-24,49')
            self.assertIn('--exclude=cn17',r['command'])
            self.assertEqual(r['command'][-1],jobs[5]['command'][-1])
            self.assertGreater(r['minutes'],jobs[5]['minutes'])
            self.assertEqual(self.releases,['101','103','118'])
            for ids,n in [([50],1),([2,2],1),([23],1),([24],3)]:
                with self.subTest(ids=ids),self.assertRaises(ValueError):
                    s.retry(self.reg,SITE,'L3',ids,n)
        row=dict(id=r['id'],name=r['name'],task='[23-24,49]',state='COMPLETED',reason='')
        with patch.object(s.slurm,'query',return_value=([],[row],[])):
            self.assertEqual(set(s.slurm.completed(dict(jobs=[r]))),{('118',str(i)) for i in slots})
        _,copies=guard.allocations(self.reg,plan)
        self.assertEqual(copies['L3',49],['106','118'])
        self.assertEqual(len(copies),500)
        t=self.tasks[plan['L3'][49][0]]
        write(folder(self.root,t)/'progress.json',dict(array='118',array_task='49',step=375,
                                                      updated='today',peak_rss_mb=2345))
        out,state=status.snapshot(self.root,self.reg,[dict(row,state='RUNNING',task='49')],
                                  [dict(row,id='106',name=jobs[5]['name'],state='CANCELLED')],[])
        self.assertIn('375/2000',out)
        self.assertIn(t['name']+' '+t['gate'],out)
        self.assertEqual(state['infrastructure'],0)
        self.assertEqual(state['pilot_count'],20)
        self.assertNotIn('高频',out)

    def test_recovery_only_schedules_infrastructure_gaps(self):
        a,b = self.tasks[3],self.tasks[50]
        write(folder(self.root,self.tasks[2])/'done.json',dict(numeric_failure='nonfinite'))
        with (patch.object(s,'valid',side_effect=lambda root,t,rev:t!=a),
              patch.object(s,'replay_valid',side_effect=lambda root,t,rev:t!=b)):
            plan=s.shard_plan(self.tasks,'test',2)
        self.assertEqual(plan[a['recipe']],[[3]])
        self.assertEqual(sum(len(plan[k]) for k in d.RECIPES),1)
        self.assertEqual(plan['replay'],[[3,50]])
        with patch.object(s,'valid',return_value=False),self.assertRaises(RuntimeError):
            s.shard_plan(self.tasks,'test',2)

    def test_guard_terminal_and_slow_tail(self):
        self.launch()
        g=guard.Guard(self.tasks,self.reg,SITE)
        jobs,copies=guard.allocations(self.reg,g.plan)
        g.done=set(copies)-{('L1',1)}
        g.times['L1']=[3600]*100
        tok=('104','1')
        with patch.object(guard.watchdog,'cancel',return_value='node7') as cancel:
            for _ in range(3):
                g.assess(jobs,copies,{tok:dict(state='PENDING')},set())
            cancel.assert_not_called()
            for _ in range(3):
                g.assess(jobs,copies,{tok:dict(state='RUNNING',used='0:52:00')},set())
            cancel.assert_called_once()
            self.assertEqual(g.status['cancelled'],1)
            self.assertFalse(g.assess(jobs,copies,{},set()))
            self.assertFalse(g.assess(jobs,copies,{},{tok}))
            self.assertEqual(g.assess(jobs,copies,{},{tok}),{('L1',1):[1]})
            t=g.jobs['L1',1]
            write(folder(self.root,t)/'done.json',dict(numeric_failure='nonfinite'))
            with patch.object(guard,'valid',return_value=True):
                self.assertFalse(g.assess(jobs,copies,{},{tok}))
            self.assertEqual(len(g.done),500)
            self.assertEqual(len(g.times['L1']),100)
        with patch.object(guard.watchdog,'ROOT',self.root.parent),self.assertRaises(ValueError):
            guard.Guard(self.tasks,self.reg,SITE)

    def test_only_complete_batch_can_be_collected(self):
        self.launch()
        choices=self.root/'decisions/choices.json.gz'
        write(choices,dict(example=1))
        frozen=self.root/'decisions/frozen.json'
        common=dict(revision='test',groups=100,decisions=100,history_groups=20,history_decisions=20)
        write(frozen,dict(common,choices_sha256=sha(choices)))
        compact=self.root/'compact'
        for k in status.REQUIRED:
            write(compact/k,dict(proof=k))
        write(self.root/'prior.json',dict(selection_sha='prior'))
        doc=dict(common,fits=600,groups=120,decisions=120,new_fits=500,new_groups=100,new_decisions=100,
                 history_fits=100,run_id=RUN,recomputed=True,files={k:sha(compact/k) for k in status.REQUIRED},
                 frozen_sha=sha(frozen),selection_sha=sha(choices),prior_selection_sha='prior')
        write(self.root/'complete.json',doc)
        with patch.object(status,'valid',return_value=True),patch.object(status,'replay_valid',return_value=True):
            out,state=status.snapshot(self.root,self.reg,[],[],[],True)
        self.assertTrue(state['remote_complete'])
        self.assertIn('NFLOW_BUNDLE:',out)
        self.assertEqual(state['verified'],500)
        self.assertEqual(state['decisions'],100)
        self.assertEqual(state['counts']['replay'],500)
        self.assertEqual(state['activations'],dict.fromkeys('SG',250))
        with zipfile.ZipFile(io.BytesIO(status.package(self.root,'test',True))) as z:
            self.assertEqual(set(z.namelist()),status.REQUIRED|{'complete.json'})
        with self.assertRaises(ValueError):
            status.check_files(status.REQUIRED|{'xi.npz'})
        for field in ('fits','groups','decisions','new_fits','new_groups','history_groups','history_fits',
                      'new_decisions','history_decisions','selection_sha','frozen_sha','prior_selection_sha'):
            write(self.root/'complete.json',dict(doc,**{field:0}))
            with self.subTest(field=field),self.assertRaises(ValueError):
                status.package(self.root,'test',False)
