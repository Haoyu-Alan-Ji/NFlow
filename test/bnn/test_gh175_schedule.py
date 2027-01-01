"""Simulate the GH175 MSI registration, recovery and verified compact handoff."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments.bnn.gh175 import RUN, design as d, guard, schedule as s, status
from experiments.bnn.gh175.protocol import folder, read, sha, write


SITE = dict(account='team', cpu_partition='msismall', worker_cpus=6, worker_mem_gb=16,
            cpu_cpus=6, cpu_mem_gb=64, pilot_minutes=150, cpu_minutes=600, cpu_max_minutes=5760,
            account_cpus=17000, account_mem_gb=80000, max_array=100000, max_submitted=5000,
            available_gb=100, available_files=500000, group_gb=1200, group_files=2000000)


def pilot():
    def observation(t):
        prefix = t['group']=='prefix'
        return dict(t['config'], device='cpu', peak_rss_mb=5000, cpu_threads=6,
                    mkl_cbwr='AVX2', group=t['group'], steps=t['endpoint'], updates=t['updates'],
                    probes=s.probe_count(t['config'],t['group'],True), steady_p90_s=1.,
                    train_s=12., diag_s=3., fit_wall_s=25., score_s=.5, fit_bytes=28000000,
                    replay_s=0. if prefix else 2., replay_bytes=0 if prefix else 600000)
    return dict(ok=True,revision='test',job='101',rows=list(map(observation,d.pilots())),
                prefix_rows=list(map(observation,d.prefixes(True))))


class GH175Controller(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))/RUN
        self.root.mkdir()
        for mod in (s, s.slurm, guard):
            self.enterContext(patch.object(mod, 'ROOT', self.root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.tasks = d.tasks()
        self.reg = dict(run_id=RUN, revision='test', jobs=[])
        write(self.root/'manifest.json', dict(tasks=self.tasks,prefixes=d.prefixes()))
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
        self.assertEqual(fake.call_count,11)
        self.assertEqual(self.releases,['101','103'])
        return self.reg['jobs']

    def test_budget_measures_all_configurations(self):
        budget = s.budget(SITE,pilot())
        self.assertEqual(budget['updates'],331250)
        self.assertEqual(budget['counts'],dict(prefix=125,X=175))
        self.assertEqual([budget['cost'][k]['updates'] for k in d.NEW], [1625]*7)
        self.assertEqual([r['probes'] for r in pilot()['rows']], [8]*7)
        self.assertEqual([budget['cost'][k]['updates'] for k in d.PREFIXES], [375]*5)
        self.assertEqual([r['probes'] for r in pilot()['prefix_rows']], [6]*5)
        for key,bad in [('replay_s',1.),('updates',0),('steps',12),('probes',5)]:
            rec=pilot()
            rec['prefix_rows'][0][key]=bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.budget(SITE,rec)
        self.assertEqual(sum(budget['hours_by_band'].values()),budget['fit_hours'])
        self.assertAlmostEqual(budget['core_hours'],6*(budget['fit_hours']+budget['replay_hours']))
        self.assertAlmostEqual(budget['replay_hours'],175*2/3600)
        for key,bad in [('device','cuda'),('peak_gpu_mb',1),('mkl_cbwr','AUTO'),('peak_rss_mb',16000),
                        ('cpu_threads',1),('gate','EX'),('activation','G'),('replay_s',0),('updates',6),
                        ('probes',9),('group','C'),('name','A2')]:
            rec=pilot()
            rec['rows'][2][key]=bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.budget(SITE,rec)
        for key in ('max_array','max_submitted','account_cpus','account_mem_gb','group_gb'):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                s.budget(dict(SITE,**{key:10}),pilot())
        for t in (self.tasks[1], d.historical()[0], d.pilots()[0]):
            with self.assertRaises(ValueError):
                s.shard_plan([t]+self.tasks[1:],'test',1)

    def test_fit_freeze_replay_barriers(self):
        jobs=self.launch()
        self.assertEqual([j['stage'] for j in jobs],['pilot','pilot','data','prefix','prefix-check','X',
                         'fit-check','selection','replay','replay-check','final'])
        self.assertEqual([j['dependency'] for j in jobs[3:]],['afterok:'+str(i) for i in
                         (103,103,105,105,107,108,108,110)])
        self.assertEqual([j['array'] for j in jobs if j['array']],['0-124','0-174','0-174'])
        for j in jobs:
            self.assertTrue(j['name'].startswith('nfgh175test-'))
            self.assertIn('--partition=msismall',j['command'])
            self.assertFalse(any('--gres' in v for v in j['command']))
            self.assertIn('gh175',j['command'][-6])
            if j['role'] in ('pilot','worker','replay'):
                self.assertIn('--cpus-per-task=6',j['command'])
                self.assertIn('--mem=16G',j['command'])
        plan=read(self.root/'plans/1.json')
        self.assertEqual(plan['prefix'],[[i] for i in range(125)])
        self.assertEqual(plan['X'],[[i] for i in range(175)])
        self.assertEqual(plan['replay'],plan['X'])
        with patch.object(s.slurm,'query',return_value=([{}],[],[])), self.assertRaises(RuntimeError):
            s.submit(self.reg,SITE,'recover',self.tasks)
        with patch.object(s.slurm,'ROOT',self.root.parent), self.assertRaises(ValueError):
            s.accept(self.reg,jobs[0])

    def test_sparse_retry_and_worker_heartbeat(self):
        jobs=self.launch()
        plan=read(self.root/'plans/1.json')
        with patch.dict(os.environ,SLURM_JOB_ID='107'):
            slots=[7,23,24]
            r=s.retry(self.reg,SITE,'X',slots,1)
            self.assertEqual(s.retry(self.reg,SITE,'X',slots,1),r)
            self.assertEqual(r['array'],'7,23-24')
            self.assertEqual(r['command'][-1],jobs[5]['command'][-1])
            self.assertGreater(r['minutes'],jobs[5]['minutes'])
            self.assertEqual(self.releases,['101','103','112'])
            for ids,n in [([175],1),([2,2],1),([23],1),([24],3)]:
                with self.subTest(ids=ids),self.assertRaises(ValueError):
                    s.retry(self.reg,SITE,'X',ids,n)
            with self.assertRaises(ValueError):
                s.retry(self.reg,SITE,'replay',[1],1)
        row=dict(id=r['id'],name=r['name'],task='[7,23-24]',state='COMPLETED',reason='')
        with patch.object(s.slurm,'query',return_value=([],[row],[])):
            self.assertEqual(set(s.slurm.completed(dict(jobs=[r]))),{('112',str(i)) for i in slots})
        _,copies=guard.allocations(self.reg,plan,'fit-check')
        self.assertEqual(copies['X',7],['106','112'])
        self.assertEqual(len(copies),175)
        t=self.tasks[7]
        write(folder(self.root,t)/'progress.json',dict(array='112',array_task='7',step=225,
                                                      updated='today',peak_rss_mb=2345))
        out,state=status.snapshot(self.root,self.reg,[dict(row,state='RUNNING',task='7')],
                                  [dict(row,id='106',task='7',name=jobs[5]['name'],state='TIMEOUT')],[])
        self.assertIn('225/2000',out)
        self.assertEqual(state['infrastructure'],0)
        self.assertEqual(state['pilot_count'],7)
        self.assertEqual(state['verified'],0)

    def test_recovery_previous_allocations_and_numeric_outcomes(self):
        self.launch()
        a,b = self.tasks[3],self.tasks[50]
        write(folder(self.root,self.tasks[2])/'done.json',dict(numeric_failure='nonfinite'))
        with (patch.object(s,'valid',side_effect=lambda root,t,rev:t!=a),
              patch.object(s,'replay_valid',side_effect=lambda root,t,rev:t!=b)):
            plan=s.shard_plan(self.tasks,'test',2)
        self.assertEqual(plan['X'],[[3]])
        self.assertEqual(sum(len(plan[k]) for k in d.GROUPS),1)
        self.assertEqual(plan['replay'],[[3],[50]])
        states={('106','3'):'NODE_FAIL',('109','3'):'CANCELLED',('109','50'):'TIMEOUT'}
        s.verify_recovery(self.reg,states,plan)
        for state in ('RUNNING','PENDING','COMPLETED','FAILED'):
            with self.assertRaises(RuntimeError):
                s.verify_recovery(self.reg,{**states,('106','3'):state},plan)
        with patch.object(s,'valid',return_value=False),self.assertRaises(RuntimeError):
            s.shard_plan(self.tasks,'test',2)

    def test_sparse_prefix_and_endpoint_recovery(self):
        self.launch()
        prefix=d.prefixes()[4]
        x=self.tasks[4]
        with (patch.object(s,'valid',side_effect=lambda root,t,rev:t not in (prefix,x)),
              patch.object(s,'replay_valid',return_value=True)):
            plan=s.shard_plan(self.tasks,'test',2)
        self.assertEqual(plan,{'X':[[4]],'prefix':[[4]],'replay':[[4]]})
        states={('104','4'):'PREEMPTED',('106','4'):'CANCELLED',('109','4'):'CANCELLED'}
        s.verify_recovery(self.reg,states,plan)
        for state in ('RUNNING','PENDING','COMPLETED','FAILED'):
            with self.assertRaises(RuntimeError):
                s.verify_recovery(self.reg,{**states,('104','4'):state},plan)
        g=guard.Guard(self.tasks,self.reg,SITE,'prefix-check')
        self.assertEqual(g.jobs['prefix',4],prefix)
        self.assertEqual(guard.Guard(self.tasks,self.reg,SITE,'fit-check').jobs['X',4],x)

    def test_guard_only_retries_confirmed_interruption(self):
        jobs=self.launch()
        for stage,group,jid in [('prefix-check','prefix','104'),('fit-check','X','106'),
                                ('replay-check','replay','109')]:
            g=guard.Guard(self.tasks,self.reg,SITE,stage)
            _,copies=guard.allocations(self.reg,g.plan,stage)
            key=(group,1)
            g.done=set(copies)-{key}
            token=(jid,'1')
            for state in ('PENDING','RUNNING'):
                for _ in range(3):
                    self.assertFalse(g.assess(copies,{token:dict(state=state,used='45:00:00')},{token:'TIMEOUT'}))
            self.assertFalse(g.assess(copies,{},{}))
            self.assertFalse(g.assess(copies,{},{token:'TIMEOUT'}))
            self.assertEqual(g.assess(copies,{},{token:'TIMEOUT'}),{(group,1):[1]})
            self.assertFalse(g.assess(copies,{},{token:'FAILED'}))
            self.assertEqual(g.status['exhausted'],1)
            with patch.object(guard,'replay_valid' if group=='replay' else 'valid',return_value=True):
                self.assertFalse(g.assess(copies,{},{token:'TIMEOUT'}))
            self.assertEqual(len(g.done),len(copies))
        with patch.dict(os.environ,SLURM_JOB_ID='110'):
            replay=s.retry(self.reg,SITE,'replay',[174],1)
            self.assertEqual(replay['role'],'replay')
        row=dict(id='109',name=jobs[8]['name'],task='174',state='RUNNING')
        jobs,copies=guard.allocations(self.reg,g.plan,'replay-check')
        with patch.object(guard,'query',return_value=([row],[dict(row,state='TIMEOUT')],[])):
            active,terminal=guard.snapshot(jobs)
            self.assertIn(('109','174'),active)
            self.assertFalse(terminal)
        self.assertEqual(copies['replay',174],['109','112'])

    def test_only_complete_batch_can_be_collected(self):
        self.launch()
        choices=self.root/'decisions/choices.json.gz'
        write(choices,dict(example=1))
        frozen=self.root/'decisions/frozen.json'
        common=dict(revision='test',groups=60,decisions=60,candidates=300,history_decisions=25,
                    new_decisions=35)
        write(frozen,dict(common,choices_sha256=sha(choices)))
        compact=self.root/'compact'
        for k in status.REQUIRED:
            write(compact/k,dict(proof=k))
        write(self.root/'prior.json',dict(prior_selection_sha='prior',old_selection_sha='old',single_selection_sha='single'))
        doc=dict(common,fits=175,history_fits=125,prefixes=125,run_id=RUN,recomputed=True,
                 files={k:sha(compact/k) for k in status.REQUIRED},
                 frozen_sha=sha(frozen),selection_sha=sha(choices),prior_selection_sha='prior',old_selection_sha='old',single_selection_sha='single')
        write(self.root/'complete.json',doc)
        with patch.object(status,'valid',return_value=True),patch.object(status,'replay_valid',return_value=True):
            out,state=status.snapshot(self.root,self.reg,[],[],[],True)
        self.assertTrue(state['remote_complete'])
        self.assertIn('NFLOW_BUNDLE:',out)
        self.assertEqual(state['verified'],175)
        self.assertEqual(state['prefixes'],125)
        self.assertEqual(state['decisions'],60)
        self.assertEqual(state['counts']['replay'],175)
        self.assertEqual(state['new_decisions'],35)
        with zipfile.ZipFile(io.BytesIO(status.package(self.root,'test',True))) as z:
            self.assertEqual(set(z.namelist()),status.REQUIRED|{'complete.json'})
        with self.assertRaises(ValueError):
            status.check_files(status.REQUIRED|{'xi.npz'})
        for field in ('fits','groups','decisions','candidates','history_fits','history_decisions',
                      'selection_sha','frozen_sha','prior_selection_sha','old_selection_sha','prefixes','single_selection_sha','new_decisions'):
            write(self.root/'complete.json',dict(doc,**{field:0}))
            with self.subTest(field=field),self.assertRaises(ValueError):
                status.package(self.root,'test',False)
