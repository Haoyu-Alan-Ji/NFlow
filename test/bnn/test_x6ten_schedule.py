"""Simulate the X6Ten MSI registration, recovery and verified compact handoff."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments.bnn.x6ten import RUN, design as d, guard, schedule as s, status
from experiments.bnn.x6ten.protocol import folder, read, sha, write


SITE = dict(account='team', cpu_partition='msismall', worker_cpus=6, worker_mem_gb=16, high_mem_gb=32,
            cpu_cpus=6, cpu_mem_gb=64, pilot_minutes=150, cpu_minutes=600, cpu_max_minutes=5760,
            account_cpus=17000, account_mem_gb=80000, max_array=100000, max_submitted=5000,
            available_gb=100, available_files=500000, group_gb=1200, group_files=2000000)


def pilot():
    def observation(t):
        return dict(t['config'], device='cpu', peak_rss_mb=5000, cpu_threads=6,
                    mkl_cbwr='AVX2', group=t['group'], steps=t['endpoint'], updates=t['updates'],
                    probes=len(d.checkpoints(t['config'],True)), steady_p90_s=1.,
                    train_s=12., diag_s=3., fit_wall_s=25., score_s=.5, fit_bytes=28000000,
                    replay_s=2., replay_bytes=600000)
    return dict(ok=True,revision='test',job='101',rows=list(map(observation,d.pilots())))


class X6TenController(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))/RUN
        self.root.mkdir()
        for mod in (s, s.slurm, guard):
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
        self.assertEqual(fake.call_count,12)
        self.assertEqual(self.releases,['101','103'])
        return self.reg['jobs']

    def test_budget_measures_all_configurations(self):
        budget = s.budget(SITE,pilot())
        self.assertEqual(budget['updates'],350000)
        self.assertEqual(budget['counts'],dict(W1=25,W2=50,W3=50,P1000=50))
        self.assertEqual([budget['cost'][k]['updates'] for k in d.ALL], [2000]*4)
        self.assertEqual(len(set(r['probes'] for r in pilot()['rows'])),1)
        rec=pilot()
        rec['rows'][3]['peak_rss_mb']=20000
        self.assertEqual(s.budget(SITE,rec)['cost']['P1000']['memory_gb'],32)
        rec['rows'][3]['peak_rss_mb']=35000
        with self.assertRaises(ValueError):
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
        self.assertEqual([j['stage'] for j in jobs],['pilot','pilot','data','W1','W2','W3','P1000',
                         'fit-check','selection','replay','replay-check','final'])
        self.assertEqual([j['dependency'] for j in jobs[3:]],['afterok:'+str(i) for i in
                         (103,103,103,103,103,108,109,109,111)])
        self.assertEqual([j['array'] for j in jobs if j['array']],['0-24','0-49','0-49','0-49','0-174'])
        self.assertEqual([j['minutes'] for j in jobs if j['role']=='worker'],[720,720,720,1440])
        for j in jobs:
            self.assertTrue(j['name'].startswith('nfx6tentest-'))
            self.assertIn('--partition=msismall',j['command'])
            self.assertFalse(any('--gres' in v for v in j['command']))
            self.assertIn('x6ten',j['command'][-6])
            if j['role'] in ('pilot','worker','replay'):
                self.assertIn('--cpus-per-task=6',j['command'])
                mem=32 if j['stage'] in ('P1000','pilot','replay') else 16
                self.assertIn(f'--mem={mem}G',j['command'])
        plan=read(self.root/'plans/1.json')
        for k in d.ALL:
            self.assertEqual(plan[k],[[i] for i,t in enumerate(self.tasks) if t['name']==k])
        self.assertEqual(plan['replay'],[[i] for i in range(175)])
        with patch.object(s.slurm,'query',return_value=([{}],[],[])), self.assertRaises(RuntimeError):
            s.submit(self.reg,SITE,'recover',self.tasks)
        with patch.object(s.slurm,'ROOT',self.root.parent), self.assertRaises(ValueError):
            s.accept(self.reg,jobs[0])

    def test_sparse_retry_and_worker_heartbeat(self):
        jobs=self.launch()
        plan=read(self.root/'plans/1.json')
        with patch.dict(os.environ,SLURM_JOB_ID='108'):
            slots=[7,23,24]
            r=s.retry(self.reg,SITE,'W1',slots,1)
            self.assertEqual(s.retry(self.reg,SITE,'W1',slots,1),r)
            self.assertEqual(r['array'],'7,23-24')
            self.assertEqual(r['command'][-1],jobs[3]['command'][-1])
            self.assertGreater(r['minutes'],jobs[3]['minutes'])
            self.assertEqual(self.releases,['101','103','113'])
            for ids,n in [([175],1),([2,2],1),([23],1),([24],3)]:
                with self.subTest(ids=ids),self.assertRaises(ValueError):
                    s.retry(self.reg,SITE,'W1',ids,n)
            with self.assertRaises(ValueError):
                s.retry(self.reg,SITE,'replay',[1],1)
        row=dict(id=r['id'],name=r['name'],task='[7,23-24]',state='COMPLETED',reason='')
        with patch.object(s.slurm,'query',return_value=([],[row],[])):
            self.assertEqual(set(s.slurm.completed(dict(jobs=[r]))),{('113',str(i)) for i in slots})
        _,copies=guard.allocations(self.reg,plan,'fit-check')
        self.assertEqual(copies['W1',7],['104','113'])
        self.assertEqual(len(copies),175)
        t=self.tasks[7]
        write(folder(self.root,t)/'progress.json',dict(array='113',array_task='7',step=225,
                                                      updated='today',peak_rss_mb=2345))
        out,state=status.snapshot(self.root,self.reg,[dict(row,state='RUNNING',task='7')],
                                  [dict(row,id='104',task='7',name=jobs[3]['name'],state='TIMEOUT')],[])
        self.assertIn('225/2000',out)
        self.assertEqual(state['infrastructure'],0)
        self.assertEqual(state['pilot_count'],4)
        self.assertEqual(state['verified'],0)

    def test_recovery_previous_allocations_and_numeric_outcomes(self):
        self.launch()
        a,b = self.tasks[3],self.tasks[50]
        write(folder(self.root,self.tasks[2])/'done.json',dict(numeric_failure='nonfinite'))
        with (patch.object(s,'valid',side_effect=lambda root,t,rev:t!=a),
              patch.object(s,'replay_valid',side_effect=lambda root,t,rev:t!=b)):
            plan=s.shard_plan(self.tasks,'test',2)
        self.assertEqual(plan['W1'],[[3]])
        self.assertEqual(sum(len(plan[k]) for k in d.ALL),1)
        self.assertEqual(plan['replay'],[[3],[50]])
        states={('104','3'):'NODE_FAIL',('110','3'):'CANCELLED',('110','50'):'TIMEOUT'}
        s.verify_recovery(self.reg,states,plan)
        for state in ('RUNNING','PENDING','COMPLETED','FAILED'):
            with self.assertRaises(RuntimeError):
                s.verify_recovery(self.reg,{**states,('104','3'):state},plan)
        with patch.object(s,'valid',return_value=False),self.assertRaises(RuntimeError):
            s.shard_plan(self.tasks,'test',2)

    def test_sparse_scenario_recovery(self):
        self.launch()
        w1,w3,high=self.tasks[4],self.tasks[79],self.tasks[129]
        with (patch.object(s,'valid',side_effect=lambda root,t,rev:t not in (w1,w3,high)),
              patch.object(s,'replay_valid',return_value=True)):
            plan=s.shard_plan(self.tasks,'test',2)
        self.assertEqual(plan,{'W1':[[4]],'W2':[],'W3':[[79]],'P1000':[[129]],'replay':[[4],[79],[129]]})
        states={('104','4'):'PREEMPTED',('106','4'):'NODE_FAIL',('107','4'):'TIMEOUT',
                ('110','4'):'CANCELLED',('110','79'):'CANCELLED',('110','129'):'CANCELLED'}
        s.verify_recovery(self.reg,states,plan)
        for state in ('RUNNING','PENDING','COMPLETED','FAILED'):
            with self.assertRaises(RuntimeError):
                s.verify_recovery(self.reg,{**states,('107','4'):state},plan)
        jobs=guard.Guard(self.tasks,self.reg,SITE,'fit-check').jobs
        self.assertEqual((jobs['W1',4],jobs['W3',4],jobs['P1000',4]),(w1,w3,high))

    def test_guard_only_retries_confirmed_interruption(self):
        jobs=self.launch()
        for stage,group,jid in [('fit-check','W1','104'),('fit-check','W3','106'),
                                ('fit-check','P1000','107'), ('replay-check','replay','110')]:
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
        with patch.dict(os.environ,SLURM_JOB_ID='111'):
            replay=s.retry(self.reg,SITE,'replay',[174],1)
            self.assertEqual(replay['role'],'replay')
        row=dict(id='110',name=jobs[9]['name'],task='174',state='RUNNING')
        jobs,copies=guard.allocations(self.reg,g.plan,'replay-check')
        with patch.object(guard,'query',return_value=([row],[dict(row,state='TIMEOUT')],[])):
            active,terminal=guard.snapshot(jobs)
            self.assertIn(('110','174'),active)
            self.assertFalse(terminal)
        self.assertEqual(copies['replay',174],['110','113'])

    def test_only_complete_batch_can_be_collected(self):
        self.launch()
        choices=self.root/'decisions/choices.json.gz'
        write(choices,dict(example=1))
        subsets=choices.with_name('subsets.json.gz')
        write(subsets,dict(example=2))
        frozen=self.root/'decisions/frozen.json'
        common=dict(revision='test',groups=20,decisions=100,candidates=200,history_decisions=5,
                    new_decisions=95,subsets=5040,subset_decisions=10080)
        write(frozen,dict(common,choices_sha256=sha(choices),subsets_sha256=sha(subsets)))
        compact=self.root/'compact'
        for k in status.REQUIRED:
            write(compact/k,dict(proof=k))
        write(self.root/'prior.json',dict(prior_selection_sha='prior'))
        doc=dict(common,fits=175,history_fits=25,run_id=RUN,recomputed=True,
                 files={k:sha(compact/k) for k in status.REQUIRED},
                 frozen_sha=sha(frozen),selection_sha=sha(choices),subsets_sha=sha(subsets),prior_selection_sha='prior')
        write(self.root/'complete.json',doc)
        with patch.object(status,'valid',return_value=True),patch.object(status,'replay_valid',return_value=True):
            out,state=status.snapshot(self.root,self.reg,[],[],[],True)
        self.assertTrue(state['remote_complete'])
        self.assertIn('NFLOW_BUNDLE:',out)
        self.assertEqual(state['verified'],175)
        self.assertEqual(state['subsets'],5040)
        self.assertEqual(state['decisions'],100)
        self.assertEqual(state['counts']['replay'],175)
        self.assertEqual(state['new_decisions'],95)
        with zipfile.ZipFile(io.BytesIO(status.package(self.root,'test',True))) as z:
            self.assertEqual(set(z.namelist()),status.REQUIRED|{'complete.json'})
        with self.assertRaises(ValueError):
            status.check_files(status.REQUIRED|{'xi.npz'})
        for field in ('fits','groups','decisions','candidates','history_fits','history_decisions',
                      'selection_sha','frozen_sha','prior_selection_sha','subsets_sha','subsets','subset_decisions','new_decisions'):
            write(self.root/'complete.json',dict(doc,**{field:0}))
            with self.subTest(field=field),self.assertRaises(ValueError):
                status.package(self.root,'test',False)
