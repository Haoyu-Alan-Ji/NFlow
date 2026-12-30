"""Exercise the held Slurm chain and compact transport without network access."""
from contextlib import redirect_stdout
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.bnn.rwf_gating import RUN, design as d, monitor as m, schedule as s, status
from experiments.bnn.rwf_gating.protocol import encode, ident, read, sha, write
from experiments.bnn.u_init.selection import choose


SITE = dict(account='team', gpu_type='a100', gpu_partition='msigpu', cpu_partition='msismall',
            gpu_cpus=6, gpu_mem_gb=32, gpu_max_minutes=1440, pilot_minutes=100,
            cpu_cpus=6, cpu_mem_gb=64, cpu_minutes=600, concurrency=40,
            max_array=1000, max_submitted=5000, available_gb=146, available_files=620000,
            group_gb=1600, group_files=4000000)


def pilot():
    rows = [dict(t['config'], gpu='NVIDIA A100', peak_gpu_mb=999, probes=13, steady_p90_s=.1,
                 train_s=2., diag_s=3., fit_wall_s=10., score_s=.5, fit_bytes=28000000,
                 replay_s=1. if t['config']['p']==200 else 0., replay_bytes=600000)
            for t in d.pilots()]
    return dict(ok=True, rows=rows, total_mb=40960, revision='test', job='101')


class Controller(unittest.TestCase):
    def setUp(self):
        # These fixtures cover the original A100 allocation even in a CPU test session.
        self.enterContext(patch.object(s, 'CPU', False))
        self.enterContext(patch.object(s, 'CHUNK', dict(osc=3, high2=3, high3=3, replay=20)))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))/RUN
        self.root.mkdir()
        self.enterContext(patch.object(s, 'ROOT', self.root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.tasks = d.tasks()

    def test_measured_budget_and_quota(self):
        cost = s.budget(SITE, pilot())
        self.assertGreater(cost['gpu_hours'], 2400*200/3600)
        self.assertAlmostEqual(cost['replay_hours'], 1300/3600)
        self.assertGreater(cost['reserve_gb'], 28e6*2400/1e9)
        for key in ('group_gb', 'group_files', 'available_gb', 'max_submitted', 'max_array'):
            with self.assertRaises(RuntimeError):
                s.budget(dict(SITE, **{key: 5}), pilot())
        for key, bad in [('gpu', 'CPU'), ('peak_gpu_mb', 40200), ('rwf', 'R4'), ('replay_s',0)]:
            rec = pilot()
            rec['rows'][0][key] = bad
            with self.assertRaises(ValueError):
                s.budget(SITE, rec)

    def test_all_dependencies_checked_before_release(self):
        reg = dict(run_id=RUN, revision='test', jobs=[])
        write(self.root/'pilot/receipt.json', pilot())
        releases = []
        def fake_call(args):
            jid = args[-1]
            if 'release' in args:
                releases.append(jid)
                return ''
            j = next(item for item in reg['jobs'] if item['id']==jid)
            text = (f"JobName={j['name']} Partition={j['partition']} Account=team JobId={jid} "
                    f"Dependency={j['dependency'] or '(null)'} Reason=JobHeldUser")
            if j['indices']:
                text += f" ArrayJobId={jid} ArrayTaskId={j['array']}"
            return text
        def complete(ids):
            self.assertEqual(ids, ['101'])
            return [], [dict(id='101', name=reg['jobs'][0]['name'], task='', state='COMPLETED')], []
        with (patch.object(s.subprocess, 'check_output', side_effect=[str(i) for i in range(101,110)]) as mock,
              patch.object(s, 'call', side_effect=fake_call), patch.object(s, 'query', side_effect=complete),
              patch.dict(os.environ, SLURM_JOB_ID='102')):
            s.submit_pilot(reg, SITE)
            s.submit_pilot(reg, SITE)
            s.submit(reg, SITE, 'handoff', self.tasks)
            s.submit(reg, SITE, 'submit', self.tasks)
            self.assertEqual(mock.call_count, 9)
            self.assertEqual(releases, ['101','103'])
        jobs = reg['jobs']
        self.assertEqual([r['role'] for r in jobs], ['pilot','handoff','prepare','worker','worker',
                                                      'worker','freeze','replay','finish'])
        self.assertEqual(jobs[6]['dependency'], 'afterany:104:105:106')
        self.assertEqual(jobs[7]['dependency'], 'afterok:107')
        self.assertEqual(jobs[8]['dependency'], 'afterok:107,afterany:108')
        for j in jobs:
            self.assertEqual('--gres=gpu:a100:1' in j['command'], j['role'] in s.GPU)
            self.assertEqual('--hold' in j['command'], j['role'] in ('pilot','prepare'))
            self.assertEqual('--kill-on-invalid-dep=yes' in j['command'], bool(j['dependency']))
        plan = read(self.root/'plans/1.json')
        self.assertEqual(ident(plan), reg['batch']['digest'])
        self.assertEqual([len(plan[k]) for k in s.CHUNK], [434,134,234,65])
        self.assertEqual([i for k in s.COUNTS for a in plan[k] for i in a], list(range(2400)))
        self.assertEqual([i for a in plan['replay'] for i in a], list(range(1300)))

    def test_recovery_after_accounting_only(self):
        job = dict(id='400', name='unit', role='worker', indices=[0,1])
        reg = dict(jobs=[job])
        item = dict(id='400', name='unit', task='0', state='COMPLETED')
        failed = dict(item, task='1', state='TIMEOUT')
        for result in [([failed],[item,failed],[]), ([],[item],[]), ([],[item,failed],['error'])]:
            with patch.object(s, 'query', return_value=result), self.assertRaises(RuntimeError):
                s.completed(reg)
        with patch.object(s, 'query', return_value=([],[item,failed],[])):
            self.assertEqual(s.completed(reg)['400','1'], 'TIMEOUT')
        bad = self.tasks[125]
        with (patch.object(s,'valid',side_effect=lambda root,t,rev:t!=bad),
              patch.object(s,'replay_valid',side_effect=lambda root,t,rev:t!=self.tasks[4])):
            plan = s.shard_plan(self.tasks, 'revision', 2)
            self.assertEqual(plan, dict(osc=[[125]], high2=[], high3=[], replay=[[4,125]]))
            write(s.folder(self.root,bad)/'done.json',dict(numeric_failure='nonfinite'))
            with self.assertRaisesRegex(RuntimeError, 'Numerical outcome'):
                s.shard_plan(self.tasks, 'revision', 2)

    def test_partial_status_with_repair(self):
        job = dict(id='401', name='worker', stage='osc', role='worker', attempt=1,
                   indices=[0,1], dependency='afterok:103', minutes=35)
        reg = dict(jobs=[job], revision='test')
        write(self.root/'manifest.json', dict(tasks=self.tasks))
        write(self.root/'plans/1.json', dict(osc=[[0,1],[2,3]]))
        write(s.folder(self.root,self.tasks[0])/'progress.json',
              dict(updated='today', array='401', step=230, elapsed_s=11., peak_gpu_mb=100.))
        pending = dict(id='401', name='worker', state='PENDING', task='[0-1%2]', reason='Priority')
        queue = [dict(pending, state='RUNNING', task='0', reason=''), dict(pending,task='1')]
        with patch.object(status, 'valid', return_value=False):
            out, state = status.snapshot(self.root,reg,queue,[pending],[],True)
        self.assertIn('230/2000',out)
        self.assertIn('等资源1',out)
        self.assertIn('运行1',out)
        self.assertNotIn('NFLOW_BUNDLE:',out)
        self.assertEqual(state['infrastructure'],0)
        self.assertFalse(state['remote_complete'])
        with patch.object(s, 'query', return_value=(queue,[pending],[])):
            s.verify_jobs(reg)
        self.assertEqual(read(self.root/'verified.json')['jobs'][0]['id'],'401')
        for record in [dict(pending,name='someone_else'),dict(pending,reason='JobHeldUser')]:
            with patch.object(s,'query',return_value=([record],[],[])),self.assertRaises((ValueError,RuntimeError)):
                s.verify_jobs(reg)

    def test_interrupted_response_reconciles_before_resuming(self):
        reg = dict(jobs=[], revision='test')
        pilot = s.spec('pilot','pilot',0,SITE,'test')
        with patch.object(s.subprocess, 'check_output', side_effect=TimeoutError), self.assertRaises(TimeoutError):
            s.accept(reg,pilot)
        self.assertEqual(read(self.root/'jobs.json')['pending'],pilot)
        with patch.object(s.subprocess,'check_output') as submit:
            with patch.object(s, 'query', return_value=([],[],[])),self.assertRaises(RuntimeError):
                s.accept(reg,pilot)
            with patch.object(s,'query',return_value=([dict(id='101')],[],[])):
                self.assertEqual(s.accept(reg,pilot)['id'],'101')
                self.assertEqual(s.accept(reg,pilot)['id'],'101')
            submit.assert_not_called()
        self.assertIsNone(read(self.root/'jobs.json')['pending'])


def csvbytes(rows, fields):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore',lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


class Transfer(unittest.TestCase):
    def test_all_masks_roundtrip_and_protection(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = home/RUN
        self.enterContext(patch.multiple(m, WORK=home, LOCAL=home/'data', RESULT=home/'results'))
        out=root/'compact'
        out.mkdir(parents=True)
        files={name:b'fixture\n' for name in status.REQUIRED}
        files['trajectory.csv.gz']=bytes(range(256))*1500
        fields=['cohort','scenario','config_id','data_seed']
        records=[]
        for i,t in enumerate(d.tasks()):
            bad=i<10
            records.append(dict(t,steps=5 if bad else 2000,numeric_failure='nan' if bad else '',
                                mse_a=None if bad else (.1 if t['r'] in (2,5) else .9)))
        files['runs.csv']=csvbytes(records,fields+['r','run_seed','mse_a','steps','numeric_failure'])
        subset=csvbytes(choose(records),fields+['r','mask','k','mse_a'])
        files['subset_choices.csv.gz']=gzip.compress(subset,compresslevel=1)
        chosen=(dict(c,mode='first5' if c['mask']==31 else 'best10')
                for c in choose(records) if c['mask'] in (31,1023))
        files['winners.csv']=csvbytes(chosen,fields+['r','mask','mode'])
        configs=[dict(scenario=c['scenario'],config_id=c['id']) for c in d.configs()]
        files['overview.csv']=csvbytes(configs,fields[1:3])
        for name,col,sizes in [('policy.csv','mode',dict(single=100,first5=10,best10=10,enum5=2520)),
                               ('k_summary.csv','k',{k:10*math.comb(10,k) for k in range(1,11)})]:
            rows=(dict(c,**{col:k},planned_n=n,success_n=0,corrected_n=0) for c in configs for k,n in sizes.items())
            files[name]=csvbytes(rows,fields[1:3]+[col,'planned_n','success_n','corrected_n'])
        common=dict(groups=240,subsets=245520,run_id=RUN,revision='fixture')
        files['summary.json']=encode(dict(common,runs=2400,numeric_failures=10))
        for k,v in files.items():
            (out/k).write_bytes(v)
        choices=root/'decisions/choices.json.gz'
        choices.parent.mkdir()
        choices.write_bytes(b'opaque')
        frozen=root/'decisions/frozen.json'
        write(frozen,dict(common,choices_sha256=sha(choices)))
        doc=dict(common,fits=2400,finished='2026-12-31',recomputed=True,
                 files={k:sha(out/k) for k in files},selection_sha=sha(choices),frozen_sha=sha(frozen))
        write(root/'complete.json',doc)
        state=dict(run_id=RUN,revision='fixture',scheduler_ok=True,remote_complete=True)
        write(m.LOCAL/'source.json',dict(revision='fixture'))
        with tempfile.TemporaryFile(dir=root) as archive:
            status.package(root,'fixture',True,archive)
            with redirect_stdout(io.StringIO()) as message:
                print('NFLOW_STATUS:'+json.dumps(state))
                status.export(archive)
            raw=message.getvalue().encode('ascii')
            self.assertGreater(len(raw.splitlines()),3)
            self.assertLessEqual(max(map(len,raw.splitlines())),262144)
        for key in ('STATE','REPORT','ONGOING'):
            (home/'codex').mkdir(exist_ok=True)
            (home/'codex'/(key+'.md')).write_text('Manual notes\n',encoding='utf8')
        with redirect_stdout(io.StringIO()):
            self.assertEqual(m.receive(io.BytesIO(raw),0),0)
        self.assertEqual(read(m.LOCAL/'received.json'),doc)
        self.assertEqual((m.RESULT/'trajectory.csv.gz').read_bytes(),files['trajectory.csv.gz'])
        self.assertTrue(m.update_notes(doc))
        first=(home/'codex/REPORT.md').read_bytes()
        self.assertTrue(m.update_notes(doc))
        self.assertEqual((home/'codex/REPORT.md').read_bytes(),first)
        files['subset_choices.csv.gz']=gzip.compress(subset.replace(b',2,63,6,0.1',b',5,63,6,0.1',1),compresslevel=1)
        with self.assertRaisesRegex(ValueError,'A 最小误差'):
            m.verify_choices(files)
        choices.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'锁定'):
            status.package(root,'fixture',True)
        for name in ('../outside.csv','xi.npz','data.tar','complete.json'):
            with self.assertRaises(ValueError):
                status.check_files(status.REQUIRED|{name})
