"""Exercise Slurm dependencies, original-key recovery and end-to-end receipt checks offline."""
import base64
import csv
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from experiments.bnn.multistart550 import monitor,protocol as p,schedule,status
from experiments.bnn.multistart550.protocol import read,write,sha

SITE=dict(cpu_partition='msismall',gpu_partition='msigpu',gpu_type='a100',
          cpu_mem_gb=40,gpu_mem_gb=48,cpu_cpus=4,gpu_cpus=6,cpu_minutes=90,
          concurrency=40,pilot_minutes=25,account='unittest',gpu_max_minutes=1440,
          max_submitted=5000,max_array=100001,available_gb=140,group_gb=1000,available_files=200000)


class TestMSI(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)/p.RUN
        self.root.mkdir()

    def test_budget_and_controller(self):
        pilot=dict(ok=True,gpu='NVIDIA A100',peak_mb=20000,total_mb=40960,max_fit_bytes=2000000,
            runs=[dict(t,steady_p90_s=t['p']/6000,wall_s=30,diag_s=4,score_s=1,
                       peak_gpu_mb=10000) for t in p.tasks(True)])
        rc=schedule.budget(SITE,pilot)
        self.assertGreater(rc['by_p']['4000']['minutes'],rc['by_p']['200']['minutes'])
        with self.assertRaises(RuntimeError):
            schedule.budget(SITE,dict(pilot,peak_mb=40960))
        with patch.object(schedule,'ROOT',self.root):
            job=schedule.spec('finish',1,SITE,'rev',dependency='afterany:21:22:23:24')
            controller='JobName='+job['name']+' Partition=msismall Account=unittest Dependency='
            schedule.check_held(dict(job,id='25'),controller+'afterany:21(unfulfilled),afterany:22,afterany:23,afterany:24')
            with self.assertRaises(RuntimeError):
                schedule.check_held(dict(job,id='25'),controller+'afterany:21:22:24')

    def test_job_tree_and_repair(self):
        for idx in [list(range(550)),[8,9,402,521],[]]:
            reg=dict(jobs=[],batch=dict(attempt=1,indices=idx,keys=len(idx),minutes={str(d):30 for d in p.DIMS}))
            def submit(command,**kwargs):
                return str(100+len(reg['jobs']))
            def control(command):
                if 'release' in command:
                    return ''
                job=next(x for x in reg['jobs'] if x['id']==command[-1])
                fields='JobName={name} Partition={partition} Account={account} Dependency={dependency} '.format(**job)
                if job['array']:
                    fields+='ArrayTaskId={array} ArrayJobId={id}'.format(**job)
                return fields+' JobHeldUser'
            with patch.object(schedule,'ROOT',self.root),patch.object(schedule,'call',side_effect=control),\
                    patch.object(schedule.subprocess,'check_output',side_effect=submit) as sb:
                for _ in range(2):
                    schedule.handoff(reg,SITE,dict(revision='a'*64))
                jobs=reg['jobs']
                self.assertEqual(len(jobs),sb.call_count)
                self.assertEqual(idx,[i for j in jobs for i in j['indices']])
                self.assertTrue(all(j['dependency']=='afterok:100' for j in jobs[1:-1]))
                self.assertEqual(jobs[-1]['dependency'],'afterany:'+':'.join(j['id'] for j in jobs[1:-1] or jobs[:1]))
                self.assertTrue(reg['batch']['released'])

    def test_numerical_failure_not_requeued(self):
        t=p.tasks()[0]
        folder=self.root/'fits'/p.key(t)
        files={}
        for name in p.EVIDENCE:
            write(folder/name,{})
            files[name]=sha(folder/name)
        ds=dict(data_hash='test',split_hash='split')
        write(self.root/'datasets.json',{p.data_key(t):ds})
        write(folder/'done.json',dict(t,**ds,revision='v',steps=23,files=files,
              numeric_failure='nonfinite_elbo',finished='2026-12-26'))
        self.assertEqual(p.missing(self.root,'v'),list(range(1,550)))
        info=status.collect(self.root,'v',{1:('7','异常')})
        self.assertEqual((info['verified'],info['numerical'],info['infrastructure']),(1,1,1))
        write(folder/'b.npz',dict(corrupted=True))
        self.assertIn(0,p.missing(self.root,'v'))

    def test_status_never_submits(self):
        jobs=[dict(id='104',name='a',stage='worker',p=4000,indices=[500,501])]
        rec=dict(id='104',name='a',state='PENDING',task='[500-501%2]',reason='Dependency')
        history=[dict(rec,task='500',state='RUNNING')]
        with patch.object(schedule,'accept',side_effect=AssertionError):
            text,rc=status.snapshot(self.root,dict(jobs=jobs,revision='rev'),[rec],history,[])
        self.assertEqual(rc,0)
        for token in ('0/550','Dependency','等上游2','104','high_p4000_r0_w1'):
            self.assertIn(token,text)

    def test_package_receipt_and_notes(self):
        root=self.root
        compact=root/'compact'
        write(root/'selection.json',[])
        write(root/'datasets.json',{str(i):dict(data_hash=str(i)) for i in range(80)})
        write(root/'prepared.json',dict(datasets=sha(root/'datasets.json')))
        for f in status.REQUIRED:
            write(compact/f,{})
        write(compact/'summary.json',dict(pilot=False,runs=550,best5=110,best_of_k=3410))
        for name in ('runs','best5','best_of_k','selection'):
            with (compact/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
                w=csv.writer(f)
                w.writerow(['scenario','method','d','r','subset'])
                for t in p.tasks():
                    row=[t[k] for k in ('scenario','method','d','r')]
                    if name=='runs' or (name=='best5' and not t['r']):
                        w.writerow(row+[''])
                    elif name in ('best_of_k','selection') and not t['r']:
                        for k in range(1,6):
                            for subset in combinations(range(5),k):
                                w.writerow(row+[' '.join(map(str,subset))])
        (root/'selection.csv').write_bytes((compact/'selection.csv').read_bytes())
        write(root/'complete.json',dict(run_id=p.RUN,revision='v',fits=550,finished='2026-12-26',
            recomputed=True,selection_sha=sha(root/'selection.json'),files={f.name:sha(f) for f in compact.iterdir()}))
        payload=base64.b64encode(status.package(root,'v'))
        (root/'codex').mkdir()
        for name in ('STATE','ONGOING','REPORT'):
            (root/'codex'/(name+'.md')).write_text('Manual note\n',encoding='utf8')
        with patch.multiple(monitor,WORK=root,RESULT=root/'local',LOCAL=root/'cache'):
            for _ in range(2):
                doc=monitor.incoming(payload,'v')
                self.assertTrue(monitor.update_notes(doc))
            note=root/'codex/REPORT.md'
            text=note.read_text(encoding='utf8')
            self.assertEqual(text.count('## '),1)
            self.assertTrue(text.startswith('Manual note'))
            note.write_text(text.replace('同数据','改过'),encoding='utf8')
            self.assertFalse(monitor.update_notes(doc))
            self.assertIn('改过',note.read_text(encoding='utf8'))
            with self.assertRaises(ValueError):
                monitor.incoming(payload,'wrongrevision')
        write(compact/'runs.csv',dict(broken=True))
        with self.assertRaises(ValueError):
            status.package(root,'v')
