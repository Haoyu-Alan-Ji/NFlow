"""CPU Slurm resources, receipt checks, isolated staging and dependency behavior."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.bnn.u_init import design, pipeline, protocol as p, schedule as s


class CpuSchedule(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for obj, key, value in ((s,'CPU',True),(s,'ROOT',self.root),(p,'CPU',True)):
            ctx=patch.object(obj,key,value)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.site=dict(account='example',cpu_partition='msismall',cpu_cpus=4,cpu_mem_gb=80,
                       cpu_minutes=240,worker_cpus=4,worker_mem_gb=15,pilot_slots=6,pilot_minutes=75,
                       concurrency=1600,max_submitted=5000,max_array=100001,account_cpus=17000,
                       account_mem_gb=80000,available_gb=140,available_files=620000,
                       group_gb=1600,group_files=3000000)

    def test_cpu_arrays(self):
        self.assertEqual(p.source_plan()['device'],'cpu')
        for stage,count in [('dev1',225),('dev2',50),('dev3',200),('confirm',1600)]:
            job=s.spec('worker',stage,1,self.site,'example','afterok:1',range(count),minutes=80)
            self.assertEqual(job['array'],f'0-{count-1}%{count}')
            args=job['command']
            for flag in ('--partition=msismall','--cpus-per-task=4','--mem=15G'):
                self.assertIn(flag,args)
            self.assertNotIn('--gres',' '.join(args))
        job=s.spec('pilot','pilot',0,self.site,'rev')
        self.assertIn('--cpus-per-task=24',job['command'])
        self.assertIn('--mem=90G',job['command'])
        dep=s.spec('handoff','pilot',0,self.site,'rev','afterok:123')
        self.assertIn('--dependency=afterok:123',dep['command'])
        self.assertIn('--kill-on-invalid-dep=yes',dep['command'])

    def test_cpu_pilot(self):
        with (patch.object(os,'sched_getaffinity',return_value=set(range(24)),create=True),
              patch.dict(os.environ,SLURM_CPUS_PER_TASK='24'),
              patch.object(pipeline.subprocess,'run') as execute):
            pipeline.cpu_trials(self.site)
        self.assertEqual(sorted(int(a.args[0][-1]) for a in execute.call_args_list),list(range(19)))
        for a in execute.call_args_list:
            self.assertEqual(len(a.args[0][2].split(',')),4)
            self.assertEqual(a.kwargs['env']['SLURM_CPUS_PER_TASK'],'4')
        rows=[dict({k:t['config'][k] for k in ('p','hidden','made','u','schedule')},
                   gpu='CPU',peak_gpu_mb=0,device='cpu',cpu_threads=4,mkl_cbwr='AVX2',
                   peak_rss_mb=6000,steady_p90_s=2.,checkpoint_bytes=1000,max_grad_error=1e-6,
                   diag_s=10.,probes=6,score_s=3.) for t in design.pilots()]
        receipt=dict(rows=rows,ok=True,max_fit_bytes=5500000)
        cost=s.budget(self.site,receipt)
        self.assertEqual(sum(cost['counts'].values()),2075)
        self.assertEqual(cost['core_hours'],4*cost['fit_hours'])
        rows[0]['cpu_threads']=8
        with self.assertRaises(ValueError):
            s.budget(self.site,receipt)

    def test_cpu_walltime_floors(self):
        for band,minutes in [('osc-2000',720),('high2-2000',2160),('high3-2000',2160)]:
            job=s.spec('worker','confirm',2,self.site,'example','afterok:1',[87],band,313)
            self.assertIn('--time='+str(minutes),job['command'])
            self.assertEqual(job['minutes'],minutes)
        self.assertEqual(s.spec('advance','dev1',2,self.site,'r')['minutes'],180)
        self.assertEqual(s.spec('finish','final',2,self.site,'r')['minutes'],480)
        self.assertEqual(s.spec('worker','confirm',2,self.site,'r','',[1],'osc-2000',900)['minutes'],900)
        self.site['cpu_max_minutes']=1000
        self.assertEqual(s.spec('worker','confirm',2,self.site,'r','',[1],'high2-2000',313)['minutes'],1000)
        with patch.object(s,'CPU',False):
            self.assertEqual(s.spec('advance','dev1',1,self.site,'r')['minutes'],60)

    def test_pending_cpu_only(self):
        from experiments.bnn.u_init.cpu_walltime import GUARD,MINUTES
        import runpy
        from unittest.mock import Mock
        script=self.root/'guard.py'
        script.write_text(GUARD,encoding='utf8')
        extend=runpy.run_path(str(script))['extend']
        root=self.root/'owner'/'NFlow'/'msi_bnn'/'run'
        job=dict(id='123',name='nfc11d9211-worker-dev2-2-osc-2000',partition='msismall',
                 account='team',role='worker',band='osc-2000',stage='dev2')
        row=(f"JobId=123 ArrayJobId=123 JobName={job['name']} WorkDir={root/'src'} Partition=msismall "
             "Account=team UserId=owner(11) JobState=PENDING TimeLimit=05:13:00")
        active=row.replace('PENDING','RUNNING')
        for value,calls in [(row,3),(active,1),(row+'\n'+active,1),(row.replace('05:13:00','1-12:00:00'),1)]:
            cli=Mock(side_effect=[value,'',row.replace('05:13:00','12:00:00')])
            with patch.dict(extend.__globals__,call=cli,log=Mock()):
                extend(root,job,MINUTES)
            self.assertEqual(cli.call_count,calls)
            if calls==3:
                self.assertEqual(cli.call_args_list[1].args,('scontrol','update','JobId=123','TimeLimit=720'))
        for wrong in (row.replace('owner(11)','another(22)'),row.replace('msismall','msigpu')):
            with patch.dict(extend.__globals__,call=Mock(return_value=wrong)),self.assertRaises(ValueError):
                extend(root,job,MINUTES)

    def test_handoff_waits_for_pilot_but_not_itself(self):
        reg=dict(jobs=[dict(id='100',name='P',role='pilot'),
                       dict(id='101',role='handoff',dependency='afterok:100')])
        done=dict(id='100',name='P',state='COMPLETED')
        p.write(self.root/'pilot/accepted.json',dict(ok=True))
        with (patch.dict(os.environ,SLURM_JOB_ID='101'), patch.object(s.time,'sleep'),
              patch.object(s,'query',side_effect=[([],[],[]),([],[done],[])]) as query):
            self.assertEqual(s.before_submission(reg,'handoff'),([],[done]))
            self.assertEqual(query.call_count,2)
            self.assertEqual(query.call_args.args[0],['100'])
            reg['jobs'][1]['dependency']='afterok:109'
            with self.assertRaises(RuntimeError):
                s.before_submission(reg,'handoff')
