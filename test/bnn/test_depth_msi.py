"""Managed Slurm handoffs, variable array lengths, missing keys and read-only snapshots."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.bnn.depth_tuning import design as d, schedule as s, status, pipeline, selection
from experiments.bnn.depth_tuning.protocol import write,read,ident,pilots,folder,FILES
from .test_depth_selection import synthetic, sequence

SITE=dict(concurrency=40,pilot_minutes=35,cpu_minutes=150,account='example',
          gpu_partition='gpu',cpu_partition='cpu',gpu_mem_gb=64,cpu_mem_gb=80,gpu_cpus=6,
          cpu_cpus=4,gpu_type='a100',available_gb=120,group_gb=500,available_files=100000,
          max_submitted=5000,max_array=100001,gpu_max_minutes=1440)


def budget():
    rows=[dict(p=c['p'],hidden=c['hidden'],made=c['made'],peak_gpu_mb=22000,
               steady_p90_s=.12,probes=4,checkpoint_bytes=10000000,gpu='A100',
               diag_s=1.,score_s=.2) for c in [t['config'] for t in pilots()]]
    return s.budget(SITE,dict(rows=rows,ok=True,max_fit_bytes=340000,total_mb=40960))


class Hosted(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.enterContext(patch.object(s,'ROOT',self.root))

    def test_all_bands_array_dependencies_and_budget(self):
        rc=budget()
        self.assertGreater(rc['max_plan_gpu_hours'],rc['s1_gpu_hours'])
        self.assertEqual(len(rc['cost']),7)
        plans,_=sequence()
        for stage,p in plans.items():
            groups=s.partitions(p,range(len(p['tasks'])))
            self.assertEqual(sum(map(len,groups.values())),p['counts']['unique'])
            for (band,end),group in groups.items():
                self.assertGreater(s.estimate(rc['cost'],band,end),0)
                job=s.spec('worker',stage,1,SITE,'test','afterok:17',group,band)
                job.update(id='18')
                view=(f"JobName={job['name']} Account=example Partition=gpu "
                      f"Dependency=afterok:17(unfulfilled) ArrayJobId=18 ArrayTaskId={job['array']}")
                s.check_held(job,view)
                with self.assertRaises(RuntimeError):
                    s.check_held(job,view.replace(':17',':19'))
        self.assertEqual(s.ranges([0,1,3,6,4,5]),'0-1,3-6')

    def test_zero_extensions_lock_then_confirm(self):
        def inactive(t):
            return dict(synthetic(t),probes=[])
        plans,_=sequence(inactive)
        rev='abc'
        root=self.root
        def seal(root,stage,p,rev):
            result=[inactive(t) for t in p['tasks']]
            write(root/'seals'/(stage+'.json'),dict(rows=ident(result),plan=ident(p),revision=rev))
            return result
        for stage in d.STAGES[:3]:
            p=plans[stage]
            write(root/'plans'/(stage+'.json'),p)
            if stage!='s2b':
                write(root/'rows'/(stage+'.json'),seal(root,stage,p,rev))
        with patch.object(pipeline,'verify_stage',side_effect=seal),patch.object(pipeline,'prepare') as prep,\
             patch.object(s,'launch') as handoff:
            s.advance(dict(revision=rev),SITE,'s2b',plans['s2b'],'18')
            prep.assert_called_once_with(root,'confirm')
            self.assertEqual(handoff.call_args.args[2]['stage'],'confirm')
            self.assertEqual(read(root/'decisions/frozen.json'),plans['confirm']['frozen'])
            self.assertEqual(read(root/'rows/ext4.json')+read(root/'rows/ext8.json'),[])

    def test_monitor_numerics_and_gaps(self):
        p=selection.plan('s1',[])
        p.update(tasks=p['tasks'][:4])
        root=self.root
        write(root/'plans/s1.json',p)
        rev='abc'
        j=dict(id='17',role='worker',stage='s1',indices=list(range(4)),name='abc',dependency='')
        m=dict(revision=rev,jobs=[j])
        row=dict(id='17',name='abc',task='[0-3%4]',state='PENDING',reason='Resources')
        q=[dict(row,task='1',state='RUNNING'),dict(row,task='3',state='TIMEOUT')]
        t=p['tasks'][0]
        write(folder(root,t)/'done.json',dict(task=t,revision=rev,steps=114,numeric_failure='gradient',
                                              files={f:'' for f in FILES}))
        for _ in range(2):
            msg,st=status.snapshot(root,m,q,[row],[])
            self.assertEqual((st['numerical'],st['infrastructure'],st['verified']),(1,1,1))
            self.assertIn('等资源',msg)
            self.assertIn('运行',msg)
            self.assertFalse(st['remote_complete'])
        self.assertFalse((root/'jobs.json').exists())
        with patch.object(s,'valid',side_effect=lambda root,item,revision:item['r'] in (0,1)):
            self.assertEqual(s.restart_point(root,rev),('s1',[2,3]))

    def test_submission_idempotence(self):
        reg=dict(jobs=[])
        job=s.spec('pilot','pilot',0,SITE,'abc')
        with patch.object(s.subprocess,'check_output',return_value='77\n') as sbatch:
            self.assertEqual(s.accept(reg,job),s.accept(reg,job))
            sbatch.assert_called_once()
            self.assertEqual(read(self.root/'jobs.json')['jobs'][0]['id'],'77')
