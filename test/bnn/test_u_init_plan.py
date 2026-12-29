"""Exercise all stages, ties, leakage, missing groups, immutable A locks and array handoffs."""
from pathlib import Path
import gzip
import tempfile
import unittest
from unittest.mock import patch

from experiments.bnn.u_init import design as d, protocol as p, pipeline, schedule, selection, status


def example(t):
    c=t['config']
    q={'U0':.8,'U4c':.56,'U3':.68,'U7':.97,'U6':.95}.get(c['u'],.2)
    q+=dict(L0=.1,L2=.05,L4=.04).get(c['schedule'],0)
    return dict(t,steps=2000,numeric_failure='',mse_a=1-q+t['r']/50,q_a=q-t['r']/50,
                a_sd=.01,a_r2=0.,r2=999*t['r'],success=t['r']==2,tp=t['r'])


class Plan(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def test_stages_subsets_and_locks(self):
        rows=[]
        for stage,count in zip(d.STAGES,(225,50,200,1600,0),strict=True):
            plan=selection.plan(stage,rows)
            alt=[dict(r,r2=-1e9,success=False,tp=0) for r in rows]
            self.assertEqual(plan,selection.plan(stage,alt))
            self.assertEqual(len(plan['tasks']),count)
            rows.extend(example(t) for t in plan['tasks'])
        self.assertEqual(len(set(map(d.key,rows))),2075)
        a=plan['decisions']
        self.assertEqual((a['u4'],a['u_star'],a['l_star']),('U4c','U3','L2'))
        self.assertEqual([c['alpha'] for c in a['confirmation'] if c['u'] in ('U6','U7')],[.1,.1])
        # Confirmation A never selects the global recipe, even when reversed.
        self.assertEqual(plan,selection.plan('final',[dict(r,q_a=-r['q_a'],mse_a=r['r'])
                                                    if r['cohort']=='confirm' else r for r in rows]))
        choices=pipeline.lock_choices(self.root,rows)
        self.assertEqual(len(choices),163775)
        self.assertEqual(sum(r['k']==5 and r['cohort']=='confirm' for r in choices),252*160)
        self.assertTrue(all(r['r']==(r['mask']&-r['mask']).bit_length()-1 for r in choices))
        self.assertEqual(sum(1 for _ in gzip.open(self.root/'decisions/selection.csv.gz')),163776)
        with self.assertRaises(ValueError):
            selection.plan('final',rows[:-1])
        with self.assertRaises(ValueError):
            selection.plan('final',rows+[rows[1]])

    def test_tie_weak_missing_and_freeze(self):
        block=[dict(example(t),mse_a=3.,a_sd=0.,q_a=-1.) for t in d.tasks([d.osc()],'dev')[:5]]
        first=next(selection.choose(block))
        self.assertEqual(first['r'],0)
        self.assertFalse(first['a_valid'])
        for r in block:
            r.update(numeric_failure='nonfinite_gradient',steps=1)
        self.assertIsNone(next(selection.choose(block))['r'])
        with self.assertRaises(FileNotFoundError):
            pipeline.prepare(self.root,'confirm')
        ts=selection.plan('dev1',[])['tasks']
        history=[dict(example(t),mse_a=1.,q_a=.8) for t in ts]
        self.assertEqual(selection.plan('dev2',history)['decisions']['u4'],'U4a')
        history[0]['steps']=2
        with self.assertRaises(ValueError):
            selection.plan('dev2',history)

    @patch.object(schedule,'CPU',False)
    def test_streams_and_arrays(self):
        manifest=p.source_plan()
        self.assertEqual(len(manifest['streams']['models']),227)
        self.assertEqual(len(manifest['pilot']),19)
        site=dict(gpu_type='a100',gpu_partition='msigpu',gpu_cpus=6,gpu_mem_gb=64,
                  concurrency=40,account='example',pilot_minutes=45)
        j=schedule.spec('worker','confirm',1,site,'abcdef','afterok:123',[1000,1001,1599],'high3')
        self.assertEqual(j['array'],'1000-1001,1599%3')
        j['id']='124'
        ctrl=f"JobName={j['name']} Account=example Partition=msigpu Dependency=afterok:123 ArrayJobId=124 ArrayTaskId=1000-1001,1599%3"
        schedule.check_held(j,ctrl)
        with self.assertRaises(RuntimeError):
            schedule.check_held(j,ctrl.replace('1599','1598'))

    def test_readonly_snapshot_and_gap(self):
        plan=selection.plan('dev1',[])
        p.write(self.root/'plans/dev1.json',plan)
        job=dict(id='111',name='dev',stage='dev1',role='worker',indices=list(range(225)),band='osc')
        q=[dict(id='111',task='[0-224%40]',state='PENDING',reason='Resources',name='dev')]
        for i in range(2):
            msg,st=status.snapshot(self.root,dict(revision='ref',jobs=[job]),q,[],[])
            self.assertIn('等资源225',msg)
            self.assertFalse(st['remote_complete'])
            self.assertEqual(st['counts']['plan'],225)
        with patch.object(schedule,'valid',side_effect=lambda root,t,rev:t!=plan['tasks'][10]):
            self.assertEqual(schedule.restart_point(self.root,'ref'),('dev1',[10]))
        self.assertFalse((self.root/'jobs.json').exists())
