"""Check the exact held DAG and sparse retry array without a scheduler."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.bnn.ablation4 import schedule as sc


SITE=dict(gpu_partition='msigpu',cpu_partition='msismall',gpu_type='a100',
          gpu_cpus=6,gpu_mem_gb=32,cpu_cpus=4,cpu_mem_gb=16,pilot_minutes=15,cpu_minutes=30,
          account='example',concurrency=40,gpu_max_minutes=1440,available_gb=100,
          available_files=200000,max_submitted=5000,max_array=100001)


class Schedule(unittest.TestCase):
    def test_budget(self):
        p=dict(ok=True,gpu='NVIDIA A100',peak_mb=2000,total_mb=40000,p90_s=[.05]*4,
               wall_s=35,bytes_per_seed=7000000)
        rc=sc.budget(SITE,p)
        self.assertGreaterEqual(60*rc['minutes'],2*435)
        with self.assertRaises(RuntimeError):
            sc.budget(SITE,dict(p,peak_mb=25000))

    def test_arrays(self):
        j=sc.spec('worker',2,SITE,'abc',[402,410,492],'afterok:600',40)
        self.assertEqual(j['array'],'402,410,492%3')
        self.assertIn('--gres=gpu:a100:1',j['command'])
        with self.assertRaises(ValueError):
            sc.spec('worker',1,SITE,'abc',[400,400])
        with self.assertRaises(RuntimeError):
            sc.check_held(dict(j,id='601'),'JobName=nf4abc-worker2 Partition=msigpu Account=example '
                                'Dependency=afterok:600 ArrayJobId=601 ArrayTaskId=402,492%3')

    def test_held_batch(self):
        registry=dict(jobs=[],batch=dict(attempt=1,seeds=list(sc.SEEDS),minutes=24))
        def fake(args):
            if args[1]=='release':
                self.assertEqual(args[-1],'70')
                self.assertEqual(len(registry['jobs']),3)
                return ''
            j=next(j for j in registry['jobs'] if j['id']==args[-1])
            return ('JobName='+j['name']+' Partition='+j['partition']+' Account=example Dependency='+
                    (j['dependency'] or '(null)')+'(unfulfilled) '+('Reason=JobHeldUser' if args[-1]=='70'
                    else 'ArrayJobId=71 ArrayTaskId=400-499%40'))
        with tempfile.TemporaryDirectory() as d, patch.object(sc,'ROOT',Path(d)), \
             patch.object(sc,'call',side_effect=fake),patch.object(sc.subprocess,'check_output',
             side_effect=['70\n','71\n','72\n']) as sb:
            for _ in range(2):
                sc.handoff(registry,SITE,{'revision':'abc'})
            self.assertEqual(sb.call_count,3)
            prep,work,finish=registry['jobs']
            self.assertIn('--hold',prep['command'])
            self.assertEqual(work['array'],'400-499%40')
            self.assertEqual(work['dependency'],'afterok:70')
            self.assertEqual(finish['dependency'],'afterany:71')
            self.assertTrue(registry['batch']['released'])
