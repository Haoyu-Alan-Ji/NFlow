"""Sparse retries keep their original plan slot, including when sacct groups slots."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.bnn.rwf_gating import design as d, status
from experiments.bnn.rwf_gating.protocol import folder, write


class CpuStatus(unittest.TestCase):
    def test_retry_heartbeat_and_pending_cancellation(self):
        tasks = d.tasks()
        worker = dict(id='123', name='train', role='worker', stage='osc', attempt=1,
                      indices=list(range(8)), minutes=720, dependency='')
        watcher = dict(worker, id='124', name='guard', role='guard', stage='guard', indices=[])
        retry = dict(worker, id='125', name='retry', round_no=1, indices=[7])
        jobs = [worker, watcher, retry]
        reg = dict(jobs=jobs, revision='test', batch=dict(attempt=1, released=True))
        history = [dict(id='123', name='train', state='CANCELLED', reason='', task='[6-7]')]
        queue = [dict(id='124', name='guard', state='RUNNING', reason='', task=''),
                 dict(id='125', name='retry', state='PENDING', reason='Priority', task='[7]')]
        self.assertEqual(status.scheduler(jobs, queue, history, {})[2]['125',7], '等资源')
        with TemporaryDirectory() as base, patch.object(status, 'CPU', True), patch.object(status, 'valid', return_value=False):
            root = Path(base)
            write(root/'manifest.json', dict(tasks=tasks))
            write(root/'plans/1.json', dict(osc=[[i] for i in range(8)]))
            write(root/'guard/status.json', dict(attempt=1, state='monitoring', updated='today',
                  cancelled=2, retried=1, exhausted=0, suspects=[]))
            write(folder(root,tasks[7])/'progress.json', dict(array='125', step=100, peak_rss_mb=640))
            queue[1].update(task='7', state='RUNNING', reason='')
            out, state = status.snapshot(root, reg, queue, history, [])
            self.assertIn('CPU 预检',out)
            self.assertIn('内存峰值 640 MiB',out)
            self.assertIn('已补跑 1',out)
            self.assertEqual(state['awaiting_guard'],1)
            self.assertEqual(state['infrastructure'],0)
            queue[0].update(state='FAILED')
            self.assertEqual(status.snapshot(root,reg,queue,history,[])[1]['infrastructure'],2)
