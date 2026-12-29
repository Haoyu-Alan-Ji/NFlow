"""Exercise CPU status and collection without any live cluster calls."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.bnn.u_init import CPU_RUN, GPU_RUN, monitor, protocol, selection, status


class CPUStatus(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.root = home / CPU_RUN
        self.root.mkdir()
        self.enterContext(patch.object(status, 'CPU', True))
        self.enterContext(patch.multiple(monitor, CPU=True, RUN=CPU_RUN, WORK=home,
                                         REMOTE='NFlow/msi_bnn/'+CPU_RUN, LOCAL=self.root,
                                         RESULT=home/'results'/CPU_RUN))

    def test_waits_and_estimates(self):
        jobs = [dict(id='11', stage='pilot', role='pilot', name='pilot'),
                dict(id='12', stage='pilot', role='handoff', name='handoff', dependency='afterok:11')]
        q = [dict(id='11', task='', name='pilot', state='PENDING', reason='Priority'),
             dict(id='12', task='', name='handoff', state='PENDING', reason='Dependency')]
        with patch.object(status, 'call', return_value='11|2099-02-02T17:00:00\n12|N/A') as call:
            starts = status.estimated_starts(q)
            self.assertEqual(starts, {'11':'2099-02-02T17:00:00'})
            self.assertEqual(status.estimated_starts(q[1:]), {})
            call.assert_called_once()
        text, state = status.snapshot(self.root, dict(revision='v',jobs=jobs), q, [], [], starts=starts)
        self.assertIn('CPU 预检 等资源', text)
        self.assertIn('PENDING/Priority', text)
        self.assertIn('预计开跑 2099-02-02T17:00:00', text)
        self.assertIn('pilot.handoff  12  等上游1', text)
        self.assertEqual(state['infrastructure'], 0)
        with patch.object(status, 'call', side_effect=RuntimeError):
            self.assertEqual(status.estimated_starts(q), {})
        text, state = status.snapshot(self.root, dict(revision='v',jobs=jobs), q, [], [])
        self.assertTrue(state['scheduler_ok'])
        self.assertIn('暂无预计开跑时间', text)
        with patch.object(status, 'CPU', False):
            text, _ = status.snapshot(self.root, dict(revision='v',jobs=jobs), q, [], [], starts=starts)
        self.assertIn('GPU 预检 等资源', text)
        self.assertNotIn('预计开跑', text)

    def test_worker_heartbeat_and_pending_array(self):
        plan=selection.plan('dev1', [])
        protocol.write(self.root/'plans/dev1.json', plan)
        job=dict(id='91', name='osc', stage='dev1', role='worker', indices=list(range(225)))
        q=[dict(id='91', name='osc', task='[1-224]', state='PENDING', reason='Resources'),
           dict(id='91', name='osc', task='0', state='RUNNING', reason='')]
        with patch.object(status, 'call', return_value=(
                '91_[2-224]|2099-04-03T16:00:00\n91_1|2099-04-02T16:00:00\n'
                '91_3|2000-02-03T04:05:06\n77_4|2099-01-01T17:00:00')):
            starts=status.estimated_starts(q)
        self.assertEqual(starts, {'91':'2099-04-02T16:00:00'})
        path=status.folder(self.root,plan['tasks'][0])/'progress.json'
        protocol.write(path, dict(step=42, array='91', elapsed_s=15., peak_rss_mb=128.4,
                                  cpu_threads=4, updated='now'))
        text, state=status.snapshot(self.root, dict(revision='v', jobs=[job]), q, [], [], starts=starts)
        self.assertIn('4 线程  峰值内存 128 MiB', text)
        self.assertIn('等资源224', text)
        self.assertNotIn('GPU', text)
        self.assertEqual(state['counts']['plan'], 225)

    def test_recovery_and_session_isolation(self):
        with patch.object(monitor, 'msi_host', return_value='dummy'), patch.object(monitor.subprocess,'run') as run:
            run.return_value.returncode=0
            run.return_value.stdout=b''
            for action in ('status', 'recover'):
                monitor.request(action, False)
                command = run.call_args.args[0][-1]
                self.assertIn(CPU_RUN, command)
                self.assertIn('NFLOW_U_CPU=1', command)
                self.assertNotIn(GPU_RUN, command)
                self.assertIn('schedule recover' if action=='recover' else 'status --collect', command)
        with (redirect_stdout(io.StringIO()), patch.object(sys, 'argv', ['monitor','--recover']),
              patch.object(monitor,'request', return_value=(0,'')) as request,
              patch.dict(os.environ, NFLOW_UINIT_SESSION=GPU_RUN, NFLOW_UCPU_SESSION='')):
            monitor.main()
            request.assert_called_with('recover',False)
            os.environ['NFLOW_UCPU_SESSION']=CPU_RUN
            monitor.main()
            request.assert_called_with('recover',True)

    def test_cpu_notes_have_distinct_paths_and_labels(self):
        notes=monitor.WORK/'codex'
        notes.mkdir()
        for name in ('STATE', 'REPORT', 'ONGOING'):
            (notes/(name+'.md')).write_text('GPU '+GPU_RUN+'\n', encoding='utf8')
        protocol.write(monitor.RESULT/'decisions.json', dict(u4='U4a', u_star='U1', l_star='L3'))
        protocol.write(monitor.RESULT/'summary.json', dict(numeric_failures=0))
        (monitor.RESULT/'memory.md').write_text('候选\n| H1 | 5 |\n  | H2 | 8 |', encoding='utf8')
        doc=dict(fits=2075, subsets=163680, revision='v', finished='2026-12-29')
        self.assertTrue(monitor.update_notes(doc))
        self.assertTrue(monitor.update_notes(doc))
        self.assertNotIn('| H1 |', (notes/'ONGOING.md').read_text(encoding='utf8'))
        self.assertNotIn('| H2 |', (notes/'ONGOING.md').read_text(encoding='utf8'))
        self.assertIn('| H1 |', (notes/'REPORT.md').read_text(encoding='utf8'))
        for file in notes.glob('*.md'):
            text=file.read_text(encoding='utf8')
            self.assertTrue(text.startswith('GPU '+GPU_RUN+'\n'))
            self.assertIn('CPU 独立复现',text)
            self.assertIn(CPU_RUN+'/report.md',text)
            self.assertEqual(text.count(f'<!-- {CPU_RUN}-verified -->'),1)
