"""Exercise the real pilot prepare and two-process summary with synthetic fits."""
from contextlib import chdir
import csv
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.bnn.multistart550 import datasets, pipeline as p


def snapshot(base):
    # A separate import tree lets the actual replay CLI resolve its own ROOT.
    src = base/'src'
    package = Path(p.__file__).resolve().parent
    sources = {}
    for directory, names in (
        (package.parents[1], ['__init__.py']),
        (package.parent, ['__init__.py']),
        (package.parent/'msi_bnn', ['__init__.py', 'common.py']),
        (package, ['__init__.py', 'protocol.py', 'pipeline.py', 'analysis.py', 'stats.py', 'report.py']),
    ):
        for name in names:
            rel = (directory/name).relative_to(package.parents[2])
            (src/rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory/name, src/rel)
            sources[rel.as_posix()] = p.sha(src/rel)
    p.write(base/'calibration.json', datasets.calibrate(), True)
    p.write(base/'manifest.json', dict(tasks=p.tasks()), True)
    p.write(base/'environment.json', dict.fromkeys(('torch', 'cuda', 'numpy', 'scipy'), 'fixture'))
    meta = dict(branch='fixture', head='synthetic', revision=p.ident(sources), tests=0, run_id=p.RUN,
                sources=sources, artifacts={k: p.sha(base/k) for k in ('manifest.json', 'calibration.json')})
    p.write(base/'source.json', meta)
    return meta


def synthetic_terminal(root, task, info, revision):
    folder = root/'fits'/p.key(task)
    # No truth read here. A and B deliberately have different predictions.
    p.save(folder/'a.npz', pred=np.full(1000, task['method']*.1))
    p.save(folder/'b.npz', pred=np.linspace(-1, 1, 1000))
    packed = {}
    if task['method'] != 1:
        width = task['p']
        gates = np.zeros((500, width+40), dtype=bool)
        gates[:, :10] = True
        gates[:250, width:] = True
        packed = dict(bits=np.packbits(gates, axis=1), pip=gates.mean(0))
    p.save(folder/'structure.npz', **packed)
    p.write(folder/'diagnostics.json', [dict(step=s) for s in (0, 8, 9, 16)])
    p.write(folder/'audit.json', {})
    p.write(folder/'done.json', dict(task, revision=revision, job_id='fixture',
            data_hash=info['data_hash'], split_hash=info['split_hash'], steps=16,
            numeric_failure='', train_s=1., diag_s=.2, score_s=.1, wall_s=1.5,
            files={name: p.sha(folder/name) for name in p.EVIDENCE}))


class PilotReplay(unittest.TestCase):
    def test_prepare_lock_replay_and_verify(self):
        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()/p.RUN
            meta = snapshot(base)
            with patch.object(p, 'ROOT', base):
                self._exercise(base, meta)

    def _exercise(self, base, meta):
        root = base/'pilot'
        p.prepare(root, pilot=True)
        records = p.check_data(root, pilot=True, deep=True)
        self.assertEqual(sorted(v['uses'] for v in records.values()), [1, 1, 1, 4])
        self.assertEqual(len({v['split_hash'] for v in records.values()}), 1)
        for name in records:
            for part, keys in [('fit', {'x', 'y', 'xa', 'ya', 'xb'}), ('validation', {'a', 'train_mean'}),
                               ('truth', {'b'}), ('split', {'train_idx', 'test_idx'})]:
                with np.load(root/'data'/name/(part+'.npz'), allow_pickle=False) as f:
                    self.assertEqual(set(f.files), keys)
        # Repair one deliberately damaged fixture without changing frozen fingerprints.
        path = root/'data'/next(iter(records))/'split.npz'
        path.write_bytes(b'interrupted fixture')
        with self.assertRaisesRegex(ValueError, 'corruption'):
            p.check_data(root, pilot=True, deep=True)
        p.prepare(root, pilot=True)
        self.assertEqual(records, p.check_data(root, pilot=True, deep=True))
        for task in p.tasks(True):
            synthetic_terminal(root, task, records[p.data_key(task)], meta['revision'])
            self.assertTrue(p.valid(root, task, meta['revision']))
        with self.assertRaisesRegex(ValueError, 'locked'):
            p.load_rows(root, True, True)
        read_a = p.load_rows(root, True, False)
        self.assertTrue(all({'a', 'pred_a'} <= set(r) for r in read_a))
        self.assertFalse(any({'b', 'pred_b', 'gates', 'diagnostics', 'support'} & set(r) for r in read_a))
        actual_load = np.load
        observed = []

        def check_access(path, **kwargs):
            part = Path(path).name
            if part in {'truth.npz', 'b.npz', 'structure.npz'}:
                self.assertEqual(len(p.read(root/'selection.json')), 7)
                self.assertTrue((root/'selection.csv').is_file())
                self.assertEqual(observed.count('a.npz'), 7)
            observed.append(part)
            return actual_load(path, **kwargs)

        with chdir(base/'src'), patch.object(np, 'load', check_access), patch.dict(os.environ, PYTHONHASHSEED='37'):
            p.finish(root, meta, pilot=True)
        self.assertEqual(observed.count('truth.npz'), 7)
        complete = p.read(root/'complete.json')
        self.assertTrue(complete['recomputed'])
        self.assertEqual(complete['fits'], 7)
        out = root/'compact'
        self.assertEqual(complete['files'], {file.name: p.sha(file) for file in out.iterdir()})
        self.assertEqual(p.sha(root/'selection.csv'), p.sha(out/'selection.csv'))
        with (out/'runs.csv').open(encoding='utf8', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 7)
        for row in rows:
            self.assertEqual(float(row['path_sparsity_pct']), 0. if row['method'] == '1' else 50.)
        p.finish(root, meta, pilot=True, check_only=True)
        (out/'runs.csv').write_text('changed fixture', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'differs'):
            p.finish(root, meta, pilot=True, check_only=True)
