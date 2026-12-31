"""Verify the frozen Smooth inputs and the scope of common random numbers."""
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.bnn.activation600 import design, pipeline, protocol
from experiments.bnn.depth_tuning import models
from experiments.bnn.multistart550 import datasets
from experiments.bnn.rwf_gating.analysis import replacements


CONFIRM = (9300, 9310, 9320, 9330, 9340)
PILOT = 9450
SMOOTH = 'smooth_p200_r0_w1'
VARIANCE = 3.526250997596287


class SmoothData(unittest.TestCase):
    def test_original_smooth_and_saved_splits(self):
        spec = dict(p=200, rho=0., omega=1, support=list(range(10)))
        calibration = dict(scenarios={SMOOTH: dict(spec, center=0., variance=VARIANCE,
                                                  scale=1.5 / np.sqrt(VARIANCE))})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            protocol.write(root / 'calibration.json', calibration)
            pipeline.prepare(root / 'pilot', pilot=True)
            pipeline.prepare(root)
            for seed in (PILOT, *CONFIRM):
                with self.subTest(seed=seed):
                    # The legacy generator shares the first 200 columns across widths.
                    # Skip the unused appended columns and the other seven scenarios.
                    with patch.object(datasets, 'SCENARIOS', {SMOOTH: spec}), \
                         patch.object(datasets, '_extend', lambda x, seed: x):
                        reference = datasets.generate_group(seed, calibration)[SMOOTH]
                    current = pipeline.smooth(seed, calibration)
                    self.assertEqual(set(current), set(reference))
                    for field, expected in reference.items():
                        self.assertEqual(current[field].dtype, expected.dtype, field)
                        np.testing.assert_array_equal(current[field], expected, err_msg=field)

                    cohort = root / 'pilot' if seed == PILOT else root
                    dest = protocol.data_dir(cohort, dict(scenario=SMOOTH, data_seed=seed))
                    for part, fields in [('fit', ('x', 'y', 'xa', 'ya', 'xb')),
                                         ('truth', ('b',)), ('split', ('train_idx', 'test_idx'))]:
                        with np.load(dest / (part + '.npz')) as archive:
                            self.assertEqual(set(archive.files), set(fields))
                            for key in fields:
                                np.testing.assert_array_equal(archive[key], reference[key])
                    with np.load(dest / 'validation.npz') as validation:
                        np.testing.assert_array_equal(validation['a'], reference['ya'])
                        self.assertEqual(validation['train_mean'], reference['y'].mean(dtype=np.float64))

    def test_disjoint_random_streams(self):
        plan = protocol.source_plan()
        streams = plan['streams']
        present = []
        self.assertEqual(set(streams['data']), set(streams['replacement']))
        self.assertEqual(set(streams['data']), {str(s) for s in (*CONFIRM, PILOT)})
        for seed in (*CONFIRM, PILOT):
            unit = streams['data'][str(seed)]
            self.assertEqual(unit, dict(base=seed, split=seed+123456, a=seed+90000000))
            replacement_seed = streams['replacement'][str(seed)]
            expected = np.random.default_rng(replacement_seed).uniform(-2.5, 2.5, (1000, 6))
            np.testing.assert_array_equal(replacements(seed, 1000), expected.astype(np.float32))
            present.extend((*unit.values(), replacement_seed))

        # StackedIAF seeds one permutation within each role per layer.
        offsets = [100003*i+j for i in range(1, 7) for j in (85, 86, 116+2*97+3*117)]
        self.assertEqual(streams['permutation_offsets'], offsets)
        run_seeds = {t['run_seed'] for t in plan['tasks'] + plan['pilot']}
        self.assertEqual(run_seeds, {*range(9300, 9350), PILOT})
        self.assertEqual(set(streams['models']), set(map(str, run_seeds)))
        for seed in run_seeds:
            unit = streams['models'][str(seed)]
            self.assertEqual(unit, models.streams(seed, 200))
            self.assertEqual(len(unit), 6+6*2)
            present.extend(unit.values())
            present.extend(unit['flow_seed']+offset for offset in offsets)
            present.extend(unit['mc_seed']+step for step in range(1, 2001))
        self.assertTrue(0 <= min(present) < max(present) < 2**32)
        self.assertEqual(len(present), len(set(present)))

    def test_matched_starts(self):
        plan = protocol.source_plan()
        self.assertEqual(len(plan['tasks']), 600)
        self.assertEqual(len(plan['pilot']), 20)
        self.assertEqual({t['run_seed'] for t in plan['pilot']}, {PILOT})
        self.assertEqual({t['config_id'] for t in plan['pilot']},
                         {t['config_id'] for t in plan['tasks']})
        self.assertEqual(len(set(map(design.key, plan['tasks'] + plan['pilot']))), 620)
        groups = set(itertools.product('RTSG', 'ABC'))
        for d, seed in enumerate(CONFIRM):
            for r in range(10):
                rows = [t for t in plan['tasks'] if t['data_seed'] == seed and t['r'] == r]
                self.assertEqual({(t['activation'], t['recipe']) for t in rows}, groups)
                self.assertEqual({t['run_seed'] for t in rows}, {seed+r})
                self.assertEqual({t['gate'] for t in rows if t['recipe'] == 'A'}, {'G0'})
                self.assertEqual({t['gate'] for t in rows if t['recipe'] != 'A'},
                                 {'GX' if (d+r) % 2 == 0 else 'GH'})
                self.assertEqual(len({t['config']['base_id'] for t in rows}), 2)
                for recipes in ('AB', 'C'):
                    self.assertEqual(len({t['config']['base_id'] for t in rows
                                          if t['recipe'] in recipes}), 1)
