"""Dataset-weighted contrasts, blind A choices and independent pilot output."""
import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.bnn.rwf_gating import design as d, selection, stats as s


def synthetic(t):
    c = t['config']
    hidden = 'x'.join(map(str, c['hidden']))
    name = (c['rwf'] if c['p']==200 else hidden)+'-'+c['gate']
    r = t['r']
    mse = 1. if r in (1,2) else 2.
    return dict(t, p=c['p'], gate=c['gate'], rwf=c['rwf'], hidden=hidden, name=name,
                steps=t['endpoint'], numeric_failure='', mse_a=mse, q_a=.2, a_sd=.1,
                a_r2=.1, r2=.1 if r%2==0 else -.1, c_h=.1, r2_int=.2, fp=r, end_a_r2=.1,
                end_train_r2=.3, structure_valid=True, all_inputs=False, all_hidden=False,
                success=r%2==0, corrected=r%2==0, unknown=False, reclassified=False,
                failure_type='success' if r%2==0 else 'other_connected', b_near_constant=False,
                attempt_s=60., train_s=55., diag_s=5., replay_s=0., score_s=0., wall_s=60.)


def trace_row(t, step, draws, readout):
    return dict(s.pick(t, (*s.FIT, 'name')), step=step, readout=readout, draws=draws,
                r2=t['r2'], c_h=t['c_h'], r2_int=t['r2_int'], x_pip_count=t['p']//2)


class Stats(unittest.TestCase):
    def test_matching_four_arms_and_unknowns(self):
        rows = [synthetic(t) for t in d.tasks()[:10]]
        vectors = s._vectors(rows, {1 << i: i for i in range(10)})
        a, b, c, e = [{k: v.copy() for k, v in vectors.items()} for _ in range(4)]
        a['c_h'] = np.arange(10, dtype=float)
        b['c_h'][:] = 1.
        c['c_h'][:] = 2.
        e['c_h'][:] = 0.
        e['c_h'][0] = np.nan
        did = s._pairs({}, 9100, [a,b,c,e])
        self.assertEqual(did['c_h_n'], 9)
        self.assertEqual(did['delta_c_h'], 2.)
        self.assertEqual(did['corrected_common_c_h_n'], 4)
        self.assertEqual(did['delta_corrected_common_c_h'], 2.)
        b['mask'] = b['mask'][::-1]
        with self.assertRaises(ValueError):
            s._pairs({}, 9100, [a,b])
        self.assertIn(s.DID, list(s.contrasts()))
        self.assertEqual(len(set(s.contrasts())), 43)

    def test_each_seed_once_and_balanced_transition_counts(self):
        runs = [synthetic(t) for t in d.tasks()[:20]]
        # Exact A tie is won by r=1 despite a positive r=2 on B.
        runs[0].update(r2=None, mse_a=None, unknown=True, corrected=False, success=False)
        for t in runs[10:]:
            t.update(r2=.8, fp=2, mse_a=None)
        choices = list(selection.choose(runs))
        self.assertEqual(len(choices), 2046)
        locks = s.old.verify(runs, choices, {'confirm':dict(tasks=runs)})
        tab, cells, wins, budgets, grid, aligned = s.budgets(runs, locks)
        self.assertEqual(len(budgets), 10)
        self.assertEqual(len(grid), 20)
        self.assertEqual(len(cells), 8)
        one = next(t for t in tab if t['mode']=='single')
        self.assertAlmostEqual(one['r2'], (.8 - .1/9)/2)
        self.assertEqual(one['r2_n_obs'], 19)
        self.assertEqual(one['fp_max'], 9)
        self.assertEqual(one['fp_extreme_seeds'], '9100')
        self.assertEqual(next(t for t in budgets if t['k']==5)['planned_n'], 504)
        self.assertEqual(wins[1]['r'], 1)
        self.assertTrue(wins[1]['missed_corrected'])
        self.assertIsNone(wins[-1]['r'])
        self.assertTrue(wins[-1]['unknown'])
        self.assertEqual(wins[-1]['b_error'], 'no_scorable_A')
        name = one['name']
        pair = s._pairs({}, 9110, [aligned[name,m][9110] for m in ('best10','enum5')])
        self.assertEqual(pair['corrected_unknown'], 252)
        self.assertIsNone(pair['delta_r2'])
        self.assertEqual(pair['delta_attempt_s'], 300.)
        # Non-bootstrap reference for a constant and an all-missing column.
        self.assertEqual(list(s.intervals([[1., None],[1.,None]])), [(1.,1.),(None,None)])

    def test_pilot_tables_no_formal_conclusions(self):
        tasks = d.pilots()
        runs = [synthetic(t) for t in tasks]
        choices = list(selection.choose(runs))
        trace = [trace_row(t,12,500,'natural') for t in runs]
        with tempfile.TemporaryDirectory() as p:
            out = Path(p)
            summary = s.summarize(out,runs,choices,trace,{'pilot':dict(tasks=tasks)},pilot=True)
            json.dumps(summary,allow_nan=False)
            self.assertEqual(summary['tables']['overview.csv'],24)
            self.assertEqual(summary['tables']['paired.csv'],0)
            self.assertIn('不计入正式结果', (out/'report.md').read_text(encoding='utf8'))
            with gzip.open(out/'subset_choices.csv.gz', 'rt',encoding='utf8') as f:
                self.assertEqual(len(list(csv.DictReader(f))),24)

    def test_trace_matches_starts_before_winner_lookback(self):
        runs = [synthetic(t) for t in d.tasks() if t['data_seed']==9100 and t['r']<2]
        trace = []
        for t in runs:
            t['selected_full'] = (t['r']==(1 if t['rwf']=='R0' else 0))
            t['c_h'] = float(t['r'])
            trace.append(trace_row(t,300,64,'full'))
            trace.append(trace_row(t,300,64,'natural'))
        _, pairs, _, recovery = s.trajectory_tables(runs, trace)
        self.assertTrue(any(t["kept_under_natural"] for t in recovery))
        hit = {p['mode']:p for p in pairs if p['contrast']=='R3-G0 vs R0-G0'}
        self.assertEqual(hit['single']['delta_c_h'], 0)
        self.assertEqual(hit['best10']['delta_c_h'], -1)
        self.assertEqual(runs[0]['first_x_step'],300)
        self.assertFalse(any('GH' in t['contrast'] and t['mode']=='single' for t in pairs))


if __name__ == '__main__':
    unittest.main()
