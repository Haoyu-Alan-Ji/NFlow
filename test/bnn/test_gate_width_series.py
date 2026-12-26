"""The post-hoc sine series shares warm states but cannot change the original selection."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from experiments.bnn import fit
from experiments.bnn.gate_reproduction import base as b, tables, trend, trend_tables as tt
from test.bnn.test_gate_reproduction_tables import toy_frames


class WidthSeries(unittest.TestCase):
    def test_only_scale_changes(self):
        widths = trend.WIDTHS
        self.assertEqual(widths, (1., 2., 2.25, 2.5, 2.75, 3., 3.5, 4., 5.))
        ref = b.config({}, "sine", 562, b.SMOOTH, 2.)
        seen = set()
        for width in widths:
            cfg = trend.config({}, "sine", 562, b.SMOOTH, width)
            self.assertEqual(cfg["model"]["gate_scale"], width)
            self.assertNotIn(fit.key(cfg), seen)
            seen.add(fit.key(cfg))
            cfg["model"]["gate_scale"] = 2.
            self.assertEqual(cfg, ref)
        for dgp, seed in [("product", 562), ("sine", 42101)]:
            with self.assertRaises(AssertionError):
                trend.config({}, dgp, seed, b.SMOOTH, 3.)

    def test_reuse_and_paired_width_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fits, inputs = toy_frames(root, 2.)
            def make_extra(frame):
                ref = frame[(frame.stage == "main") & (frame.gate_type == b.SMOOTH) &
                            (frame.gate_scale == 2.)]
                return pd.concat([ref.assign(gate_scale=w, label=tables.label("sine", b.SMOOTH, w),
                                             locked=0) for w in trend.EXTRA], ignore_index=True)
            x, y = make_extra(fits), make_extra(inputs)
            x["r2"] += x.gate_scale - 2.
            # Keep a finite extreme. An explicit failure, in contrast, drops only its own pair.
            x.loc[(x.gate_scale == 4.) & (x.seed == 561), "r2"] = -100.
            for frame in [x, y]:
                frame.loc[(frame.gate_scale == 5.) & (frame.seed == 561), "status"] = "failed"
            for name, df in dict(fits=fits, inputs=inputs, trend_extra_fits=x, trend_extra_inputs=y).items():
                tables.write(root/(name+".csv"), df)
            f, p = tt.read_series(root, "fits"), tt.read_series(root, "inputs")
            result = tt.aggregate(f, p)
            self.assertEqual(len(result["summary"]), 10)
            self.assertEqual(len(result["paired"]), 180)
            self.assertEqual(f.locked.sum(), 20)
            r2 = result["changes"].query("metric == 'r2'").set_index(["width", "reference"])
            self.assertAlmostEqual(r2.loc[(3., 2.), "mean"], 1.)
            self.assertEqual(r2.loc[(3., 2.), "higher"], 20)
            self.assertEqual(r2.loc[(5., 4.), "n_failed"], 1)
            self.assertEqual(r2.loc[(5., 4.), "n"], 19)
            self.assertLess(r2.loc[(4., 3.), "mean"], 0.)
            with self.assertRaises(ValueError):
                tt.aggregate(f.iloc[1:], p.iloc[1:])
            f.loc[0, "locked"] = 1
            with self.assertRaises(ValueError):
                tt.check_series(f, p)
            tt.rebuild(root)
            tt.rebuild(root, check=True)
