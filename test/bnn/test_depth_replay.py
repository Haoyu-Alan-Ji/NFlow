"""Real paired pilot data with synthetic predictions. No model training or formal seeds."""
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.bnn.depth_tuning import PRIOR, design as d, pipeline as p
from experiments.bnn.multistart550 import pipeline as old


class PairedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.pilot = cls.root / "pilot"
        cls.meta = {"revision": "local-synthetic-endpoints"}
        cal = Path(__file__).resolve().parents[2] / "results/bnn/multistart550" / PRIOR / "calibration.json"
        if not cal.is_file():
            cal = p.ROOT / "calibration.json"
        p.write(cls.root / "calibration.json", p.read(cal))
        p.write(cls.root / "source.json", cls.meta)
        with patch.object(p, "ROOT", cls.root):
            p.prepare(cls.pilot, "pilot")
            # Exercise development dispatch on a separate temporary tree, still using the pilot seed.
            with patch.dict(d.SEEDS, dev=(d.PILOT,)):
                p.prepare(cls.root, "dev")

    def test_archive_identity_and_paired_data(self):
        # Feed the identical seed to the original archive writer, including its own integrity checks.
        previous = self.root / "old"
        grid = [dict(scenario=name, d=(d.PILOT-6100)//10) for name in (d.HIGH, d.OSC, d.SCALE)]
        with patch.object(old, "ROOT", self.root), patch.object(old, "tasks", return_value=grid):
            old.prepare(previous, pilot=True)
        records = p.read(previous / "datasets.json")
        for t in p.pilots():
            ref = p.data_ref(self.pilot, t, deep=True)
            prior = next(v for v in records.values() if v["scenario"] == t["scenario"])
            for k in ("files", "data_hash", "split_hash", "streams"):
                self.assertEqual(ref[k], prior[k])
            self.assertEqual(set(ref["files"]), {"fit.npz", "validation.npz", "split.npz", "truth.npz"})
        dev = p.read(self.root / "datasets/dev.json")
        self.assertEqual(len(dev), 2)
        self.assertEqual(len({r["split_hash"] for r in dev.values()}), 1)
        a, b = [p.data_dir(self.root, dict(scenario=name, data_seed=d.PILOT)) for name in (d.HIGH, d.OSC)]
        with np.load(a/"fit.npz") as x, np.load(b/"fit.npz") as z:
            self.assertEqual(set(x.files), {"x", "y", "xa", "ya", "xb"})
            for k, n in (("x", 4000), ("xa", 1000), ("xb", 1000)):
                self.assertEqual(x[k].shape, (n, 1000))
                np.testing.assert_array_equal(x[k][:, :200], z[k])
            self.assertFalse(np.array_equal(x["y"], z["y"]))
        # Different networks and all five starts refer to the same archived data.
        refs = [p.data_ref(self.root, d.task(d.config(d.OSC, widths), d.PILOT, r))
                for widths in d.NETWORKS for r in range(5)]
        self.assertEqual(len({rec["data_hash"] for rec in refs}), 1)

    def test_do_not_generate_without_development_lock(self):
        unsealed = self.root / "unsealed"
        with patch.object(p, "ROOT", self.root):
            for cohort in ("confirm", "short", "transfer"):
                with self.assertRaises((FileNotFoundError, ValueError)):
                    p.prepare(unsealed, cohort)
            p.write(unsealed / "decisions/frozen.json", [{"config_id": "A"}])
            p.write(unsealed / "plans/confirm.json", {"frozen": [{"config_id": "B"}]})
            for cohort in ("confirm", "short", "transfer"):
                with self.assertRaises(ValueError):
                    p.prepare(unsealed, cohort)
        self.assertFalse((unsealed / "data").exists())

    def _result(self, t, pred_a, pred_b):
        dest = p.folder(self.root, t)
        ds = p.data_ref(self.root, t)
        p.save(dest / "a.npz", pred=pred_a)
        p.save(dest / "b.npz", pred=pred_b)
        flags = np.zeros((500, 260), dtype=bool)
        flags[:, [0, 200, 220, 240]] = True
        p.save(dest / "events.npz", bits=np.packbits(flags, axis=1), pip=flags.mean(axis=0))
        probes = [dict(step=i, train_mse=.5, a_mse=1.) for i in (1500, 1750, 2000)]
        p.write(dest / "audit.json", {"test": True})
        p.write(dest / "probe.json", probes)
        (dest / "diagnostics.json.gz").write_bytes(gzip.compress(p.encode(probes)))
        record = dict(self.meta, task=t, stage="s1", steps=2000, numeric_failure="",
                      split_hash=ds["split_hash"], data_hash=ds["data_hash"],
                      files={k: p.sha(dest / k) for k in p.FILES})
        p.write(dest / "done.json", record)

    def test_verify_recompute_and_preserve_A_choice(self):
        tasks = [d.task(d.config(d.OSC, (20, 20, 20)), d.PILOT, r) for r in range(5)]
        plan = {"tasks": tasks}
        path = p.data_dir(self.root, tasks[0])
        rev = self.meta["revision"]
        with np.load(path / "validation.npz") as a, np.load(path / "truth.npz") as b:
            y = a["a"].astype(float)
            mean = float(a["train_mean"])
            for t in tasks:
                # A always prefers start 0, B always prefers start 4.
                self._result(t, y+.1+t["r"], b["b"]+4-t["r"])
        rows = p.verify_stage(self.root, "s1", plan, rev)
        self.assertAlmostEqual(rows[0]["mse_a"], .01)
        self.assertAlmostEqual(rows[0]["q_a"], 1.-.01/np.square(y-mean).mean())
        self.assertAlmostEqual(rows[0]["a_r2"], 1.-.01/y.var())
        self.assertAlmostEqual(rows[0]["a_sd"], y.std(ddof=0))
        self.assertTrue(all(not {"b", "pred_b", "gates", "r2", "support"} & r.keys() for r in rows))
        with self.assertRaises(ValueError):
            p.evaluate(self.root, rows[0], "s1", self.meta)
        choices = p.lock_choices(self.root, rows)
        self.assertEqual(choices[0]["r"], 0)
        self.assertEqual(p.lock_choices(self.root, reversed(rows)), choices)
        with self.assertRaises(ValueError):
            p.lock_choices(self.root, [dict(rows[0], mse_a=100)] + rows[1:])
        with patch.object(p, "ROOT", self.root):
            results = [p.evaluate(self.root, a, "s1", self.meta) for a in rows]
        self.assertEqual(results[0]["gates"].shape, (500, 260))
        self.assertEqual(results[0]["components"].shape, (1000, 3))
        errors = [np.square(a["b"]-a["pred_b"]).mean() for a in results]
        self.assertEqual(int(np.argmin(errors)), 4)
        self.assertEqual(p.lock_choices(self.root, results), choices)
        self.assertFalse(p.valid(self.root, tasks[0], "wrong revision"))
        self.assertEqual(p.previous(self.root, dict(tasks[0], endpoint=4000))["task"], tasks[0])
        bad = p.folder(self.root, tasks[2]) / "b.npz"
        good = bad.read_bytes()
        try:
            bad.write_bytes(b"corrupt")
            self.assertFalse(p.valid(self.root, tasks[2], rev))
            with self.assertRaises(ValueError):
                p.verify_stage(self.root, "s1", plan, rev)
            self.assertEqual(p.read(self.root / "gaps/s1.json")["indices"], [2])
            self.assertEqual(p.validation(self.root, tasks[2]), rows[2])
        finally:
            bad.write_bytes(good)
        self.assertEqual(p.verify_stage(self.root, "s1", plan, rev), rows)
