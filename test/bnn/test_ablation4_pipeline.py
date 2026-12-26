"""Synthetic end-to-end replay, including all keys, without training or study data."""
from collections import Counter
from contextlib import redirect_stdout
import csv
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.bnn.ablation4 import engine, pipeline as p, protocol as q


A = np.tile([-1., 1.], 500)
B = -A
META = dict(revision="synthetic")


def records(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def synthetic_fit(method, seed, data, progress, pilot=False):
    """No CUDA or production DGP. A and B intentionally prefer different seeds."""
    if set(data) != {"x", "y", "xa", "xb"} or pilot != (seed == q.PILOT):
        raise AssertionError("Unexpected training inputs")
    steps = 16 if pilot else 2000
    meta = dict(steps=steps, train_s=2., score_s=.3, peak_gpu_mb=10., gpu="synthetic",
                failure_step=None, numeric_failure="", steady_p90_s=.1, draws=500)
    if (seed, method) == (499, 4):
        return dict(meta, steps=60, numeric_failure="nonfinite_gradient",
                    failure_step=61, draws=0), {}
    rank = seed % 5
    arrays = dict(pred_a=A * (1 - rank / 10.), pred_b=B * (.6 + rank / 10.))
    if seed == 400 and method == 2:
        arrays["pred_a"] = np.zeros_like(A)
    if method != 1:
        gates = np.zeros((500, 240), dtype=bool)
        gates[:, :10] = gates[:, 200:210] = gates[:, 220:225] = True
        arrays["gates"] = gates
    return meta, arrays


class PipelineTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name) / q.RUN
        self.root.mkdir()

    def test_plan_and_snapshot(self):
        root = self.root
        plan = q.plan()
        tasks = plan["tasks"]
        self.assertEqual([(t["seed"], t["method"]) for t in tasks],
                         [(s, m) for s in range(400, 500) for m in range(1, 5)])
        for m in q.METHODS:
            own = [t for t in tasks if t["method"] == m]
            self.assertEqual(Counter(t["position"] for t in own), dict.fromkeys(range(1, 5), 25))
        for t in tasks:
            s, m = t["seed"], t["method"]
            self.assertEqual((t["group5"], t["group10"]), ((s - 400)//5 + 1, (s - 400)//10 + 1))
            self.assertEqual((t["a_seed"], t["split_seed"]), (s + 90000000, s + 123456))
            self.assertEqual(t["latent"], 4461 if m == 1 else 4703)
        source = root / "src" / "test.txt"
        source.parent.mkdir()
        source.write_bytes(b"synthetic")
        sources = {source.name: q.sha(source)}
        manifest = root / "manifest.json"
        q.write(manifest, plan)
        meta = dict(run_id=q.RUN, sources=sources, revision=q.ident(sources),
                    artifacts={manifest.name: q.sha(manifest)})
        q.write(root / "source.json", meta)
        self.assertEqual(q.verify(root), meta)
        source.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            q.verify(root)
        source.write_bytes(b"synthetic")
        tasks[-1] = tasks[0]
        q.write(manifest, plan)
        meta["artifacts"][manifest.name] = q.sha(manifest)
        q.write(root / "source.json", meta)
        with self.assertRaises(ValueError):
            q.verify(root)

    def synthetic_workers(self, seeds):
        import torch
        # Only the isolated fit function is replaced. Use real seals, heartbeats and evidence.
        with patch.object(engine, "fit", side_effect=synthetic_fit) as fit, \
                patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(os, "environ", dict(os.environ, SLURM_JOB_ID="synthetic")), \
                patch.object(os, "uname", return_value=SimpleNamespace(nodename="test"), create=True), \
                redirect_stdout(StringIO()):
            for s in seeds:
                for m in q.order(s):
                    p.fit_one(self.root, s, m, META)
            p.fit_one(self.root, seeds[0], 1, META)
            self.assertEqual(fit.call_count, len(seeds)*4)

    def test_nonstudy_pilot(self):
        root, s = self.root, q.PILOT
        self.assertEqual(s, 999)
        tiny = dict(x=np.zeros((4000, 200), np.float32), y=np.zeros(4000),
                    ax=np.zeros((1000, 200), np.float32), bx=np.ones((1000, 200), np.float32),
                    ay=A, bf=B, train_idx=np.arange(4000), test_idx=np.arange(4000, 5000), scale=1.)
        with patch.object(p, "dataset", return_value=tiny) as generate:
            p.prepare(root, [s])
            p.prepare(root, [s])
            generate.assert_called_once_with(s)
        self.synthetic_workers([s])
        p.finish(root, META, pilot=True)
        p.finish(root, META, pilot=True, check_only=True)
        output = root / "compact"
        self.assertEqual(q.read(root / "complete.json")["fits"], 4)
        self.assertTrue(q.read(output / "summary.json")["pilot"])
        self.assertEqual([int(r["seed"]) for r in records(output / "best5.csv")], [999]*4)
        # Keep every draw aligned between the gate matrix and the reported node counts.
        evidence = q.base(root, s, 2) / "structure.npz"
        with np.load(evidence, allow_pickle=False) as z:
            arrays = dict(z)
        arrays["h2"][0] += 1
        p.save(evidence, **arrays)
        with self.assertRaises(ValueError):
            p.load_rows(root, [s], True)

    def test_all_keys_failure_gaps_and_locked_replay(self):
        root = self.root
        # Compact stand-in tensors only. No formal inputs or B vectors are generated.
        datasets = {}
        for s in q.SEEDS:
            d = root / "data" / str(s)
            p.save(d / "fit.npz", x=A[:1], y=A[:1], ax=A[:1], bx=A[:1])
            p.save(d / "validation.npz", a=A, train_mean=0.)
            p.save(d / "truth.npz", b=B)
            datasets[str(s)] = dict(seed=s, data_hash=q.ident(["input", s]),
                                    split_hash=q.ident(["split", s]),
                                    files={f.name: q.sha(f) for f in d.glob("*.npz")})
        q.write(root / "datasets.json", datasets)
        self.synthetic_workers(q.SEEDS)
        self.assertTrue(q.valid(root, 499, 4, META["revision"]))
        d = q.base(root, 410, 2) / "done.json"
        original = d.read_bytes()
        record = q.read(d)
        del record["files"]["structure.npz"]
        q.write(d, record)
        corrupt = q.base(root, 432, 3) / "a.npz"
        backup = corrupt.read_bytes()
        corrupt.write_bytes(b"truncated")
        self.assertEqual(q.missing(root, META["revision"]), [(410, 2), (432, 3)])
        with self.assertRaises(RuntimeError):
            p.finish(root, META)
        self.assertFalse((root / "complete.json").exists())
        self.assertEqual(q.read(root / "incomplete.json")["missing"], [[410, 2], [432, 3]])
        d.write_bytes(original)
        corrupt.write_bytes(backup)

        # A must be locked before either truth, predictions for B or gates enter the scorer.
        original_load = p.load_rows
        def guarded_load(folder, seeds, score):
            if score:
                self.assertTrue((root / "selection.json").is_file())
                self.assertEqual(len(records(root / "best5_selection.csv")), 80)
            rows = original_load(folder, seeds, score)
            if not score:
                for row in rows:
                    self.assertFalse({"b", "pred_b", "gates", "r2"}.intersection(row))
            return rows

        with patch.object(p, "load_rows", side_effect=guarded_load):
            p.finish(root, META)
        receipt = q.read(root / "complete.json")
        self.assertEqual((receipt["fits"], receipt["recomputed"]), (400, True))
        self.assertEqual(receipt["selection_sha"], q.sha(root / "selection.json"))
        out = root / "compact"
        self.assertEqual(receipt["files"], {f.name: q.sha(f) for f in out.iterdir()})
        runs = {(int(r["seed"]), int(r["method"])): r for r in records(out / "runs.csv")}
        self.assertEqual(len(runs), 400)
        self.assertEqual(runs[499, 4]["category"], "unscorable")
        self.assertEqual(runs[499, 4]["failure_step"], "61")
        self.assertEqual(runs[400, 2]["pass_A"], "False")
        self.assertAlmostEqual(float(runs[400, 2]["r2"]), .84)
        self.assertEqual(float(runs[400, 2]["path_sparsity_pct"]), 87.5)
        wins = records(out / "best5.csv")
        self.assertEqual(len(wins), 80)
        self.assertEqual(int(wins[0]["seed"]), 400)
        self.assertLess(float(wins[0]["r2"]), float(runs[404, 1]["r2"]))
        groups = records(out / "groups10.csv")
        self.assertEqual(len(groups), 40)
        self.assertEqual((groups[-1]["raw_r2"], groups[-1]["scorable_n"]), ("", "9"))
        p.finish(root, META, check_only=True)
        (out / "report.md").write_bytes(b"edited")
        with self.assertRaises(ValueError):
            p.finish(root, META, check_only=True)


if __name__ == "__main__":
    unittest.main()
