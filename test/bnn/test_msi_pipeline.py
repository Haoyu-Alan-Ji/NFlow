"""End-to-end synthetic tests for the CPU stages, without submitting a job or fitting a network."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Python.bnn.model import Decoder
from experiments.bnn import design, fit
from experiments.bnn.msi_bnn import common as c, evaluation as ev, pipeline as p, selection, status


class ValidationAndPrediction(unittest.TestCase):
    def test_validation_and_test_are_distinct_and_strict(self):
        y = np.array([-1., 1.])
        self.assertTrue(ev.judge(1.e-4*y, y, y)["success"])
        self.assertFalse(ev.judge(0.99e-4*y, y, y)["success"])
        self.assertFalse(ev.judge(2*y, y, y)["success"])  # exactly the same SSE as zero
        self.assertTrue(ev.judge(2*y, y, y+3.)["success"])  # only the training mean changes
        self.assertTrue(ev.judge([0., np.nan], y, y)["nonfinite"])
        self.assertEqual(ev.test_b(-y, y)["r2"], -3.)
        self.assertEqual(ev.test_b([np.nan, 1.], y)["b_error"], "nonfinite_B")

    def test_original_inputs_split_and_independent_validation(self):
        units = c.units()
        pairs = [u for cohort in units.values() for u in cohort]
        self.assertEqual(len(pairs), 96)
        self.assertEqual(len({u["seed"] for u in pairs}), 48)
        self.assertFalse({u["seed"] for u in pairs} & {u["a_seed"] for u in pairs})
        for k in ("init_seed", "flow_seed", "mc_seed", "final_seed"):
            self.assertEqual(len({u[k] for u in pairs}), len(pairs))
        for cohort, t in (("dev", "sine"), ("transfer", 1.)):
            u, other = units[cohort][:2]
            d = ev.inputs(u)
            self.assertEqual(ev.signature(d), ev.signature(ev.inputs(other)))
            old, fresh = design.generate(u["seed"], t), design.generate(u["a_seed"], t)
            np.testing.assert_array_equal(d["x"], old["X"][old["train_idx"]])
            np.testing.assert_array_equal(d["y"], old["y"][old["train_idx"]])
            np.testing.assert_array_equal(d["bx"], old["X"][old["test_idx"]])
            np.testing.assert_array_equal(d["bf"], old["signal"][old["test_idx"]])
            np.testing.assert_array_equal(d["ax"], fresh["X"][:1000])
            if cohort == "transfer":
                signal = ((fresh["g"][:1000] - old["g_mean"]) * old["signal_scale"]).astype("f")
                self.assertFalse(np.array_equal(d["af"], fresh["signal"][:1000]))
                np.testing.assert_array_equal(d["af"], signal)
                np.testing.assert_array_equal(d["ay"], (signal+fresh["noise"][:1000]).astype("f"))
            else:
                np.testing.assert_array_equal(d["af"], fresh["signal"][:1000])
                np.testing.assert_array_equal(d["ay"], fresh["y"][:1000])

    def test_two_readouts_share_the_latent_structure(self):
        net = SimpleNamespace(decoder=Decoder(fit.LAYOUT))
        xi = torch.zeros(c.DRAWS, fit.LAYOUT.dim)
        for w, _ in fit.LAYOUT.blocks:
            xi[:, w.start] = 1.
        v = xi[:, fit.LAYOUT.J:fit.LAYOUT.J+240]
        v[:375, 0], v[250:, 1], v[:, 200], v[:250, 220] = 1., 1., 1., 1.
        x = np.zeros((3, 200), dtype="f")
        x[:, 0] = [0., 1., 2.]
        y = x[:, 0]/16
        d = dict(ax=x, ay=y, bx=x, bf=-y, y=np.zeros(4, dtype="f"))
        with TemporaryDirectory() as tmp:
            natural, opened = ev.evaluate(net, xi, d, Path(tmp), full=True)
            self.assertTrue(natural["success"])
            self.assertLess(natural["r2"], 0.)
            self.assertFalse(opened["success"])
            with np.load(Path(tmp)/"predictions.npz") as z:
                np.testing.assert_array_equal(z["a_natural"], y)
                np.testing.assert_array_equal(z["a_open"], x[:, 0])
                np.testing.assert_array_equal(z["selected"], [1])
                np.testing.assert_array_equal(z["pip"][:2], [.75, .5])
            for row in (natural, opened):
                self.assertEqual((row["tp"], row["fp"], row["fn"]), (1, 0, 9))
                self.assertEqual(row["no_path"], .5)
                self.assertEqual(row["dparam"], 1/4420)
                self.assertEqual(row["network_density"], 2.25/4420)
                self.assertEqual(row["path_density"], .5/80000)
            changed = ev.evaluate(net, xi, dict(d, bf=y), Path(tmp))[0]
            self.assertEqual(changed["success"], natural["success"])
            self.assertEqual(changed["r2"], 1.)
            changed = ev.evaluate(net, xi, dict(d, ay=-y), Path(tmp))[0]
            self.assertFalse(changed["success"])
            self.assertEqual(changed["r2"], natural["r2"])


def setup_run(root):
    spec = c.design_record()
    c.write(root/"protocol.json", {"design": spec})
    src = {"sources": {}, "revision": c.ident({}), "protocol_sha256": c.sha(root/"protocol.json")}
    c.write(root/"source.json", src)
    c.write(root/"resources.json", {"revision": src["revision"]})
    c.write(root/"jobs.json", {"jobs": {}, "released": True})
    (root/"activate.sh").write_text("# test only\n", encoding="utf8")
    (root/"environment.txt").write_text("test only\n", encoding="utf8")
    return p.manifest(root, "s1", create=True)


def synthetic_result(t):
    # A near-constant/negative validation result remains a verified scientific outcome.
    ok = t["unit"]["rep"] == 1 or t["unit"]["seed"] % 4 != 0
    row = dict(success=ok, nonfinite=False, near_constant=not ok, b_error="", r2=.4 if ok else -.1,
               reason="" if ok else "near_constant", mse=1., fp=1, fn=2, tpr=.8, fpr=1/190,
               first4_recall=1., last6_recall=2/3, h1=10., h2=8., dparam=.05, network_density=.06,
               path_density=.02, no_path=0., all_selected=False, empty=False)
    modes = ("natural", "open") if t["cfg"]["warmup"] == 2000 else ("natural",)
    return dict(verified=True, key=t["key"], unit=t["unit"], cfg=t["cfg"], metadata={},
                rows=[dict(row, readout=mode) for mode in modes], divergence=False, files={},
                data_hash="test", stats=dict(train_s=1., actual_train_s=1., peak_gpu_mb=10.,
                                            warm_param_hash="p", warm_adam_hash="a", warm_rng_hash="r"))


class MiniaturePipeline(unittest.TestCase):
    def test_g90_uses_only_preclip_natural_steps_and_ignores_success(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            numbers = []
            for i in range(2):
                g = np.arange(2000.)+i*2000
                g[:300] = 1e7
                numbers.extend(g[300:])
                folder = root/"fits"/str(i)
                folder.mkdir(parents=True)
                ev.save(folder/"trace.npz", grad_norm=g)
                rows.append(dict(method="anchor", key=str(i), success=not i, nonfinite=False, divergence=False))
            rows.append(dict(method="anchor", key="bad", divergence=True, nonfinite=True))
            rows.append(dict(method="original", key="other", divergence=False, nonfinite=False))
            self.assertAlmostEqual(p.anchor_cutoff(root, rows), np.quantile(numbers, .9))
            with self.assertRaises(ValueError):
                p.anchor_cutoff(root, rows[2:])

    def test_missing_or_mutated_file_stops_advancement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = setup_run(root)[0]
            outcome = synthetic_result(first)
            folder = root/"fits"/first["key"]
            folder.mkdir(parents=True)
            c.write(root/"datasets/index.json", {str(first["unit"]["seed"]): "test"})
            for name in ("trace.npz", "checkpoint.pt", "predictions.npz"):
                file = folder/name
                file.write_bytes(b"abc")
                outcome["files"][name] = dict(bytes=3, sha256=c.sha(file))
            c.write(folder/"result.json", outcome)
            self.assertEqual(p.read_valid(root, first, deep=True), outcome)
            (folder/"checkpoint.pt").write_bytes(b"abd")
            with self.assertRaises(ValueError):
                p.read_valid(root, first, deep=True)
            with self.assertRaises(RuntimeError):
                p.seal(root, "s1")
            self.assertFalse((root/"manifests/s2.json").exists())
            self.assertFalse((root/"verified/s1.json").exists())
            self.assertEqual(len(c.read(root/"issues/s1.missing.json")), 64)
            self.assertFalse(status.artifacts(root))

    def test_seal_to_final_archive_and_status(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            first = setup_run(root)
            for t in first:
                if t["method"] == "anchor":
                    ev.save(root/"fits"/t["key"]/"trace.npz", grad_norm=np.full(2000, 5.))
            records = {}
            def synthetic_read(run, task, deep=False):
                return records.setdefault(task["key"], synthetic_result(task))
            # Mock only validated fit receipt reads. Manifests, frozen selection, report, tar and
            # hashes are real. Avoid creating thousands of empty directories in the mini archive.
            mkdir = Path.mkdir
            def compact_mkdir(path, *args, **kwargs):
                if path.parent == root/"compact"/"fits" and not (root/"fits"/path.name).exists():
                    return
                return mkdir(path, *args, **kwargs)
            with patch.object(p, "read_valid", synthetic_read):
                for stage in c.STAGES:
                    tasks = p.manifest(root, stage)
                    self.assertEqual(len(tasks), c.SIZES[stage])
                    if stage == "s3":
                        self.assertEqual(len(p.unique(tasks)), 12*16)
                    p.seal(root, stage)
                    self.assertTrue(c.read(root/"verified"/(stage+".json"))["ok"])
                    if stage == "s1":
                        self.assertEqual(p.decisions(root, "s2")["s1"]["g90"], 5.)
                    if stage == "s4":
                        self.assertEqual(p.decisions(root, "confirm"), p.decisions(root, "transfer"))
                        self.assertTrue((root/"manifests/transfer.json").exists())
                with patch.object(Path, "mkdir", compact_mkdir):
                    p.finish(root)
            self.assertLess(len(records), 1440)
            self.assertEqual(c.read(root/"complete.json")["unique"], len(records))
            self.assertTrue(status.artifacts(root))
            with tarfile.open(root/"compact.tar.gz") as archive:
                self.assertIn("compact/report.md", archive.getnames())
                self.assertIn("compact/memory.md", archive.getnames())
                self.assertNotIn("compact/checkpoint.pt", archive.getnames())
            reader = status.read
            def monitor_read(path):
                if path.name == "result.json" and path.parent.name in records:
                    return records[path.parent.name]
                return reader(path)
            registry = c.read(root/"jobs.json")
            with patch.object(status, "read", monitor_read):
                self.assertEqual(status.collect(root)["valid"], len(records))
                self.assertIn("全部完成，可回传结果", status.report(root, registry, [], [], []))
                (root/"compact/summary.csv").write_bytes(b"changed")
                self.assertFalse(status.artifacts(root))
                self.assertNotIn("全部完成，可回传结果", status.report(root, registry, [], [], []))
