"""Offline pilot admission, interruption-safe registration and measured walltime limits."""
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
from unittest import TestCase, mock

from experiments.bnn.msi_bnn import common, site, slurm


def limits():
    return dict(account="example", gpu_partition="msigpu", gpu_type="h100", cpu_partition="msismall",
                gpu_cpus=6, gpu_mem_gb=48, chunk=256, concurrency=24, max_submitted=500,
                max_array=1000, available_gb=1000, available_files=100000, gpu_max_minutes=1440)


def pilot():
    return dict(gpu="H100 fixture", job="123", ok=True, tests_passed=True, cuda="12.1",
                identity=dict(revision="123", activation="abcd"), total_mb=80000, host_peak_mb=6000,
                tmp_peak_bytes=1700*site.MIB, chunk=256, steps=12,
                measured=[dict(label=k, steady_p90_s=.18 if k=="nade" else .04, steps=12, draws=500,
                               peak_gpu_mb=21000, peak_reserved_mb=25000, wall_s=12,
                               checkpoint_bytes=132000000) for k in site.LABELS])


class Budget(TestCase):
    def calculate(self, options=None, data=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return site.resources(options or limits(), data or pilot())

    def test_measured_resources(self):
        rc, budget = self.calculate()
        self.assertEqual(rc["gpu_model"], "H100 fixture")
        self.assertEqual(budget["jobs"], 26)
        self.assertLessEqual(budget["submitted_slots"], 500)
        self.assertGreaterEqual(rc["shards"]["s1"], 24)
        self.assertLess(rc["minutes"]["s1"], rc["minutes"]["s2"])
        self.assertIn("--tmp=4G", rc["gpu_extra"])
        self.assertLess(budget["optimistic_compute_gpu_hours"], budget["conservative_full_gpu_hours"])
        self.assertGreater(budget["reserve_gib"], 380)
        self.assertEqual(len(slurm.plan(rc)), 26)
        self.assertEqual(sum(common.SIZES.values()), budget["max_logical_fits"])
        # Tight walltime must split slow stages without reducing the statistical budget.
        small = dict(limits(), gpu_max_minutes=18, max_submitted=5000)
        narrower, report = self.calculate(small)
        self.assertGreater(narrower["shards"]["s2"], rc["shards"]["s2"])
        self.assertEqual(1440, report["max_logical_fits"])
        self.assertLessEqual(max(narrower["retry_minutes"].values()), 18)

    def test_incomplete_and_infeasible(self):
        for mod in [dict(available_gb=1), dict(available_files=1), dict(max_submitted=20),
                    dict(gpu_max_minutes=1), dict(gpu_mem_gb=7)]:
            with self.assertRaises(ValueError):
                self.calculate(dict(limits(), **mod))
        for mod in [dict(tests_passed=False), dict(total_mb=30000), dict(measured=[]),
                    dict(chunk=5), dict(cuda=None)]:
            with self.assertRaises(ValueError):
                self.calculate(data=dict(pilot(), **mod))

    def test_idempotent_pilot_then_failed_retry(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(site, "stamp", return_value={"revision":"123","activation":"abcd"}), \
                mock.patch.object(slurm, "sbatch", side_effect=["123", "124"]) as submit:
            root = Path(d)
            base = root / "pilot"
            base.mkdir()
            site.submit_pilot(root, limits())
            self.assertIn("--parsable", submit.call_args.args[0])
            self.assertIn("--gres=gpu:h100:1", submit.call_args.args[0])
            first = site.current(base)
            with mock.patch.object(site.status, "query", return_value=([{"state":"PENDING"}], [], [])):
                site.submit_pilot(root, limits())
            self.assertEqual(1, submit.call_count)
            with mock.patch.object(site.status, "query", return_value=([], [{"state":"FAILED"}], [])):
                site.submit_pilot(root, limits())
            self.assertNotEqual(site.current(base), first)
            self.assertEqual(["123","124"], (base/"jobs.txt").read_text().splitlines())
            self.assertEqual(2, submit.call_count)

    def test_ambiguous_submission_reconciled(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(site, "stamp", return_value={"revision":"123","activation":"abcd"}), \
                mock.patch.object(slurm, "sbatch", side_effect=subprocess.TimeoutExpired("sbatch", 1)) as submit:
            root = Path(d)
            base = root / "pilot"
            base.mkdir()
            with self.assertRaises(subprocess.TimeoutExpired):
                site.submit_pilot(root, limits())
            with mock.patch.object(site.status, "query", return_value=([{"id":"123", "state":"PENDING"}], [], [])):
                site.submit_pilot(root, limits())
            self.assertEqual(1, submit.call_count)
            self.assertEqual(["123"], (base/"jobs.txt").read_text().splitlines())

    def test_budget_requires_final_accounting_and_immutable_receipt(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(site, "stamp", return_value={"revision":"123","activation":"abcd"}):
            root = Path(d)
            base = root / "pilot"
            folder = base / "trial"
            folder.mkdir(parents=True)
            site.emit(base / "current", str(folder.resolve()))
            site.register(base, folder, "123")
            common.write(folder / "pilot.json", pilot())
            with mock.patch.object(site.status, "query", return_value=([], [], [])):
                with self.assertRaises(RuntimeError):
                    site.budget(root, limits())
            self.assertFalse((root / "resources.json").exists())
            with mock.patch.object(site.status, "query", return_value=([], [{"state":"COMPLETED","reason":"0:0"}], [])):
                site.budget(root, limits())
                site.budget(root, limits())
            self.assertEqual(common.read(root/"resources.json")["pilot_id"], "123")
