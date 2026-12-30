"""The CPU cohort trains and replays without opening a GPU or a B truth file."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.bnn.rwf_gating import design as d, engine, pipeline


class CPUWorker(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        for backend in (torch.backends.cuda.matmul, torch.backends.cudnn):
            self.addCleanup(setattr, backend, "allow_tf32", backend.allow_tf32)
        self.enterContext(patch.dict(os.environ, SLURM_JOB_ID="123", SLURM_JOB_PARTITION="cpu",
                          SLURM_CPUS_PER_TASK="1", MKL_CBWR="AVX2", ATEN_CPU_CAPABILITY="avx2",
                          CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                          OPENBLAS_NUM_THREADS="1"))
        self.enterContext(patch.object(torch, "get_num_interop_threads", return_value=1))
        self.enterContext(patch.object(engine, "CPU", True))
        self.enterContext(patch.object(pipeline, "CPU", True))
        self.enterContext(patch.object(engine, "configure_cuda", side_effect=AssertionError))
        self.enterContext(patch.object(torch.cuda, "is_available", side_effect=AssertionError))
        self.cfg = d.config(d.osc(), "R0", "G0")
        rng = np.random.default_rng(d.PILOT)
        self.small = {k: rng.normal(size=shape).astype("float32") for k, shape in
                      dict(x=(24,200), y=(24,), xa=(6,200), ya=(6,), xb=(8,200)).items()}

    def test_allocation_device_and_shape_checks(self):
        with patch.object(pipeline, "read", return_value=dict(cpu_partition="cpu", worker_cpus=1)):
            pipeline._check_worker()
            for change in (dict(MKL_CBWR="AUTO"), dict(SLURM_CPUS_PER_TASK="6"),
                           dict(CUDA_VISIBLE_DEVICES="0"), dict(OMP_NUM_THREADS="4")):
                with patch.dict(os.environ, change), self.assertRaisesRegex(ValueError, "CPU training"):
                    pipeline._check_worker()
        data = dict(x=torch.empty(4000, 200), y=torch.empty(4000), xa=torch.empty(1000, 200),
                    ya=torch.empty(1000), xb=torch.empty(1000, 200))
        with patch.object(engine, "_run") as run:
            engine.fit(self.cfg, 9100, data)
            self.assertEqual(run.call_args.args[-1], torch.device("cpu"))
            self.assertEqual(torch.get_num_threads(), 1)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            with self.assertRaises(ValueError):
                engine.fit(self.cfg, 9100, dict(data, b=torch.empty(1000)))
        for cpu, device in ((True, "cuda"), (False, "cpu")):
            with patch.object(engine, "CPU", cpu), self.assertRaisesRegex(ValueError, "Cannot mix"):
                engine._run(self.cfg, 9100, data, None, False, torch.device(device))
            with patch.object(engine, "CPU", cpu), self.assertRaisesRegex(ValueError, "Cannot mix"):
                engine.interactions(self.cfg, {}, None, None, device=device)

    def test_reference_and_replay_on_allocated_cpu(self):
        beats = []
        meta, arrays = engine._run(self.cfg, d.PILOT, self.small, beats.append, True, engine._device())
        self.assertEqual((meta["device"], meta["cpu_threads"], meta["mkl_cbwr"]), ("cpu", 1, "AVX2"))
        self.assertTrue(meta["cpu_model"])
        self.assertEqual((meta["peak_gpu_mb"], meta["peak_reserved_mb"]), (0., 0.))
        self.assertEqual([b["step"] for b in beats], list(range(13)))
        if sys.platform.startswith("linux") or meta["peak_rss_mb"] is not None:
            self.assertGreater(meta["peak_rss_mb"], 0.)
            self.assertGreaterEqual(meta["peak_rss_mb"], max(b["peak_rss_mb"] for b in beats))
        self.assertTrue(meta["audit"]["final_reference"])
        self.assertEqual(meta["audit"]["verified_steps"], [3, 4, 6, 7, 12])
        xb = self.small["xb"]
        corners = engine.interactions(self.cfg, arrays, xb, xb[:,4:10], pilot=True)
        self.assertEqual(tuple(corners), d.PILOT_DIFF)
        np.testing.assert_allclose(corners[12][:,0,0], arrays["final_b"], rtol=2.e-5, atol=2.e-5)

    def test_heartbeat_and_numerical_failure_record(self):
        beats = []
        # Isolate the 25-update heartbeat from the denser probe schedule.
        updates = [("", .2, 1., {})]*25 + [("nonfinite_gradient", .2, None, {})]
        with (patch.object(engine.reference, "_check_shapes"),
              patch.object(engine, "advance", side_effect=updates),
              patch.object(engine, "checkpoints", return_value=[0, 50, 2000])):
            meta, arrays = engine.fit(self.cfg, 9100, self.small, beats.append)
            self.assertEqual([b["step"] for b in beats], [0, 1, 25])
            self.assertEqual((meta["steps"], meta["failure_step"], meta["draws"]), (25, 26, 0))
            self.assertEqual(meta["numeric_failure"], "nonfinite_gradient")
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                pipeline.store_fit(dest, d.tasks()[0], meta, arrays)
                self.assertEqual({p.name for p in dest.iterdir()}, pipeline.FILES)
                with np.load(dest/"xi.npz") as xi:
                    self.assertEqual(xi.files, [])


if __name__ == "__main__":
    unittest.main()
