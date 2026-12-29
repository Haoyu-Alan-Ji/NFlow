"""Exercise the CPU dispatch and its paired readout without any production data."""
import os
import sys
import unittest
from unittest.mock import patch

import torch

from experiments.bnn.u_init import design, engine


class CpuEngine(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", torch.backends.cuda.matmul.allow_tf32)
        self.addCleanup(setattr, torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
        torch.set_num_threads(1)

    def test_cpu_dispatch_with_no_cuda_fallback(self):
        cfg = design.osc()
        data = dict(x=torch.empty(4000, 200), y=torch.empty(4000), xa=torch.empty(1000, 200),
                    ya=torch.empty(1000), xb=torch.empty(1000, 200))
        with (patch.object(engine, "CPU", True), patch.dict(os.environ, SLURM_CPUS_PER_TASK="1"),
              patch.object(torch, "get_num_interop_threads", return_value=1),
              patch.object(engine, "configure_cuda", side_effect=AssertionError), patch.object(engine, "_run") as run):
            engine.fit(cfg, 8100, data, None, {}, False)
            self.assertEqual(run.call_args.args[-1], torch.device("cpu"))
            self.assertEqual(torch.get_num_threads(), 1)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            with self.assertRaises(ValueError):
                engine.fit(cfg, 8100, dict(data, y=data["y"][:-1]), None, {}, False)
        for cpu, device in ((True, "cuda"), (False, "cpu")):
            with patch.object(engine, "CPU", cpu), self.assertRaisesRegex(ValueError, "Cannot mix"):
                engine._run(cfg, 8100, data, None, {}, False, torch.device(device))

    def test_allocation_and_pilot_telemetry(self):
        with patch.dict(os.environ, SLURM_CPUS_PER_TASK="0"), self.assertRaises(RuntimeError):
            engine._configure_cpu()
        g = torch.Generator().manual_seed(design.PILOT)
        data = dict(x=torch.randn(24, 200, generator=g), y=torch.randn(24, generator=g),
                    xa=torch.randn(6, 200, generator=g), ya=torch.randn(6, generator=g),
                    xb=torch.randn(8, 200, generator=g))
        info = dict(seed=design.PILOT, marginal=[0.]*200, interaction=[.1]*200,
                    edges=[[i, i+1] for i in range(10)], weights=[.1]*10)
        beats = []
        meta, samples = engine._run(design.osc(), design.PILOT, data, beats.append, info,
                                    True, torch.device("cpu"))
        self.assertEqual((meta["device"], meta["cpu_threads"], meta["peak_gpu_mb"]), ("cpu", 1, 0.))
        self.assertTrue(meta["cpu_model"])
        if sys.platform.startswith("linux") or meta["peak_rss_mb"] is not None:
            self.assertGreater(meta["peak_rss_mb"], 0.)
            self.assertGreaterEqual(meta["peak_rss_mb"], max(b["peak_rss_mb"] for b in beats))
        self.assertEqual(meta["prefix_sha"], meta["audit"]["previous_prefix"])
        self.assertEqual((beats[-1]["step"], meta["mc"], meta["draws"]), (12, 256, 500))
        self.assertEqual(samples["gates"].shape, (500, 260))
