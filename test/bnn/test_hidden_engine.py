"""Identities at the interface between the archived trainer and hidden-layer branches."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch

from experiments.bnn.small_n import design, engine as old
from experiments.bnn.hidden_layers import engine as e, starts


def fixture(device):
    data = design.generate("A2", "linear", 78)
    original = old.settings("A2", "linear", 78, dict(device=device))
    tr = data["train"]
    model = old.start_model(data["X"][tr], data["y"][tr], original)
    cfg = e.configuration(original, original["runtime"], "D", data)
    return data, original, model, cfg


class PairedEngine(unittest.TestCase):
    def test_default_update_and_grad_diagnostics(self):
        data, original, base, cfg = fixture("cpu")
        model = starts.build(base, "D", original)
        eps = e.eval_noise(model, cfg)
        with torch.no_grad():
            xi, q = e.sample(model, eps)
            a, b = old.diagnostic_draws(model, cfg)
            for first, second in ((xi, a), (q, b)):
                self.assertTrue(torch.equal(first, second))
        opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
        ref = torch.optim.Adam(base.parameters(), lr=cfg["train"]["lr"])
        torch.manual_seed(cfg["train_seed"])
        trace = old.updates(base, ref, cfg["train"], None, 3)
        torch.manual_seed(cfg["train_seed"])
        extra = e.generator(model, 19)
        for i in range(3):
            row = e.update(model, opt, None, cfg, extra, i+1)
            self.assertTrue(torch.equal(trace[i], row[1:3]))
            before = torch.get_rng_state()
            grads = [p.grad.clone() for p in model.parameters()]
            e.gradients(model, eps)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(all(torch.equal(g,p.grad) for g,p in zip(grads,model.parameters())))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(model.parameters(),base.parameters())))

    def test_common_coordinates_not_common_thresholds(self):
        _, original, base, cfg = fixture("cpu")
        ref = e.eval_noise(base, cfg)
        for name in ("Layer","Node"):
            model = starts.build(base, name, original)
            eps = e.eval_noise(model, cfg)
            self.assertTrue(torch.equal(ref, eps[:, :base.layout.dim]))
            self.assertEqual(torch.unique(eps[:, -model.layout.R:], dim=1).size(1), model.layout.R)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA checkpoint replay")
    def test_restore_optimizer_training_and_auxiliary_stream(self):
        _, original, model, cfg = fixture("cuda")
        previous = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, previous)
        torch.use_deterministic_algorithms(True)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
        extra = e.generator(model, 239)
        torch.manual_seed(cfg["train_seed"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"step.pt"
            e.update(model, opt, None, cfg, extra, 1)
            e.save_state(path, model, opt, extra, 1, "test")
            first = e.update(model, opt, None, cfg, extra, 2)
            target = [p.detach().clone() for p in model.parameters()]
            torch.randn(3, device="cuda", generator=extra)
            e.restore(path, model, opt, extra, 1)
            self.assertTrue(torch.equal(extra.get_state(), e.generator(model,239).get_state()))
            second = e.update(model, opt, None, cfg, extra, 2)
            np.testing.assert_array_equal(e.as_array(first), e.as_array(second))
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(target,model.parameters())))
