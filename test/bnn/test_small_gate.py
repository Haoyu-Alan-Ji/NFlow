"""Smooth Step decoding, zero-warmup training and checkpoint compatibility."""
import io
import math
import unittest

import torch
from torch.testing import assert_close

from Python.bnn.model import BNN, Decoder, Layout
from Python.bnn.train import initialize, train


class SmoothGateTest(unittest.TestCase):
    def test_values_and_derivatives(self):
        layout = Layout((1, 1), 1, (1,))
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for dtype in (torch.float32, torch.float64):
                for delta in (1., .625):
                    with self.subTest(device=device, dtype=dtype, delta=delta):
                        dec = Decoder(layout, delta, gate_type="smooth_step").to(device)
                        fractions = [-1, 0, torch.finfo(dtype).tiny, .25, .5, .75, 1, 2]
                        m = torch.tensor(fractions, device=device, dtype=dtype) * delta
                        xi = torch.zeros(len(m), layout.dim, device=device, dtype=dtype)
                        xi[:, layout.J] = m
                        out = dec.events(xi.requires_grad_())
                        a = 1 / (1 + math.exp(8/3))
                        assert_close(out["gate"][:, 0], m.new_tensor([0, 0, 0, a, .5, 1-a, 1, 1]))
                        assert_close(out["active"][:, 0], m > 0)
                        grad, = torch.autograd.grad(out["gate"].sum(), xi)
                        slope = a * (1-a) * (16 + 16/9)
                        expected = m.new_tensor([0, 0, 0, slope, 2, slope, 0, 0]) / delta
                        assert_close(grad[:, layout.J], expected)
                        assert_close(grad[:, -1], -expected)

    def test_three_outgoing_gates_and_strict_events(self):
        layout = Layout((1, 1, 1, 1), 2, (1, 2, 2))
        dec = Decoder(layout, gate_type="smooth_step")
        xi = torch.zeros(3, layout.dim)
        for w, _ in layout.blocks:
            xi[:, w] = 1.
        xi[:, layout.J:layout.J+3] = .5
        xi[1, layout.J] = .001  # numerically zero gate, structurally active
        xi[2, layout.J] = 0
        assert_close(dec(torch.ones(1, 1), xi)[:, 0], torch.tensor([.125, 0, 0]))
        assert_close(dec.paths(xi), torch.tensor([1., 1., 0.]))

    def test_no_warmup_and_restore(self):
        layout = Layout((2, 2, 2, 1), 2, (1, 1, 2, 2, 2, 2))
        model = initialize(torch.eye(2), torch.tensor([1., -1.]), layout, 31,
                           gate_type="smooth_step", gate_scale=.75, flow_hidden_units=8)
        forced = []

        def record(module, args, kwargs):
            forced.append(args[2] if len(args) > 2 else kwargs.get("force_all_on", False))

        with model.decoder.register_forward_pre_hook(record, with_kwargs=True):
            xi, _, _ = train(model, epochs=4, warmup=0, train_draws=32,
                             final_draws=16, lr=.0003, grad_clip=5.)
        self.assertEqual(forced, [False] * 4)
        stream = io.BytesIO()
        model.save(stream)
        stream.seek(0)
        restored = BNN.load(stream)
        self.assertEqual(restored.decoder.gate_type, "smooth_step")
        self.assertEqual(restored.decoder.gate_scale, .75)
        self.assertEqual(restored.layout.widths, layout.widths)
        points = torch.tensor([[0., 1.], [-.25, .6], [1., -2.]])
        assert_close(restored.decoder(points, xi), model.decoder(points, xi), rtol=0, atol=0)
        assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    def test_legacy_checkpoint_defaults_to_normalized_requ(self):
        layout = Layout((1, 1), 1, (1,))
        model = BNN(torch.ones(1, 1), torch.zeros(1), layout, flow_hidden_units=8, gate_scale=.5)
        del model.options["gate_type"]  # reproduce the old checkpoint format
        stream = io.BytesIO()
        model.save(stream)
        stream.seek(0)
        old = BNN.load(stream)
        self.assertEqual(old.decoder.gate_type, "normalized_requ")
        xi = torch.tensor([[1., 2., .5, 0.]])
        assert_close(old.decoder(old.X, xi), torch.tensor([[2.]]))
        with self.assertRaises(ValueError):
            Decoder(layout, gate_type="unknown")
        with self.assertRaises(ValueError):
            Decoder(layout, gate_type="smooth_step", gate_scale=0.)
