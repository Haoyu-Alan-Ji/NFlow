"""Compare masked Adam with separate Adam groups, including state and exit."""
from copy import deepcopy
import unittest

import torch

from Python.bnn.model import BNN, Layout
from experiments.bnn.recovery import rates


def toy():
    layout = Layout((3, 4, 2, 1), 2, (1,)*3 + (2,)*6)
    return BNN(torch.randn(8, 3), torch.randn(8), layout, K_flow=2,
               flow_hidden_layers=1, flow_hidden_units=8, gate_type="smooth_step")


class LearningRates(unittest.TestCase):
    def test_coordinates(self):
        layout = Layout((20, 20, 20, 1), 2, (1,)*20 + (2,)*40)
        gate, scale, other = rates.masks(layout)
        self.assertEqual([m.sum().item() for m in (gate, scale, other)], [82, 820, 944])
        self.assertTrue(torch.all(gate.int() + scale + other == 1))
        for row in (0, 1):
            self.assertEqual(gate[row].nonzero().flatten().tolist(), [*range(881, 921), 922])
        self.assertFalse(scale[0].any())
        self.assertEqual(scale[1].nonzero().flatten().tolist(),
                         [*range(1,401), *range(421,821), *range(841,861)])
        with self.assertRaises(ValueError):
            rates.masks(Layout((2, 2, 1), 3, (1, 1, 2, 3)))

    def test_multipliers(self):
        for scheme, target in [("base", (1, 1, 1)), ("global", (.25, .25, .25)),
                               ("gate", (.25, 1, 1)), ("scale", (1, .25, 1)),
                               ("both", (.25, .25, 1)), ("gradual", (.25, .25, 1))]:
            for step in (1, 40, 41, 80, 119, 120, 121, 1000):
                expected = target if step <= 120 else (1, 1, 1)
                if scheme == "gradual" and 40 < step <= 120:
                    ramp = (step - 40) * (3 / 320) + .25
                    expected = (ramp, ramp, 1.)
                self.assertEqual(rates.multipliers(scheme, step), expected)
        with self.assertRaises(ValueError):
            rates.multipliers("gradual", 0)
        with self.assertRaises(ValueError):
            rates.multipliers("other", 1)

    def test_base_matches_unmodified_clipped_adam(self):
        torch.manual_seed(46)
        model = toy()
        reference = deepcopy(model)
        schedule = rates.Schedule(model, "base")
        opts = [torch.optim.Adam(m.parameters(), lr=.0003) for m in (model, reference)]
        for step in range(1, 5):
            state = torch.get_rng_state()
            for m, opt in zip((model, reference), opts):
                torch.set_rng_state(state)
                opt.zero_grad(set_to_none=True)
                (-m.elbo_draws(32)["elbo"].mean()).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.)
                if m is model:
                    after_draws = torch.get_rng_state()
                    metrics = schedule.step(opt, step)
                    self.assertTrue(torch.equal(after_draws, torch.get_rng_state()))
                    self.assertEqual(metrics.shape, (len(rates.COLUMNS),))
                    self.assertFalse(metrics.requires_grad)
                else:
                    opt.step()
            for p, q in zip(model.parameters(), reference.parameters()):
                self.assertTrue(torch.equal(p, q))

    def test_split_adam_reference(self):
        # A separate optimizer physically packs q0 by role. Offsets are for
        # the toy network, independent of the study mask implementation.
        for scheme in rates.SCHEMES:
            with self.subTest(scheme=scheme):
                torch.manual_seed(310)
                model = toy()
                schedule = rates.Schedule(model, scheme)
                lr = .0003
                opt = torch.optim.Adam(model.parameters(), lr=lr)
                q0 = [model.q0.loc, model.q0.raw_log_scale]
                flow = list(model.flow.parameters())
                dim = 40  # 29 raw parameters + 9 V + 2 thresholds
                self.assertEqual(model.layout.dim, dim)
                gate = [*range(32,38),39]
                gate += [i+dim for i in gate]
                scale = [dim+i for i in (*range(1,13), *range(17,25),27,28)]
                other = sorted(set(range(2*dim))-set(gate)-set(scale))
                idx = [torch.tensor(x) for x in (gate, scale, other)]

                def pack(params):
                    q = torch.cat(params[:2])
                    return [q[ids] for ids in idx] + [torch.cat([p.flatten() for p in params[2:]])]

                parts = [torch.nn.Parameter(x.detach().clone()) for x in pack(q0+flow)]
                ref = torch.optim.Adam([dict(params=[p]) for p in parts], lr=lr)
                for step in range(1, 124):
                    previous = [p.detach().clone() for p in parts]
                    for p in q0+flow:
                        p.grad = torch.randn_like(p)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    grads = pack([p.grad for p in q0+flow])
                    gate_lr, weight_lr, rest = rates.multipliers(scheme, step)
                    factors = (gate_lr, weight_lr, rest, rest)
                    for group, p, g, factor in zip(ref.param_groups, parts, grads, factors):
                        p.grad = g
                        group["lr"] = lr*factor
                    stats = schedule.step(opt, step)
                    ref.step()
                    self.assertEqual(opt.param_groups[0]["lr"], lr)
                    if step not in (1, 2, 16, 40, 41, 80, 119, 120, 121, 123):
                        continue
                    for actual, target in zip(pack(q0+flow), parts):
                        torch.testing.assert_close(actual, target, rtol=0., atol=0.)
                    for key in ("exp_avg", "exp_avg_sq"):
                        moments = pack([opt.state[p][key] for p in q0+flow])
                        for actual, target in zip(moments, parts):
                            self.assertTrue(torch.equal(actual, ref.state[target][key]))
                    torch.testing.assert_close(stats[:3], stats.new_tensor(factors[:3]))
                    norms = torch.stack([(p-v).norm() for p, v in zip(parts, previous)])
                    torch.testing.assert_close(stats[3:], norms, rtol=1e-6, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
