"""Full-batch natural ELBO with paired base draws and resumable Adam."""
from pathlib import Path
import random

import numpy as np
import torch

from ..hidden_layers import engine as h
from ..fit import fingerprint
from . import model


def base_noise(net, seed, evaluation=False):
    # Match the entire original Gaussian vector, even though A precedes V.
    prefix = net.layout.blocks[-1][0].stop
    main = h.generator(net, 400000 + seed) if evaluation else None
    extra = h.generator(net, (8300000 if evaluation else 8200000) + seed)

    def draw(count):
        noise = torch.randn(count, net.layout.dim-net.layout.J+prefix,
                            device=net.X.device, generator=main)
        if net.layout.J == prefix:
            return noise
        a = torch.randn(count, net.layout.J-prefix, device=net.X.device, generator=extra)
        return torch.cat((noise[:, :prefix], a, noise[:, prefix:]), dim=1)

    return draw, extra


@torch.no_grad()
def readout(net, seed):
    draw, _ = base_noise(net, seed, True)
    eps = draw(500)
    # A common 500-draw readout at both budgets. Avoid a giant MADE activation.
    size = 500 if net.layout.dim < 6000 else 32
    return torch.cat([h.sample(net, e)[0].cpu() for e in eps.split(size)])


class Gradient:
    """Only deterministic forward, backward and global norm clipping are captured."""
    def __init__(self, net):
        self.net = net
        self.buffer = net.X.new_zeros(32, net.layout.dim)
        if net.X.is_cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.run()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.out = self.run()

    def run(self):
        net = self.net
        net.zero_grad(set_to_none=True)
        xi, log_q = h.sample(net, self.buffer)
        ll = net.log_likelihood(xi)
        prior = net.log_prior(xi)
        objective = (ll+prior-log_q).mean()
        (-objective).backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        with torch.no_grad():
            return torch.stack((objective, norm, ll.mean(), (log_q-prior).mean()))

    def __call__(self, eps):
        self.buffer.copy_(eps)
        if not self.net.X.is_cuda:
            return self.run()
        self.graph.replay()
        return self.out


def rng(net):
    return torch.cuda.get_rng_state(net.X.device) if net.X.is_cuda else torch.get_rng_state()


def save(path, run, meta, draws, trace):
    """Every persistent model and optimizer tensor, plus all random streams."""
    state = np.random.get_state()
    obj = dict(info=meta, state=run.net.state_dict(), optimizer=run.opt.state_dict(),
               cpu=torch.get_rng_state(), device_rng=rng(run.net), extra=run.extra.get_state(),
               python=random.getstate(), numpy=(state[0], state[1].tolist(), *state[2:]),
               draws=draws, trace=trace.cpu().clone())
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)


class Run:
    """The training interface accepts no test rows, labels of shapes or true supports."""
    def __init__(self, x, y, seed, width, g=None, energy=0., device="cuda", restore=None):
        self.net = net = model.initialize(x, y, seed, width, g, energy, device)
        self.seed = seed
        self.draw, self.extra = base_noise(net, seed)
        options = dict(fused=True) if net.X.is_cuda and hasattr(net, "g") else {}
        self.opt = torch.optim.Adam(net.parameters(), lr=.0003, **options)
        torch.manual_seed(300000+seed)
        self.step = 0
        if restore is not None:
            net.load_state_dict(restore["state"])
            self.opt.load_state_dict(restore["optimizer"])
            self.step = restore["info"]["step"]
            assert all(v["step"].item() == self.step for v in self.opt.state.values())
            random.setstate(restore["python"])
            np.random.set_state(restore["numpy"])
            torch.set_rng_state(restore["cpu"])
            if net.X.is_cuda:
                torch.cuda.set_rng_state(restore["device_rng"], net.X.device)
            self.extra.set_state(restore["extra"])
        self.gradient = Gradient(net.train())

    def advance(self, count):
        trace = self.net.X.new_empty(count, 4)
        for i in range(count):
            trace[i].copy_(self.gradient(self.draw(32)))
            self.opt.step()
        self.step += count
        if not torch.isfinite(trace).all().item():
            raise FloatingPointError(f"Nonfinite ELBO or gradient by step {self.step}")
        return trace

    def posterior(self):
        before, ext = rng(self.net), self.extra.get_state()
        xi = readout(self.net, self.seed)
        if not torch.equal(before, rng(self.net)) or not torch.equal(ext, self.extra.get_state()):
            raise RuntimeError("Readout advanced training RNG")
        if not torch.isfinite(xi).all():
            raise FloatingPointError("Nonfinite readout")
        return xi

    def signature(self):
        return dict(rng=fingerprint(rng(self.net).numpy()), extra=fingerprint(self.extra.get_state().numpy()),
                    order=fingerprint(h.as_array(self.net.flow.orderings)))
