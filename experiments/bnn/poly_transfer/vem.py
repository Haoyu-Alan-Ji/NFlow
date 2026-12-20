"""Gaussian Adam variational EM from Python.ratflow.mfvb, with path starts.

Original one-start public donor is the CPU reference. The resumable E step
uses the same differentiable bound and the same global clip. A fixed-shape
CUDA graph avoids rebuilding 710 backward graphs per fold and dictionary.
"""
from functools import lru_cache
import math
import inspect
import textwrap

import numpy as np
import torch

from Python.ratflow.mfvb import fit_mfvb, _fit_mfvb_vem

SETTINGS = dict(epochs=700, lr=.035, draws=0, restarts=1, slab_var=1.,
                slab_mode="em", sigma2=1., family="gaussian")


def reference(x, y):
    with torch.random.fork_rng():
        return fit_mfvb(x, y, **SETTINGS)


def _gaussian_bound():
    """Bind the original Gaussian E-step objective to device-resident EM scalars.

    Like camera_ready_hpc/vi.guarded_function, fail closed on a source change.
    The trainer nests bound() inside the restart loop and hardcodes CPU arrays.
    We expose its *same* objective, passing the closure variables explicitly.
    """
    source = inspect.getsource(_fit_mfvb_vem)
    body = source.split("        def bound():\n")[1].split("        def step():")[0]
    for token in ("math.log(pi)", "math.log1p(-pi)", "math.log(slab_v)"):
        assert body.count(token) == 1
        body = body.replace(token, token.replace("math.", "torch."))
    header = ("def original(X, y, col2, theta, pi, slab_v):\n"
              "    n, sigma2 = len(y), 1.\n"
              "    logits, means, logsd = theta.unbind()\n")
    context = dict(torch=torch, math=math)
    exec(header+textwrap.indent(textwrap.dedent(body), "    "), context)
    return context["original"]


bound = _gaussian_bound()


class Engine:
    def __init__(self, n, p, device):
        self.x = torch.zeros((n,p), dtype=torch.float64, device=device)
        self.y = self.x.new_zeros(n)
        self.c = self.x.new_zeros(p)
        self.theta = self.x.new_zeros((3,p), requires_grad=True)
        self.pi, self.slab = self.x.new_tensor(.1), self.x.new_tensor(1.)
        self.m, self.v = self.x.new_zeros((3,p)), self.x.new_zeros((3,p))
        self.i = self.x.new_zeros(())
        self.graph = None
        if self.x.is_cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.update()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.update()

    def update(self):
        obj = -bound(self.x, self.y, self.c, self.theta, self.pi, self.slab)
        g, = torch.autograd.grad(obj, self.theta)
        with torch.no_grad():
            g.mul_(torch.clamp(50./(torch.linalg.vector_norm(g.norm(dim=1))+1e-6), max=1.))
            self.i.add_(1)
            self.m.lerp_(g, .1)
            self.v.mul_(.999).addcmul_(g, g, value=.001)
            denom = self.v.sqrt() / torch.sqrt(1-.999**self.i) + 1e-8
            self.theta.add_(-SETTINGS["lr"]/(1-.9**self.i) * self.m / denom)

    @torch.no_grad()
    def initialize(self, x, y, previous):
        self.x.copy_(torch.as_tensor(x))
        self.y.copy_(torch.as_tensor(y))
        self.c.copy_(self.x.square().sum(0))
        self.pi.fill_(.1)
        self.slab.fill_(1.)
        self.theta[0].fill_(math.log(.1/.9))
        self.theta[1].zero_()
        self.theta[2].copy_(-.5*torch.log(self.c+1.))
        if previous is not None:
            old = torch.as_tensor(previous["theta"])
            self.theta[:, :old.size(1)].copy_(old)
            self.pi.fill_(previous["pi_hat"])
            self.slab.fill_(previous["slab_prior_var"])
        self.m.zero_()
        self.v.zero_()
        self.i.zero_()

    @torch.no_grad()
    def maximize(self):
        phi = self.theta[0].sigmoid()
        var = (2*self.theta[2].clamp(-8, 4)).exp()
        self.pi.copy_(phi.mean().clamp(1e-9,1-1e-9))
        self.slab.copy_(((phi*(self.theta[1].square()+var)).sum() /
                         phi.sum().clamp_min(1e-12)).clamp_min(1e-9))

    def fit(self, x, y, previous):
        self.initialize(x, y, previous)
        step = self.update if self.graph is None else self.graph.replay
        for epoch in range(1, 711):
            step()
            if epoch <= 700 and (epoch%24 == 0 or epoch == 700):
                self.maximize()
        with torch.no_grad():
            neg = -bound(self.x, self.y, self.c, self.theta, self.pi, self.slab).item()
            theta = self.theta.cpu().numpy().copy()
            if not np.isfinite(neg) or not np.isfinite(theta).all() or self.i.item() != 710:
                raise FloatingPointError("Gaussian EM")
            return dict(theta=theta, pip=self.theta[0].sigmoid().cpu().numpy(),
                        mean_active=theta[1], sd_active=np.exp(theta[2].clip(-8,4)),
                        pi_hat=self.pi.item(), slab_prior_var=self.slab.item(),
                        neg_elbo_bound=neg)


@lru_cache(maxsize=16)
def engine(n, p, device):
    return Engine(n, p, device)


def fit(x, y, previous=None, device="cuda"):
    if device == "cpu" and previous is None:
        result = reference(x, y)
        phi = result["pip"]
        result["theta"] = np.stack((np.log(phi/(1.-phi)), result["mean_active"],
                                     np.log(result["sd_active"])))
        return result
    return engine(*x.shape, device).fit(x, y, previous)
