"""Training step with the archived draw order and a separate 32-draw identity check."""
import math
import torch

from ..hidden_layers import engine as h
from . import conditional
from .diagnostics import split_error

from Python.bnn.model import Decoder


class _Thresholds(torch.autograd.Function):
    """Fixed 20/40 repeats without a synchronizing index sort on every backward.

    PyTorch 2.2 deterministic CUDA index_select sums a full warp by halving,
    then residual indices in order. The input block has only residual indices.
    Matched on gradients, archived training traces and posterior draws.
    """
    @staticmethod
    def forward(ctx, tau, indices):
        return tau.index_select(1, indices)

    @staticmethod
    def backward(ctx, g):
        v = g[:,20:52]
        for stride in (16, 8, 4, 2, 1):
            v = v[:,:stride]+v[:,stride:]
        a = sum(g[:,1:20].unbind(1),g[:,0])
        b = sum(g[:,52:].unbind(1),v[:,0])
        return torch.stack((a,b),1), None


class PairedDecoder(Decoder):
    def events(self, xi):
        j = self.layout.J
        v, tau = xi[:, j:j+60], xi[:, j+60:]
        m = v - _Thresholds.apply(tau, self.thresholds)
        active = m > 0
        edge = torch.finfo(m.dtype).eps
        x = m.clamp(edge, 1-edge)
        g = torch.sigmoid(1. / (1.-x) - 1. / x)
        return dict(margin=m, active=active, gate=torch.where(active & (m < 1),g,(m >= 1).to(m)))


def accelerate(model):
    original = model.decoder
    assert original.gate_type == "smooth_step" and original.gate_scale == 1 and model.X.dtype==torch.float32
    assert model.layout.r == (1,)*20+(2,)*40 and model.layout.dim == 923
    model.decoder = PairedDecoder(model.layout, 1., original.slab, gate_type="smooth_step").to(model.X.device)
    return model


NAMES = ("elbo", "norm", "ll", "kl", "connected", "B", "V", "V_intercept", "V_shape", "R")


def gradient(model, eps, t):
    xi, logq = h.sample(model, eps)
    xi, logq = conditional.transform(model, xi, logq, t)
    y = model.y
    pred = model.decoder(model.X, xi)
    ll = -.5*((y[None, :]-pred).square().sum(1)/model.sigma2 +
              y.numel()*torch.log(2*torch.pi*model.sigma2))
    prior = model.log_prior(xi)
    obj = (ll+prior-logq).mean()
    (-obj).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    with torch.no_grad():
        k = h.count(model.decoder.events(xi)["active"])
        stats = torch.stack((obj, norm, ll.mean(), (logq-prior).mean(), k))
        return torch.cat((stats.double(), split_error(pred.double(), y.double())))


class Captured:
    """Random draws, Adam and all diagnostics are outside graph capture."""
    def __init__(self, model, cp):
        self.model = model
        self.noise = model.X.new_zeros((32, model.layout.dim))
        self.t = torch.zeros((),device=model.X.device,dtype=torch.float64) if cp else 1.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.zero_grad(set_to_none=True)
                gradient(model, self.noise, self.t)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        model.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = gradient(model, self.noise, self.t)
        self.grads = [p.grad for p in model.parameters()]
        assert all(g is not None for g in self.grads)

    def bind(self):
        for p,g in zip(self.model.parameters(),self.grads):
            p.grad = g

    def __call__(self, step):
        self.noise.normal_()
        if torch.is_tensor(self.t):
            self.t.fill_(conditional.progress(step))
        self.graph.replay()
        return self.out


def validate(trace, n):
    import numpy as np
    if not np.isfinite(trace).all():
        raise FloatingPointError(f"Nonfinite update {np.where(~np.isfinite(trace))[0][0]+1}")
    obj, norm, ll, kl, k, b, v, vi, vs, r = trace[:, :len(NAMES)].T
    expected = -.5*n*(math.log(2*math.pi)+r)
    np.testing.assert_allclose(b+v,r,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(vi+vs,v,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(ll,expected,rtol=2e-6,atol=.0003)
    np.testing.assert_allclose(obj,expected-kl,rtol=5e-6,atol=.001)
    return float(abs(obj-expected+kl).max())
