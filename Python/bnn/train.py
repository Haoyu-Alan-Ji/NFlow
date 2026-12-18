"""Full-batch variational training with a fixed all-on warmup."""
import random
import time

import numpy as np
import torch

from .model import BNN


def initialize(X, y, layout, seed, jitter=.05, **options):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if X.is_cuda:
        torch.cuda.manual_seed_all(seed)
    model = BNN(X, y, layout, **options)
    loc = model.q0.loc
    gen = torch.Generator(device=loc.device).manual_seed(seed + 99173)
    with torch.no_grad():
        loc.add_(jitter * torch.randn(loc.shape, generator=gen, device=loc.device, dtype=loc.dtype))
    return model


def train(model, *, epochs, warmup, train_draws, final_draws, lr, grad_clip, graphs=False):
    """Return last-epoch posterior draws, training seconds and ELBO trace.

    Optionally capture the deterministic flow only.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    device = model.X.device
    if not 0 <= warmup <= epochs or epochs < 1:
        raise ValueError("Invalid training budget")
    if graphs and device.type != "cuda":
        raise ValueError("Graph replay needs CUDA")
    model.train()
    trace = model.X.new_empty(epochs)

    def gradients(all_on):
        opt.zero_grad(set_to_none=True)
        xi, logq = model.sample_posterior(train_draws, transform)
        ll = model.log_likelihood(xi, force_all_on=all_on)
        objective = (ll + model.log_prior(xi) - logq).mean()
        (-objective).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        return objective.detach()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    transform = None
    if graphs:
        base = model.X.new_zeros(train_draws, model.layout.dim, requires_grad=True)
        # Random draws, likelihood, threshold gradient reduction and Adam remain eager.
        transform = torch.cuda.make_graphed_callables(_FlowForward(model.flow), (base,))
    for epoch in range(epochs):
        objective = gradients(epoch < warmup)
        opt.step()
        trace[epoch].copy_(objective)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        xi, _ = model.sample_posterior(final_draws)
    return xi, seconds, trace.cpu().numpy()


class _FlowForward(torch.nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow

    def forward(self, z):
        return self.flow(z, return_logdet=True)
