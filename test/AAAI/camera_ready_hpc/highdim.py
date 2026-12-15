"""Readout helpers for the stored seed-400 logistic fits."""
import hashlib
import sys

import torch

from seed400_paths import PREFLIGHT, ROOT

sys.path.insert(0, str(PREFLIGHT / "config"))
from vi_fit import archive_source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def readout(model, n, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        z, _ = model.sample_posterior(n)
        decoded = model.generative_model.decode(z)
    return decoded["beta_hard"], decoded["active"].bool()
