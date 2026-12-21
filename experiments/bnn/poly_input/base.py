"""Fixed comparisons, paired seeds and read-only access to the 6.2 archive."""
from pathlib import Path

import numpy as np

from ..fit import ROOT, fingerprint
from ..run import read
from ..component_transfer import base as previous
from ..poly_transfer import basis, design

BASE = "d2584234bdaf261bfb925cfcaefeb340a41b56f9"
HERE = Path(__file__).resolve().parent
DATA = ROOT / "data/bnn/poly_input"
RESULTS = ROOT / "results/bnn/poly_input"
FIGURES = ROOT / "figures/bnn/poly_input"
ENVS = (("sin_product", 2000, 20), ("mixed", 2000, 20),
        ("product", 100, 20), ("square", 2000, 64))
SEEDS = tuple(range(32001, 32020, 2))
BOOT = 6394711
BUDGETS = (1000, 2000)


def cases():
    for shape, n, width in ENVS:
        for seed in SEEDS:
            yield ("formal", shape, seed, n), width


def folder(case):
    stage, shape, seed, n = case
    return DATA/stage/shape/str(seed)/str(n)


def inputs(case):
    """Check data and fold identity without re-fitting or writing to the old study."""
    import json
    _, shape, seed, n = case
    root = previous.folder(case)
    data = read(root/"data.npz")
    ref = design.generate(shape, seed, n)
    ref["fold"] = basis.folds(n, seed)
    for k, v in ref.items():
        np.testing.assert_array_equal(data[k], v)
    tr = data["train"]
    x, y = data["X"][tr], data["y"][tr].astype(float)
    rec = read(root/"poly"/"teacher.npz")
    cfg = json.loads(rec["config"])
    if cfg["fingerprint"] != fingerprint(x, y, data["fold"]) or cfg["seed"] != seed:
        raise ValueError("MFVB archive does not match the training split or folds")
    if len(rec["beta"]):
        np.testing.assert_allclose(rec["beta"], rec["pip"]*rec["mean_active"], atol=1e-12)
    return data, x, y, basis.Teacher.load(rec), rec
