from collections import OrderedDict
from pathlib import Path
from . import experiment_config as base

SEEDS = list(range(561, 581))
ACTIVE = 10
TRAIN_FRAC = 0.80
MLP_HIDDEN_DIMS = (20, 20)
SHALLOW_HIDDEN_DIMS = (20,)
TARGET_SIGNAL_SD = 1.5
X_LOW = -2.5
X_HIGH = 2.5

REGIMES = OrderedDict([
    ("baseline", dict(
        n=5000, p=200, sigma2=1.0, label="Baseline",
        dgp="fixed_sine_interaction", fit_mode="mlp",
    )),
    ("low_snr", dict(
        n=5000, p=200, sigma2=4.0, label="Low SNR",
        dgp="fixed_sine_interaction", fit_mode="mlp",
    )),
    ("moderate_sparsity", dict(
        n=5000, p=50, sigma2=1.0, label="Moderate sparsity",
        dgp="fixed_sine_interaction", fit_mode="mlp",
    )),
    ("high_dimensional", dict(
        n=5000, p=4000, sigma2=1.0, label="High dimensional",
        dgp="fixed_sine_interaction", fit_mode="mlp",
    )),
    ("paired_product_0924", dict(
        n=5000, p=200, sigma2=1.0, label="Paired-product simulator",
        dgp="paired_product_0924", fit_mode="mlp",
    )),
    ("shallow_predictor", dict(
        n=5000, p=100, sigma2=1.0, label="Shallow predictor selection",
        dgp="fixed_sine_interaction", fit_mode="predictor",
    )),
])

METHODS_BY_REGIME = {regime: ["DSS-LVR"] for regime in REGIMES}
DSS_LR = 3e-4

CI_LEVEL = 0.95
RESULT_ROOT = Path("data/bnn/final_mlp")

REPORT_METRICS = (
    "tpr", "fpr", "accuracy", "mse", "r2",
    "dparam", "network_density", "path_density", "time_min",
)

N_PLANNED = sum(len(SEEDS) * len(METHODS_BY_REGIME[r]) for r in REGIMES)

