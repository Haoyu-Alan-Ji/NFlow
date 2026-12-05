from collections import OrderedDict

# Common replicate design
SEEDS = list(range(400, 410))
SIGMA2 = 1.0
TARGET_SIGNAL_SD = 1.5
X_LOW = -2.5
X_HIGH = 2.5
EXTRA_SCALE = 0.5
N_INTERACTIONS = 2
N_QUADRATIC = 2

# Five prespecified simulator conditions screened in Stage A.
CONDITIONS = OrderedDict([
    ("relu", dict(activation="relu", n_interactions=0, n_quadratic=0)),
    ("relu_interaction", dict(activation="relu", n_interactions=N_INTERACTIONS, n_quadratic=0)),
    ("relu_quadratic", dict(activation="relu", n_interactions=0, n_quadratic=N_QUADRATIC)),
    ("trig", dict(activation="trig", n_interactions=0, n_quadratic=0)),
    ("trig_interaction", dict(activation="trig", n_interactions=N_INTERACTIONS, n_quadratic=0)),
])
CONDITION_LABELS = {
    "relu": "ReLU",
    "relu_interaction": "ReLU + interaction",
    "relu_quadratic": "ReLU + quadratic",
    "trig": "Trigonometric",
    "trig_interaction": "Trigonometric + interaction",
}

# Stage A: multilayer benchmark
MLP_N = 5000
MLP_P = 200
MLP_ACTIVE = 10
MLP_TRAIN_FRAC = 0.80
MLP_TEACHER_UNITS = 6
MLP_FEATURES_PER_UNIT = 2
MLP_HIDDEN_DIMS = (20, 20)

# Stage B: MCMC-friendly shallow benchmark using the same simulator family.
SHALLOW_N = 240
SHALLOW_P = 6
SHALLOW_ACTIVE_IDX = (0, 3)
SHALLOW_TRAIN_FRAC = 0.60
SHALLOW_EVAL_FRAC = 0.20
SHALLOW_TEACHER_UNITS = 2
SHALLOW_FEATURES_PER_UNIT = 2
SHALLOW_FIT_UNITS = 5

# DSS-LVR fit defaults
K_FLOW = 6
FLOW_HIDDEN_UNITS = 128
FLOW_HIDDEN_LAYERS = 2
SCALE_CLIP = 2.0
IAF_ORDERING = "cyclic3"
GATE_TYPE = "normalized_requ"
GATE_SCALE = 1.0
EPOCHS = 2000
WARMUP_EPOCHS = 300
LR = 3e-4
R_TRAIN = 32
R_EVAL = 128
R_FINAL = 500
INIT_SD = 0.5
INIT_LOC_JITTER = 0.05
GRAD_CLIP = 5.0
SUPPORT_THRESHOLD = 0.5
SLAB_INIT = "auto"
SLAB_SD_RATIO = 0.1
SLAB_BIAS_SD = 0.02

# Shallow DSS-LVR fit defaults
SHALLOW_EPOCHS = 1200
SHALLOW_WARMUP_EPOCHS = 300

# In-memory MCMC reference. No draws/chains/diagnostics/logs are persisted.
MCMC_N = 6000
MCMC_BURNIN = 1000
MCMC_THIN = 1
MCMC_CHAINS = 4
MCMC_MIN_ACTIVE_DRAWS = 50

# Selection stability
KUNCHEVA_BOOTSTRAP = 2000
CI_LEVEL = 0.95
