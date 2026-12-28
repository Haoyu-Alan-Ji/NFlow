"""Physical designs for Full. A logical label, search stage or end step never changes a model ID."""
import hashlib
import json
import math


HIGH, OSC, SCALE = "high_p1000_r0_w1", "osc_p200_r0_w2", "high_p4000_r0_w1"
P = {HIGH: 1000, OSC: 200, SCALE: 4000}
DEV, CONFIRM = (7200, 7210, 7220), tuple(range(7300, 7400, 10))
SHORT, TRANSFER, PILOT = (7400,), (7410, 7420), 7500
SEEDS = {"dev": DEV, "confirm": CONFIRM, "short": SHORT, "transfer": TRANSFER}
STAGES = ("s1", "s2a", "s2b", "ext4", "ext8", "confirm", "long", "transfer", "final")
BRANCHES = tuple((scene, depth) for scene in (HIGH, OSC) for depth in (2, 3))
NETWORKS = ((20, 20), (20, 40), (20, 20, 20), (40, 40), (40, 40, 40))
BASE_LR = 3e-4
RATES = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, BASE_LR)


def config(scenario, hidden=(20, 20), warmup=225, policy="fixed", lr=BASE_LR,
           jitter=.05, delta=2.25, clip=40000, scale_clip=3., made=64):
    if policy not in ("fixed", "made", "window"):
        raise ValueError(f"Unknown learning-rate policy {policy}")
    cfg = dict(scenario=scenario, p=P[scenario], hidden=list(hidden), warmup=int(warmup),
               policy="fixed" if lr == BASE_LR else policy, lr=float(lr), jitter=float(jitter),
               delta=float(delta), clip=float(clip), scale_clip=float(scale_clip), made=int(made))
    raw = json.dumps(cfg, sort_keys=True, allow_nan=False, separators=(",", ":"))
    cfg["id"] = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return cfg


def change(cfg, **changes):
    args = {k: v for k, v in cfg.items() if k not in ("p", "id")}
    return config(**{**args, **changes})


def latent_dim(cfg):
    widths = [cfg["p"], *cfg["hidden"], 1]
    return sum((a + 1) * b for a, b in zip(widths, widths[1:])) + sum(widths[:-1]) + 2


def corrected_jitter(p):
    return .05 * math.sqrt(200 / p)


def s1():
    grid = []
    for scene, local, early in ((HIGH, "made", 50), (OSC, "window", 100)):
        nets = NETWORKS if scene == HIGH else NETWORKS + ((64, 64),)
        for h in nets:
            grid.extend(config(scene, h, 225, local, lr) for lr in RATES)
            grid.extend(config(scene, h, 225, "fixed", lr) for lr in (1e-5, 2e-5, 1e-4))
            grid.extend(config(scene, h, early, local, lr) for lr in (1e-4, BASE_LR))
    return grid


def s2a(cfg):
    if cfg["scenario"] == HIGH:
        return [change(cfg, warmup=w, jitter=j) for w in (25, 50, 100, 150, 225)
                for j in (.05, corrected_jitter(cfg["p"]))]
    return [change(cfg, warmup=w, delta=d) for w in (100, 150, 225, 300)
            for d in (1.5, 2.25, 3.)]


def s2b(cfg):
    """Keep the center as a logical reference. Never combine one-factor variants."""
    grid = [cfg, change(cfg, made=128)]
    if cfg["scenario"] == HIGH:
        grid.extend([change(cfg, made=256), change(cfg, scale_clip=1.5),
                     change(cfg, scale_clip=2.), change(cfg, clip=80000), change(cfg, clip=160000)])
    return grid


def task(cfg, data_seed, r, endpoint=2000, cohort="dev"):
    return dict(scenario=cfg["scenario"], config=cfg, config_id=cfg["id"], data_seed=data_seed,
                run_seed=data_seed + r, r=r, endpoint=endpoint, cohort=cohort)


def key(t):
    return "{config_id}-s{data_seed}-r{r}-e{endpoint}".format(**t)
