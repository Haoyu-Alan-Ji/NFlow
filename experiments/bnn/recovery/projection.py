"""Legendre projection of simulations and frozen posterior means.

python -m experiments.bnn.recovery.projection truth
python -m experiments.bnn.recovery.projection legacy
python -m experiments.bnn.recovery.projection pilot
python -m experiments.bnn.recovery.projection available
python -m experiments.bnn.recovery.projection all
python -m experiments.bnn.recovery.projection tables
"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import numpy as np

from ..fit import fingerprint
from ..run import save
from . import projection_math as pm, protocol as spec

DYNAMIC = ("D", "M50", "M50_Gradual", "M50_Unit", "M50_CP")
DATA = spec.DATA/"projection"
LEGACY = spec.ROOT/"data/bnn/small_n"
FORMAT = 1


@lru_cache(None)
def archive(study, shape, seed):
    """Check archived simulation, column order and split before any projection."""
    data = pm.design.generate(study, shape, seed)
    path = LEGACY/study/shape/str(seed)/"data.npz"
    with np.load(path) as raw:
        for k, a in data.items():
            np.testing.assert_array_equal(raw[k], a)
    return data


@lru_cache(None)
def terms(study, shape, seed):
    data = archive(study, shape, seed)
    groups, p = data["groups"], data["X"].shape[1]
    alpha = pm.basis_indices(p, groups)
    c = pm.truth_map(shape, p, groups, 96)
    truth = np.array([c.get((0,)*p, 0.), *(c.get(tuple(a), 0.) for a in alpha)])
    return groups, alpha, truth


@dataclass
class Readout:
    study: str
    shape: str
    seed: int
    n: int
    branch: str
    step: int
    cf: bool
    sha: str

    @cached_property
    def width(self):
        return 6 if self.study == "A1" else 20

    @cached_property
    def geometry(self):
        return terms("A1" if self.width == 6 else "A2", self.shape, self.seed)

    @property
    def groups(self):
        return self.geometry[0]

    @property
    def alpha(self):
        return self.geometry[1]

    @property
    def c(self):
        return self.geometry[2]

    @property
    def keys(self):
        return dict(study=self.study, shape=self.shape, seed=self.seed, n=self.n,
                    branch=self.branch, step=self.step, cf=self.cf)

    @property
    def path(self):
        if self.study == "A2" and self.shape in spec.SHAPES:
            # Same draws as recovery n=100 D. Both jobs check the sample hash.
            folder = DATA/"recovery"/self.shape/str(self.seed)/"100"/"D"
        else:
            folder = DATA/self.study/self.shape/str(self.seed)/str(self.n)/self.branch
        suffix = "_m16" if self.width == 6 else "_cf" if self.cf else ""
        return folder/(str(self.step)+suffix+".npz")

    @property
    def signature(self):
        return dict(protocol=FORMAT, xi_sha256=self.sha, p=self.width, scrambles=pm.SCRAMBLES,
                    seed=pm.SOBOL_SEED, power=pm.POWER[self.width], shape=self.shape,
                    model_seed=self.seed, degree=pm.MAX_DEGREE, F=pm.VAR,
                    alpha_hash=fingerprint(self.alpha), group_hash=fingerprint(self.groups))

    def save(self, estimates, loss, seconds, group_size, device, prior=0.):
        from . import projection_predict
        digests = {m.__file__.split(os.sep)[-1]: hashlib.sha256(
            pm.Path(m.__file__).read_bytes()).hexdigest()
            for m in (pm, projection_predict, sys.modules[__name__])}
        cfg = dict(**self.signature, source_sha256=digests, torch=str(torch.__version__),
                   device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                   columns="zero based. a includes intercept then alpha columns",
                   precision="float32 decoder, float64 projection",
                   randomization="SciPy scrambled Sobol. seeds 381120 + 100*p + r")
        save(self.path, config=json.dumps(cfg, sort_keys=True), alpha=self.alpha, truth=self.c,
             a=estimates, loss=loss, seconds=prior+seconds/group_size, initial_s=prior, batch_size=group_size,
             batch_s=seconds, groups=self.groups)

    def validate(self, d):
        cfg = json.loads(str(d["config"]))
        for k, v in self.signature.items():
            if cfg[k] != v:
                raise RuntimeError(f"Projection mismatch {k} in {self.path}")


def fits(stage):
    if stage != "pilot":
        for study in ("A1", "A2"):
            for shape in pm.design.SHAPES[study]:
                for seed in spec.SEEDS:
                    yield study, shape, seed, 100, "Default", LEGACY/study/shape/str(seed)/"Default/fit.npz"
    if stage != "legacy":
        for shape, seed, n in (spec.PILOT_CASES if stage == "pilot" else spec.CASES):
            for b in (spec.PILOT if stage == "pilot" else spec.BRANCHES):
                yield "recovery", shape, seed, n, b, spec.folder(shape, seed, n)/b/"fit.npz"


def jobs(stage):
    for study, shape, seed, n, branch, path in fits(stage):
        if not path.is_file():
            if stage == "available":
                continue
            raise FileNotFoundError(path)
        old = study != "recovery"
        with np.load(path) as fit:
            cfg = json.loads(str(fit["config"]))
            assert (cfg["shape"], cfg["seed"]) == (shape, seed)
            assert cfg["model"]["gate_type"] == "smooth_step" and cfg["model"]["gate_scale"] == 1.
            assert cfg["layout"]["widths"] == [6 if study == "A1" else 20, 20, 20, 1]
            xi = fit["xi"]
            if old:
                data = archive(study, shape, seed)
                assert cfg["train_hash"] == fingerprint(data["X"][data["train"]], data["y"][data["train"]])
                xi = xi[None]
                steps = [1000]
            else:
                assert n == cfg["n"] and branch == cfg["branch"]
                steps = spec.KEEP
                if branch == "M50_CP":
                    cf = fit["xi_cf"]
                    np.testing.assert_array_equal(xi[2:], cf[2:])
            assert xi.shape[:2] == (len(steps), 500)
            for k, step in enumerate(steps):
                if step != 1000 and branch not in DYNAMIC:
                    continue
                entry = study, shape, seed, n, branch, step
                yield Readout(*entry, False, fingerprint(xi[k])), xi[k]
                if branch == "M50_CP" and step < 120:
                    yield Readout(*entry, True, fingerprint(cf[k])), cf[k]


def compute(stage, device):
    from .projection_predict import Integral
    pending = defaultdict(list)
    known = {}
    for job, xi in jobs(stage):
        if job.path in known:
            assert known[job.path] == job.sha
            continue
        known[job.path] = job.sha
        if job.path.exists():
            with np.load(job.path) as d:
                job.validate(d)
            continue
        group = (job.width, fingerprint(job.alpha))
        pending[group].append((job, xi.copy()))
    print(len(known), "unique readouts,", sum(map(len, pending.values())), "pending", flush=True)
    engine = None
    for (width, _), todo in pending.items():
        if engine is None or width != engine.p:
            engine = None
            engine = Integral(width, device, extend=(width == 6 and all(
                j.path.with_name('1000.npz').is_file() for j, _ in todo)))
        for begin in range(0, len(todo), 30):
            engine.evaluate(todo[begin:begin+30])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("truth", "legacy", "pilot", "available", "all", "tables"))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    if args.stage == "truth":
        pm.truth_table()
        return
    if args.stage != "tables":
        compute(args.stage, args.device)
        if args.device == "cuda":
            print("Peak CUDA reserved", torch.cuda.max_memory_reserved() / 2**20, "MiB")
    if args.stage in ("all", "tables"):
        from .projection_tables import collect
        collect(jobs("all"))


if __name__ == "__main__":
    main()
