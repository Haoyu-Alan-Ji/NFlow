"""Recreate one frozen design and materialize the exact input shared by all methods."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from Python.ratflow.data import boston, gse32448, synthetic
from Python.ratflow.runner import canonical_splits


ROOT = Path(__file__).resolve().parents[3]
MATRIX = ROOT / "results/ratflow/camera_ready_100C/experiment_matrix.csv"
SPLIT_SEED = 12345


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, values):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(values, stream, indent=2, allow_nan=False)
        stream.write("\n")


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_design(setting):
    with MATRIX.open(encoding="utf-8-sig", newline="") as stream:
        designs = {(int(row["n"]), int(row["p"]), row["DGP / family"])
                   for row in csv.DictReader(stream) if row["setting_id"] == setting}
    if len(designs) != 1:
        raise ValueError(f"Expected one frozen design for {setting}, found {designs}")
    return designs.pop()


def generate(setting, seed, n, p):
    if setting in ("boston", "gse32448"):
        if seed != 400:
            raise ValueError(f"{setting} uses only the frozen seed 400 control design")
        files = (["Boston/boston.csv"] if setting == "boston" else
                 ["GSE32448/expression.csv", "GSE32448/metadata.csv"])
        for name in files:
            source = ROOT / "data/real" / name
            if not source.is_file():
                raise FileNotFoundError(source)
        if setting == "boston":
            return boston(seed, n_noise=12, rho_noise=.25, drop_sensitive=False)
        return gse32448(seed, n_genes=40, n_noise=30, rho_noise=.25, outcome="tumor")
    if setting == "logistic_raw_scale":
        d = synthetic(seed, "baseline", family="gaussian", n=n, p=p)
        eta = d.X.astype(np.float64) @ d.beta_true.astype(np.float64)
        probabilities = 1 / (1 + np.exp(-eta))
        d.y = np.random.default_rng(seed + 991).binomial(1, probabilities).astype(np.float32)
        d.family = "logistic"
        d.info.update(label_seed=seed + 991, signal_scale=1.0, intercept=0, sd_eta=float(eta.std()))
        return d
    if setting.startswith("rho"):
        rho = {"rho025": .25, "rho050": .50, "rho075": .75}[setting]
        return synthetic(seed, "baseline", family="gaussian", rho=rho, n=n, p=p)
    if setting == "poisson":
        return synthetic(seed, "baseline", family="poisson", n=n, p=p)
    if setting not in ("baseline", "weak_signal", "low_snr", "p_gt_n"):
        raise ValueError(f"Unknown frozen setting {setting}")
    return synthetic(seed, setting, family="gaussian", n=n, p=p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    task = read_json(args.task)
    setting, seed = task["setting"], int(task["seed"])
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "data.npz"
    n, p, description = frozen_design(setting)
    torch.set_num_threads(1)
    start = time.perf_counter()
    d = generate(setting, seed, n, p)
    if d.X.shape != (n, p) or not np.isfinite(d.X).all() or not np.isfinite(d.y).all():
        raise ValueError(f"Invalid data shape or nonfinite values for {setting}/{seed}")
    splits, _, placement = canonical_splits(d, SPLIT_SEED)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(n))
    preprocess_s = time.perf_counter() - start
    start_write = time.perf_counter()
    with dest.open("xb") as f:
        np.savez_compressed(f, X=d.X, y=d.y, beta_true=d.beta_true if d.beta_true is not None else [],
                            family=d.family, sigma2=d.sigma2, noise_start=d.noise_start if d.noise_start is not None else -1,
                            feature_names=np.asarray(d.feature_names, dtype=str), placement=placement,
                            groups=np.asarray(d.groups if d.groups is not None else [], dtype=str), **splits)
    write_s = time.perf_counter() - start_write
    write_json(args.out / "data.json", dict(
        setting=setting, repository_setting=d.setting, seed=seed, split_seed=SPLIT_SEED, n=n, p=p,
        family=d.family, dgp=description, generation_parameters=d.info, matrix_sha256=file_digest(MATRIX),
        split_counts={k: len(v) for k, v in splits.items()}, data_sha256=file_digest(dest),
        data_generation_preprocessing_s=preprocess_s, serialization_s=write_s,
    ))


if __name__ == "__main__":
    main()
