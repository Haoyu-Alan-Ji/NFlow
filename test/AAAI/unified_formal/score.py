"""Score a frozen formal posterior with the unified camera-ready definitions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from test.AAAI.camera_ready_hpc.data import file_digest, read_json
from test.AAAI.unified_camera_ready.score import ROOT, read_reference, save_table, score_run


PROTOCOL = Path(__file__).with_name("protocol.json")
MAPPING = ("gate_logit_slope", "gate_logit_offset", "slab_mean_factor", "slab_sd_factor")
METRICS = ("pairwise_SKL", "marginal_SKL", "marginal_W1", "TPR", "FPR", "AUROC", "AUPRC", "support_size")
TIMING = ("fit_seconds", "generation_seconds", "total_seconds", "peak_RSS_MiB")


def verify_fit(run, fit, frozen):
    setting, seed, method = fit["setting"], fit["seed"], fit["method"]
    cfg = fit["config"]
    expected = {**frozen["settings"][setting][method], "seed": seed}
    if any(cfg.get(k) != v for k, v in expected.items()) or fit["protocol_sha256"] != file_digest(PROTOCOL):
        raise ValueError(f"Fitted configuration differs from frozen protocol: {run}")
    code_hash = hashlib.sha256(json.dumps(frozen["source_sha256"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if fit["code_sha256"] != code_hash or fit["config_sha256"] != file_digest(run / "config.json"):
        raise ValueError(f"Wrong code or cell configuration hash: {run}")
    if fit["training_epochs"] != cfg["full_budget"] or fit["draws"] != 5000 or fit["threads"] != 1:
        raise ValueError(f"Fit budget, draws or thread count differ: {run}")
    if fit["weights_sha256"] != file_digest(run / "selected.pt"):
        raise ValueError(f"Reported weights differ: {run}")
    trace = pd.read_csv(run / "trajectory.csv")
    np.testing.assert_array_equal(trace.epoch, np.arange(1, cfg["full_budget"] + 1))
    if not np.isfinite(trace[["lr", "negative_elbo", "gradient_norm", "temperature"]]).all().all():
        raise ValueError(f"Nonfinite training trajectory: {run}")
    np.testing.assert_allclose(trace.temperature, cfg["temperature"], rtol=1e-8, atol=1e-12)
    if setting == "logistic_raw_scale":
        expected_lr = cfg["learning_rate"]
    else:
        stages = np.repeat(np.arange(len(cfg["stage_lengths"])), cfg["stage_lengths"])
        np.testing.assert_array_equal(trace.stage, stages)
        expected_lr = cfg["learning_rate"] * np.maximum(
            cfg["lr_floor_fraction"], cfg["lr_stage_decay"] ** np.maximum(0, stages - 1))
    np.testing.assert_allclose(trace.lr, expected_lr, rtol=1e-8, atol=1e-14)
    ckpts = pd.read_csv(run / "checkpoints.csv", usecols=lambda c: c in ("epoch", "ckpt_id"))
    selected = ckpts.loc[ckpts.epoch.eq(fit["selected_epoch"])]
    if len(selected) != 1:
        raise ValueError(f"Reported epoch absent or duplicated in checkpoint history: {run}")
    index = (selected.ckpt_id.iloc[0] if "ckpt_id" in selected
             else fit["selected_epoch"] // cfg["checkpoint_spacing"])
    if index != fit["selected_checkpoint"]:
        raise ValueError(f"Reported checkpoint ID does not match its epoch: {run}")
    if method == "rat" and fit["selected_epoch"] != cfg["posterior_selection"]["epoch"]:
        raise ValueError(f"RAT did not use the frozen readout: {run}")


def singular_coordinates(run, case):
    """Attribute a dropped individual KDE to a singular fitted or reference sample."""
    pairs = pd.read_csv(run / "pairs.csv")
    features = pd.read_csv(run / "features.csv")
    missing_pairs = pairs.loc[pairs.pairwise_SKL.isna(), ["j", "k"]]
    missing_marginals = features.loc[features.true_beta.ne(0) & features.marginal_SKL.isna(), ["j"]]
    coords = list(missing_pairs.itertuples(index=False, name=None))
    coords.extend(missing_marginals.itertuples(index=False, name=None))
    if not coords:
        return ""
    reference = read_reference(ROOT / case["reference"], case["p"])
    with np.load(run / "posterior.npz", allow_pickle=False) as archive:
        beta = archive["B"]
    reasons = []
    for indices in coords:
        sources = []
        for source, draws in (("VI", beta), ("R ESS", reference)):
            try:
                gaussian_kde(draws[:, np.array(indices) - 1].astype(float).T)
            except (ValueError, np.linalg.LinAlgError):
                sources.append(source)
        if not sources:
            raise ValueError(f"Unexplained missing SKL for coordinates {indices}: {run}")
        reasons.append(f"{'/'.join(map(str, indices))} ({' and '.join(sources)})")
    return "; ".join(reasons)


def validate_metrics(row):
    prediction = "test_NLL" if row["setting"] in ("logistic_raw_scale", "poisson") else "test_MSE"
    values = [row[k] for k in (*METRICS, prediction, *TIMING)]
    if not np.isfinite(values).all() or min(values) < -1e-12 or min(row[k] for k in TIMING) <= 0:
        raise ValueError(f"Missing, nonfinite or out-of-range result: {row['run_path']}")
    if any(not 0 <= row[k] <= 1 for k in ("TPR", "FPR", "AUROC", "AUPRC")):
        raise ValueError(f"Invalid selection probability: {row['run_path']}")
    for name in ("pairs", "marginals"):
        if row["total_" + name] != 10 or not 1 <= row["valid_" + name] <= 10:
            raise ValueError(f"Expected ten prescribed {name} and a finite median: {row['run_path']}")
    np.testing.assert_allclose(row["total_seconds"], row["fit_seconds"] + row["generation_seconds"])


def score(setting, method, run, case):
    fit = read_json(run / "fit.json")
    verify_fit(run, fit, read_json(PROTOCOL))
    row = score_run(setting, method, run, case)
    validate_metrics(row)
    cfg = fit["config"]
    row.update({k: cfg[k] for k in (*MAPPING, "lr_stage_decay", "lr_floor_fraction", "elbo_samples")})
    row.update(stage_lengths=json.dumps(cfg["stage_lengths"], separators=(",", ":")),
               checkpoint_rule=fit["checkpoint_rule"], protocol_sha256=fit["protocol_sha256"],
               code_sha256=fit["code_sha256"], weights_sha256=fit["weights_sha256"],
               formal_scorer_sha256=file_digest(Path(__file__)),
               singular_KDE=singular_coordinates(run, read_json(case)))
    save_table(pd.DataFrame([row]), run / "score.csv")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("setting", "method"):
        parser.add_argument("--" + key, required=True)
    for key in ("run", "case"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = score(args.setting, args.method, args.run.resolve(), args.case.resolve())
    print(f"{args.setting} {args.method} seed {result['seed']}: Pairwise SKL {result['pairwise_SKL']:.5g}")
