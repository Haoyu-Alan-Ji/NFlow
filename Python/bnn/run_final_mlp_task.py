#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from . import experiment_config as cfg
from . import final_mlp_config as fcfg
from .final_mlp_simulator import save_dataset
from .dss_runner import run as run_dss
from .resource_meta import start_record, finish_record, write_json_atomic


def parse_task(regime, index):
    if regime not in fcfg.REGIMES:
        raise ValueError(f"unknown regime: {regime}")
    index = int(index)
    if not 0 <= index < len(fcfg.SEEDS):
        raise ValueError("final experiment task index out of range")
    return fcfg.SEEDS[index]


def blank(method, regime, seed):
    setting = fcfg.REGIMES[regime]["fit_mode"]
    return dict(
        method=method, regime=regime, condition=regime, data_seed=int(seed), setting=setting,
        status="ok", mse=np.nan, r2=np.nan, tpr=np.nan, fpr=np.nan,
        accuracy=np.nan, auroc=np.nan, auprc=np.nan, selected_support=np.nan,
        dparam=np.nan, network_density=np.nan, path_density=np.nan,
        runtime_sec=np.nan, learning_rate=float(fcfg.DSS_LR), topk_indices="",
    )


def validate_row(row):
    if row["regime"] == "shallow_predictor":
        required = ["mse", "r2", "tpr", "fpr", "accuracy", "runtime_sec"]
    else:
        required = ["mse", "r2", "dparam", "network_density", "path_density", "runtime_sec"]
        required += ["tpr", "fpr", "accuracy"]
    missing = [k for k in required if not np.isfinite(float(row.get(k, np.nan)))]
    if missing:
        row["status"] = "invalid"
        row["error_type"] = "NonFiniteMetric"
        row["error_message"] = "non-finite required metrics: " + ",".join(sorted(set(missing)))
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regime", required=True, choices=list(fcfg.REGIMES))
    p.set_defaults(method="DSS-LVR")
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--root", default=str(fcfg.RESULT_ROOT))
    a = p.parse_args()

    if a.method not in fcfg.METHODS_BY_REGIME[a.regime]:
        raise ValueError(f"{a.method} is not scheduled for regime {a.regime}")

    seed = parse_task(a.regime, a.index)
    root = Path(a.root)
    dp = root / "datasets" / a.regime / f"seed_{seed}.npz"
    if not dp.exists():
        save_dataset(dp, a.regime, seed)

    setting = fcfg.REGIMES[a.regime]["fit_mode"]
    rec = start_record(a.method, a.regime, seed, setting)
    try:
        hidden = fcfg.SHALLOW_HIDDEN_DIMS if setting == "predictor" else fcfg.MLP_HIDDEN_DIMS
        row = run_dss(
            dp, setting, device=a.device, with_mcmc=False, hidden_dims=hidden
        )
        row["regime"] = a.regime
        row["condition"] = a.regime
        row["setting"] = setting
        row["learning_rate"] = float(fcfg.DSS_LR)
        row = validate_row(row)
    except Exception as e:
        row = blank(a.method, a.regime, seed)
        row["status"] = "failed"
        row["error_type"] = type(e).__name__
        row["error_message"] = str(e)[:1000]

    slug = a.method.replace("/", "_")
    out = root / "jobs" / a.regime / slug / f"seed_{seed}.json"
    write_json_atomic(out, row)
    meta = finish_record(rec)
    meta.update(regime_spec=fcfg.REGIMES[a.regime], hidden_dims=hidden,
                settings={k: v for k, v in vars(cfg).items() if k.isupper()})
    write_json_atomic(root / "resources" / f"{a.regime}_{slug}_{seed}.json", meta)
    print(f"{row['status']} regime={a.regime} method={a.method} seed={seed}")
    if row["status"] != "ok":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
