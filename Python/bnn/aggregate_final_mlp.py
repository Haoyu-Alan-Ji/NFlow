#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from . import final_mlp_config as fcfg

BASE_METRICS = [
    "tpr", "fpr", "accuracy", "mse", "r2",
    "dparam", "network_density", "path_density", "runtime_sec",
]


def mean_ci(values, level=0.95):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(x))
    if n == 1:
        return mean, np.nan, np.nan, 1
    se = float(np.std(x, ddof=1) / math.sqrt(n))
    q = float(student_t.ppf((1.0 + level) / 2.0, df=n - 1))
    return mean, mean - q * se, mean + q * se, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(fcfg.RESULT_ROOT))
    a = p.parse_args()
    root = Path(a.root)
    files = sorted((root / "jobs").glob("*/*/seed_*.json"))
    records = []
    for f in files:
        q = json.loads(f.read_text())
        q["_file"] = str(f)
        records.append(q)
    raw = pd.DataFrame(records)
    outdir = Path("results/bnn/final_mlp")
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for regime in fcfg.REGIMES:
        spec = fcfg.REGIMES[regime]
        for method in fcfg.METHODS_BY_REGIME[regime]:
            if len(raw):
                g = raw[(raw.regime == regime) & (raw.method == method)].copy()
            else:
                g = pd.DataFrame()
            found_seeds = set(pd.to_numeric(g.get("data_seed", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
            missing = sorted(set(fcfg.SEEDS) - found_seeds)
            ok = g[g.get("status", pd.Series(index=g.index, dtype=str)).eq("ok")].copy() if len(g) else g
            failed = int((g.get("status", pd.Series(index=g.index, dtype=str)) == "failed").sum()) if len(g) else 0
            invalid = int((g.get("status", pd.Series(index=g.index, dtype=str)) == "invalid").sum()) if len(g) else 0
            row = {
                "regime": regime, "regime_label": spec["label"], "method": method,
                "fit_mode": spec["fit_mode"], "dgp": spec["dgp"],
                "n": int(spec["n"]), "p": int(spec["p"]), "s": int(fcfg.ACTIVE), "sigma2": float(spec["sigma2"]),
                "n_planned": len(fcfg.SEEDS), "n_found": len(g), "n_success": len(ok),
                "n_failed": failed, "n_invalid": invalid, "n_missing": len(missing),
                "missing_seeds": ";".join(map(str, missing)),
            }
            for name in BASE_METRICS:
                vals = ok[name].to_numpy(dtype=float) if len(ok) and name in ok.columns else np.asarray([], float)
                m, lo, hi, n = mean_ci(vals, fcfg.CI_LEVEL)
                row[name] = m
                row[name + "_lo"] = lo
                row[name + "_hi"] = hi
                row[name + "_n"] = n
            row["time_min"] = row["runtime_sec"] / 60.0 if np.isfinite(row["runtime_sec"]) else np.nan
            row["time_min_lo"] = row["runtime_sec_lo"] / 60.0 if np.isfinite(row["runtime_sec_lo"]) else np.nan
            row["time_min_hi"] = row["runtime_sec_hi"] / 60.0 if np.isfinite(row["runtime_sec_hi"]) else np.nan
            row["time_min_n"] = row["runtime_sec_n"]
            rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "final_mlp_summary.csv", index=False)

    print(f"planned={fcfg.N_PLANNED} found={len(raw)}")
    display = ["regime", "method", "n_success", "n_failed", "n_invalid", "n_missing", "mse", "r2", "tpr", "fpr", "accuracy", "dparam", "network_density", "path_density", "time_min"]
    print(summary[display].to_string(index=False))
    print(outdir / "final_mlp_summary.csv")


if __name__ == "__main__":
    main()
