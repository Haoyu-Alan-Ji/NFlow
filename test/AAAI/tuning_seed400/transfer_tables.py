"""Score the seed-400 initialization transfers and form within-method contrasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from score_fit import BINARY_SOURCE, PREFLIGHT, ROOT, evaluate
from seed400_paths import TUNING_RESULTS


DATA = ROOT / "data/ratflow/initialization_transfer_seed400"
PUBLIC = TUNING_RESULTS / "initialization_transfer"
SETTINGS = ("baseline", "rho025", "rho050", "rho075", "weak_signal", "low_snr",
            "p_gt_n", "poisson", "boston", "gse32448", "logistic")
ARMS = ("standard_rat", "mfvb_to_rat", "standard_mfvb", "rat_to_mfvb")
EXTRAS = {
    "p_gt_n": ("standard_rat_k64_short", "support_only_k64_short", "slab_only_k64_short",
               "mfvb_to_rat_k64_short", "standard_rat_k80", "mfvb_to_rat_k80"),
    "gse32448": ("support_only", "slab_only"),
}


def archived(setting):
    return BINARY_SOURCE if setting == "logistic" else PREFLIGHT


def inputs(setting, arm):
    method = "mfvb" if arm in ("standard_mfvb", "rat_to_mfvb") else "rat"
    if arm in ("standard_rat", "standard_mfvb"):
        base = archived(setting) / "vi" / setting
        return method, base / f"{method}_5000.npz", base / f"{method}.json"
    if setting == "p_gt_n" and arm in ("mfvb_to_rat_k64_short", "mfvb_to_rat_k80"):
        depth = 64 if arm == "mfvb_to_rat_k64_short" else 80
        base = ROOT / f"data/ratflow/tuning_seed400/p_gt_n/k{depth}_mfvb_init"
        return method, base / "posterior.npz", base / "fit.json"
    base = DATA / setting / arm
    return method, base / "posterior.npz", base / "fit.json"


def arm_scores(setting, arm):
    method, posterior, meta = inputs(setting, arm)
    if not posterior.is_file() or not meta.is_file():
        return None
    output = DATA / "scoring" / setting / arm
    output.mkdir(parents=True, exist_ok=True)
    score_path, items_path = output / "score.csv", output / "skl_items.csv"
    checksum = hashlib.sha256(posterior.read_bytes()).hexdigest()
    if score_path.exists() and items_path.exists():
        scores = pd.read_csv(score_path).iloc[0].to_dict()
        if scores.get("posterior_sha256") == checksum:
            return scores, pd.read_csv(items_path)
    stats, marginal, pairwise = evaluate(setting, method, posterior, return_items=True)
    stats.update(arm=arm, posterior_sha256=checksum)
    items = pd.concat([
        marginal.assign(metric="marginal_SKL", k=0).rename(columns={"marginal_SKL": "skl"}),
        pairwise.assign(metric="pairwise_SKL").rename(columns={"pair_SKL": "skl"}),
    ])[["metric", "j", "k", "skl"]]
    items.to_csv(items_path, index=False, float_format="%.12g")
    pd.DataFrame([stats]).to_csv(score_path, index=False, float_format="%.12g")
    return stats, items


def contrasts(setting, scores, items):
    rows = []
    for metric in ("pairwise_SKL", "marginal_SKL"):
        row = dict(setting=setting, metric=metric)
        for standard, transferred, label in ((ARMS[0], ARMS[1], "RAT"), (ARMS[2], ARMS[3], "MFVB")):
            a, b = scores[standard][metric], scores[transferred][metric]
            row.update({standard: a, transferred: b, f"delta_{label}": a-b,
                        f"relative_{label}": (a-b)/a if a>0 else np.nan})
            distributions = [items[arm].loc[items[arm].metric == metric].set_index(["j", "k"]).skl
                             for arm in (standard, transferred)]
            common = pd.concat(distributions, axis=1, join="inner").dropna()
            row[f"common_n_{label}"] = len(common)
            row[f"common_delta_{label}"] = (common.iloc[:, 0].median() - common.iloc[:, 1].median()
                                             if len(common) else np.nan)
        rows.append(row)
    return rows


def main(partial):
    all_scores, comparison, pending = [], [], []
    with threadpool_limits(1):
        for setting in SETTINGS:
            scores, items = {}, {}
            for arm in ARMS + EXTRAS.get(setting, ()):
                result = arm_scores(setting, arm)
                if result is None:
                    pending.append(f"{setting}/{arm}")
                    continue
                scores[arm], items[arm] = result
                all_scores.append(scores[arm])
            if all(arm in scores for arm in ARMS):
                comparison.extend(contrasts(setting, scores, items))
    if pending:
        if not partial:
            raise FileNotFoundError(", ".join(pending))
        print("Waiting for:", ", ".join(pending))
        return
    if partial:
        return
    PUBLIC.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(all_scores)
    fields = ["setting","arm","draws","pairwise_SKL","marginal_SKL","estimable_pairs","pairs_total",
              "estimable_coordinates","coordinates_total","selected_size","selected_original_or_active",
              "selected_control_or_null","expected_support","PIP_RMSE","Brier","TPR","FPR","AUROC","AUPRC",
              "test_mse","test_nll"]
    expected = len(ARMS)*len(SETTINGS) + sum(map(len, EXTRAS.values()))
    assert len(scores) == expected and scores.draws.eq(5000).all()
    scores[fields].to_csv(PUBLIC / "scores.csv", index=False, float_format="%.10g")
    pd.DataFrame(comparison).to_csv(PUBLIC / "initialization_comparison.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="score available inputs without publishing tables")
    main(parser.parse_args().partial)
