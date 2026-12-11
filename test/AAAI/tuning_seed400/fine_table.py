"""Collect local temperature fits alongside their original reference configurations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from score_fit import BINARY_SOURCE, PREFLIGHT, ROOT, evaluate
from seed400_paths import TUNING_RESULTS


DATA = ROOT / "data/ratflow"
TUNE = DATA / "tuning_seed400"
XFER = DATA / "initialization_transfer_seed400"
FINE = DATA / "fine_tuning_seed400"
OUT = TUNING_RESULTS / "fine_tuning.csv"
SETTINGS = ("baseline", "rho025", "rho050", "rho075", "weak_signal", "low_snr",
            "p_gt_n", "poisson", "boston", "gse32448", "logistic")


def references(setting):
    archive = BINARY_SOURCE if setting == "logistic" else PREFLIGHT
    fits = archive / "vi" / setting
    scores = XFER / "scoring" / setting
    matched = None
    if setting in ("baseline", "weak_signal", "low_snr", "logistic"):
        variant = "anneal_start" if setting == "logistic" else "cold_T035"
        source = TUNE / setting / variant
        matched = variant, source / "score.csv", source / "fit.json"
    elif setting in ("gse32448", "p_gt_n"):
        variant = "support_only" if setting == "gse32448" else "mfvb_to_rat"
        matched = variant, scores / variant / "score.csv", XFER / setting / variant / "fit.json"
    if matched:
        yield "control", *matched
    yield "standard" if matched else "control", "standard_rat", scores/"standard_rat/score.csv", fits/"rat.json"
    yield "reference", "standard_mfvb", scores/"standard_mfvb/score.csv", fits/"mfvb.json"


def collect(setting, role, name, source, meta_path):
    scores = pd.read_csv(source).iloc[0]
    m = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    assert scores.setting == setting and scores.draws == 5000 and m["device"] == "cpu"
    family = m.get("family", "logistic" if setting in ("logistic", "gse32448") else "gaussian")
    criterion = "mse" if family == "gaussian" else "nll"
    config = m.get("config", {})
    sched = m.get("schedule_config", config.get("schedule_config", {}))
    if isinstance(m.get("schedule"), dict):
        sched = m["schedule"]
    model = m.get("model_config", config.get("model_config", {}))
    row = dict(setting=setting, role=role, variant=name, K=m.get("K",model.get("K_flow")),
               tau_start=m.get("tau_start",sched.get("tau_start",m.get("tau"))),
               tau_end=m.get("tau_end",sched.get("tau_end",m.get("tau"))),
               learning_rate=m.get("learning_rate",sched.get("base_lr")),
               epochs=m.get("training_epochs",m.get("epochs",m.get("epochs_requested"))),
               selected_epoch=m.get("selected_epoch"), threads=m["threads"], draws=int(scores.draws),
               predictive_metric=criterion.upper(), validation=scores["val_"+criterion], test=scores["test_"+criterion])
    for field in ("pairwise_SKL","marginal_SKL","estimable_pairs","pairs_total","estimable_coordinates","coordinates_total",
                  "selected_original_or_active","selected_control_or_null","Brier","PIP_RMSE","AUROC","AUPRC","SW2"):
        row[field] = scores[field]
    row["fit_metadata"] = meta_path.relative_to(ROOT).as_posix()
    return row


def pair_distances(setting, arm, meta_path):
    if arm in ("standard_rat", "standard_mfvb", "mfvb_to_rat", "support_only"):
        cache = XFER / "scoring" / setting / arm / "skl_items.csv"
        items = pd.read_csv(cache)
        values = items.loc[items.metric=="pairwise_SKL", ["j","k","skl"]].rename(columns={"skl":"pair_SKL"})
    else:
        post = meta_path.parent/"posterior.npz"
        _, _, values = evaluate(setting, "rat", post, return_items=True)
    return values.set_index(["j","k"]).pair_SKL


def main():
    rows = []
    for setting in SETTINGS:
        arms = list(references(setting))
        fits = sorted((FINE / setting).glob("*/fit.json"))
        if len(fits) < 2:
            raise ValueError(f"Incomplete fine tuning for {setting}")
        arms.extend(("new", p.parent.name, p.parent/"score.csv", p) for p in fits)
        group = [collect(setting, *arm) for arm in arms]
        with threadpool_limits(1):
            pairs = pd.DataFrame({name: pair_distances(setting, name, meta) for _,name,_,meta in arms})
        candidates = [row["variant"] for row in group if row["role"] in ("control","new")]
        shared = pairs[candidates].notna().all(axis=1)
        for row in group:
            series = pairs[row["variant"]]
            np.testing.assert_allclose(series.median(), row["pairwise_SKL"], rtol=1e-8)
            row["common_pairs"] = series[shared].count()
            row["common_pairwise_SKL"] = series[shared].median()
            rows.append(row)
    table = pd.DataFrame(rows)
    assert not table.duplicated(["setting","variant"]).any()
    candidates = table[table.role.isin(["control","new"])]
    assert candidates[["validation","test","pairwise_SKL","marginal_SKL"]].notna().all().all()
    table["chosen_by_validation"] = table.index.isin(candidates.groupby("setting").validation.idxmin())
    table["lowest_common_pairwise_on_seed400"] = table.index.isin(candidates.groupby("setting").common_pairwise_SKL.idxmin())
    table.to_csv(OUT,index=False,float_format="%.10g")


if __name__ == "__main__":
    main()
