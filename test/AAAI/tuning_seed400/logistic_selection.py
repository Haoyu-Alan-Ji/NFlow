"""Select a trained logistic RAT and PIP cutoff on validation, then score the frozen choices."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from logistic_signal_scale import DATA, NEW, ROOT, score
from seed400_paths import TUNING_RESULTS
from Python.metric import selection_auc


FITS = ROOT / "data/ratflow/logistic_selection_seed400"
RESULTS = TUNING_RESULTS / "logistic_selection"
CHOICES = FITS / "validation_choices.csv"


def posterior(path):
    with np.load(path, allow_pickle=False) as saved:
        b, a, pip = saved["B"], saved["A"].astype(bool), saved["pip"]
    assert b.shape == a.shape == (5000, 100)
    assert np.isfinite(b).all() and np.all(b[~a] == 0)
    np.testing.assert_allclose(pip, a.mean(axis=0), rtol=0, atol=1e-7)
    return b, a, pip


def loss_by_subject(y, prob):
    return -np.log(np.clip(np.where(y == 1, prob, 1. - prob), 1e-15, 1.))


def predictive_loss(x, y, b, mask):
    prob = expit(x[:, mask] @ b[:, mask].T).mean(axis=1)
    return loss_by_subject(y, prob), prob


def validation_path(x, y, b, pip):
    """Test every distinct PIP support; equal empirical PIPs always enter together."""
    levels = np.unique(pip[pip > 0])[::-1]
    logits = np.zeros((len(y), len(b)))
    losses = [loss_by_subject(y, np.full(len(y), .5))]
    rows = [dict(cutoff=1., selected=0)]
    size = 0
    for index, level in enumerate(levels):
        group = pip == level
        logits += x[:, group] @ b[:, group].T
        size += int(group.sum())
        lower = float(levels[index + 1]) if index + 1 < len(levels) else 0.
        cutoff = .5 if lower <= .5 < level else (lower + float(level)) / 2.
        assert np.array_equal(pip > cutoff, pip >= level)
        rows.append(dict(cutoff=cutoff, selected=size))
        losses.append(loss_by_subject(y, expit(logits).mean(axis=1)))
    losses = np.asarray(losses)
    means = losses.mean(axis=1)
    best = int(means.argmin())
    differences = losses - losses[best]
    paired_se = differences.std(axis=1, ddof=1) / np.sqrt(len(y))
    sparse = int(np.flatnonzero(differences.mean(axis=1) <= paired_se + 1.e-12)[0])
    table = pd.DataFrame(rows).assign(val_nll=means, paired_se=paired_se)
    return table, best, sparse


def candidates():
    yield "original_k8", "trained", DATA / "rat/posterior.npz", DATA / "rat/fit.json"
    for fit in sorted(FITS.glob("*/fit.json")):
        path = fit.parent / "posterior.npz"
        if not path.exists():
            raise ValueError(f"Missing posterior at {fit.parent}")
        meta = json.loads(fit.read_text(encoding="utf-8-sig"))
        name = fit.parent.name
        trained = meta.get("method", "").lower() == "rat" and int(meta.get("selected_epoch", 0)) > 0
        yield name, "trained" if trained else "control", path, fit
        initial = fit.parent / "initial_posterior.npz"
        if initial.exists():
            yield name + "_epoch0", "control", initial, fit


def choose():
    # Archive contains truth and a test partition; this step reads only validation inputs.
    with np.load(NEW, allow_pickle=False) as saved:
        val = saved["val"]
        x, y = saved["X"][val].astype(float), saved["y"][val]
    paths, choices = [], []
    for name, role, path, fit in candidates():
        b, _, pip = posterior(path)
        table, least, sparse = validation_path(x, y, b, pip)
        paths.append(table.assign(variant=name))
        full, _ = predictive_loss(x, y, b, np.ones(len(pip), dtype=bool))
        np.testing.assert_allclose(table.val_nll.iloc[-1], full.mean(), atol=1e-10)
        choices.append(dict(variant=name, role=role, posterior=path.relative_to(ROOT).as_posix(),
                            fit=fit.relative_to(ROOT).as_posix(), full_val_nll=full.mean(),
                            validation_min_cutoff=table.cutoff[least], paired_se_cutoff=table.cutoff[sparse],
                            validation_min_size=table.selected[least], paired_se_size=table.selected[sparse],
                            validation_min_nll=table.val_nll[least], paired_se_nll=table.val_nll[sparse]))
    choices = pd.DataFrame(choices)
    best = choices.loc[choices.role.eq("trained"), "full_val_nll"].idxmin()
    choices["primary"] = choices.index == best
    masked_best = choices.loc[choices.role.eq("trained"), "paired_se_nll"].idxmin()
    choices["best_masked_validation"] = choices.index == masked_best
    pd.concat(paths, ignore_index=True).to_csv(FITS / "validation_paths.csv", index=False)
    choices.to_csv(CHOICES, index=False)
    print(choices.loc[best, ["variant", "full_val_nll", "paired_se_cutoff", "paired_se_size"]].to_dict())


def score_choices():
    choices = pd.read_csv(CHOICES, float_precision="round_trip")
    assert choices.primary.sum() == 1
    with np.load(NEW, allow_pickle=False) as saved:
        z = dict(saved)
    test = z["test"]
    x, y = z["X"][test].astype(float), z["y"][test]
    truth = z["beta_true"] != 0
    reference = DATA / "ess/_mcmc_original_R/logistic_baseline/seed_400"
    r = pd.read_csv(reference / "mcmc_beta_draws.csv.gz").drop(columns="draw_id").to_numpy()
    rpip = pd.read_csv(reference / "mcmc_pip.csv").sort_values("j0").pip.to_numpy()
    ref_on = np.abs(r) > .05
    assert r.shape == (5000, 100)
    np.testing.assert_allclose(rpip, ref_on.mean(axis=0))
    features = pd.DataFrame(dict(feature=z["feature_names"], j=np.arange(len(truth)) + 1,
                                 beta_true=z["beta_true"], active=truth))
    records, controls, bounds = [], [], []
    paths = pd.read_csv(FITS / "validation_paths.csv", float_precision="round_trip")
    primary_name = choices.loc[choices.primary, "variant"].item()
    for row in choices.itertuples(index=False):
        b, a, pip = posterior(ROOT / row.posterior)
        is_control = row.role == "control"
        meta = json.loads((ROOT / row.fit).read_text(encoding="utf-8-sig"))
        epoch = 0 if row.variant.endswith("_epoch0") else meta.get("selected_epoch")
        depth = meta.get("K", meta.get("depth", meta.get("config", {}).get("model_config", {}).get("K_flow")))
        # Detailed KDE comparisons for trained RATs, the selected initializer and the MFVB donor.
        calc_skl = not is_control or row.variant in (
            primary_name + "_epoch0", "stability_l1_start", "laplace_search_start", "mfvb_raw_standard")
        auc, ap = selection_auc(truth, pip)
        brier = np.mean((pip - truth)**2)
        full_loss, prob = predictive_loss(x, y, b, np.ones(len(pip), dtype=bool))
        outcome_auc, outcome_ap = selection_auc(y, prob)
        common = dict(variant=row.variant, role=row.role, depth=depth, selected_epoch=epoch,
                      primary=row.primary, draws=len(b),
                      best_masked_validation=row.best_masked_validation, full_val_NLL=row.full_val_nll,
                      full_test_NLL=full_loss.mean(), test_outcome_AUROC=outcome_auc, test_outcome_AUPRC=outcome_ap,
                      selection_AUROC=auc, selection_AUPRC=ap, support_Brier=brier, PIP_RMSE=np.sqrt(brier),
                      mean_active_PIP=pip[truth].mean(), mean_null_PIP=pip[~truth].mean(), expected_support=pip.sum())
        if calc_skl:
            m, coords, pairs = score("logistic", "rat", z, b, a, pip, r, ref_on, rpip)
            common.update(pairwise_SKL=m["pairwise_SKL"], marginal_SKL=m["marginal_SKL"],
                          estimable_pairs=int(pairs.pair_SKL.count()), pairs_total=len(pairs),
                          estimable_active_marginals=int(coords.loc[truth, "marginal_SKL"].count()),
                          active_marginals_total=int(truth.sum()))
        if not is_control or calc_skl:
            features[row.variant] = pip
        if row.primary:
            features["chosen_validation_min"] = pip > row.validation_min_cutoff
            features["chosen_paired_se"] = pip > row.paired_se_cutoff
        path = paths.loc[paths.variant == row.variant]
        for rule, cutoff in (("fixed", .5), ("validation_min", row.validation_min_cutoff),
                             ("paired_se", row.paired_se_cutoff)):
            selected = pip > cutoff
            loss, _ = predictive_loss(x, y, b, selected)
            tp = int((selected & truth).sum())
            val_loss = path.loc[path.selected == selected.sum(), "val_nll"].item()
            item = dict(**common, rule=rule, cutoff=cutoff, selected=int(selected.sum()), TP=tp,
                        FP=int((selected & ~truth).sum()), FN=int((~selected & truth).sum()),
                        F1=2*tp / (selected.sum() + truth.sum()), masked_val_NLL=val_loss,
                        masked_test_NLL=loss.mean())
            (controls if is_control else records).append(item)
        if not is_control:
            masks = pip[None, :] > path.cutoff.to_numpy()[:, None]
            tp = (masks & truth).sum(axis=1)
            sizes = masks.sum(axis=1)
            f1 = 2 * tp / (sizes + truth.sum())
            j = f1.argmax()
            bounds.append(dict(variant=row.variant, oracle_cutoff=path.cutoff.iloc[j], F1=f1[j],
                               TP=tp[j], FP=sizes[j]-tp[j], FN=truth.sum()-tp[j]))
    RESULTS.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(records + [item for item in controls if item["variant"] == "mfvb_raw_standard"])
    scores.to_csv(RESULTS / "scores.csv", index=False, float_format="%.10g")
    pd.DataFrame(controls).to_csv(FITS / "control_scores.csv", index=False, float_format="%.10g")
    pd.DataFrame(bounds).to_csv(FITS / "posthoc_F1_bounds.csv", index=False, float_format="%.10g")
    features.to_csv(RESULTS / "pip.csv", index=False, float_format="%.10g")
    print(scores[scores.primary | scores.variant.eq("original_k8")][
        ["variant", "rule", "cutoff", "TP", "FP", "FN", "full_test_NLL", "masked_test_NLL"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("choose", "score"))
    with threadpool_limits(1):
        if parser.parse_args().step == "choose":
            choose()
        else:
            score_choices()
