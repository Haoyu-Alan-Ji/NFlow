"""Compare fixed seed-400 logistic posteriors with the same R ESS reference."""
import json
import math
from functools import lru_cache

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from logistic_selection import CHOICES, DATA, NEW, RESULTS, ROOT, posterior, predictive_loss, validation_path
from logistic_sparse_fit import logistic_slab
from Python.metric import _active_pairs, kde_skl_1d, kde_skl_2d


RUNS = ROOT / "data/ratflow/logistic_skl_seed400"
REFERENCE = DATA / "ess/_mcmc_original_R/logistic_baseline/seed_400"
EXPECTED_FDP = .20


def fdp_cutoff(pip):
    """Largest entire set of PIP ties with mean posterior exclusion probability <= .20."""
    values, counts = np.unique(pip[pip > 0], return_counts=True)
    values, counts = values[::-1], counts[::-1]
    included = np.cumsum((1 - values) * counts) / np.cumsum(counts) <= EXPECTED_FDP + 1e-12
    if not included.any():
        return 1.
    last = np.flatnonzero(included)[-1]
    return (values[last] + (values[last + 1] if last + 1 < len(values) else 0.)) / 2.


def fits():
    choices = pd.read_csv(CHOICES)
    base = choices[choices.role.eq("trained") | choices.variant.eq("mfvb_raw_standard")]
    for row in base.itertuples(index=False):
        yield row.variant, ROOT / row.posterior, ROOT / row.fit
    for pattern in ("bridge_*/fit.json", "historical_*/fit.json"):
        for meta in sorted(RUNS.glob(pattern)):
            yield meta.parent.name, meta.parent / "posterior.npz", meta


def training_evidence(x, y):
    # Reuse the unit-slab logistic Laplace evidence and uniform model-size prior
    # from the archived sparse logistic pilot. Features enter in posterior PIP order.
    @lru_cache(maxsize=8192)
    def log_weight(support):
        _, _, log_marginal = logistic_slab(x[:, support], y)
        return log_marginal - math.log(math.comb(x.shape[1], len(support)))

    def cutoff(pip, path):
        scores = [log_weight(tuple(np.flatnonzero(pip > t))) for t in path.cutoff]
        return path.cutoff.iloc[int(np.argmax(scores))]

    return cutoff


def components(b, ref, truth, pairs):
    values = []
    for j in np.flatnonzero(truth):
        values.append(("marginal", int(j + 1), None, kde_skl_1d(b[:, j], ref[:, j])))
    for j, k in pairs:
        try:
            value = kde_skl_2d(b[:, [j, k]], ref[:, [j, k]])
        except (ValueError, np.linalg.LinAlgError):
            value = np.nan
        values.append(("pair", int(j + 1), int(k + 1), value))
    return pd.DataFrame(values, columns=["component", "j", "k", "SKL"])


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    with np.load(NEW, allow_pickle=False) as saved:
        data = dict(saved)
    beta = data["beta_true"]
    truth = beta != 0
    pairs = _active_pairs(beta, 10)
    reference = pd.read_csv(REFERENCE / "mcmc_beta_draws.csv.gz").drop(columns="draw_id").to_numpy()
    assert reference.shape == (5000, 100) and len(pairs) == truth.sum() == 10
    val, test = data["val"], data["test"]
    xv, yv = data["X"][val].astype(float), data["y"][val]
    xt, yt = data["X"][test].astype(float), data["y"][test]
    train = data["train"]
    support_cutoff = training_evidence(data["X"][train].astype(float), data["y"][train].astype(float))
    rows, details = [], []
    for name, path, meta_path in fits():
        b, _, pip = posterior(path)
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        vpath, best, _ = validation_path(xv, yv, b, pip)
        cutoffs = dict(fixed=.5, posterior_fdp20=fdp_cutoff(pip), training_evidence=support_cutoff(pip, vpath),
                       validation_min=vpath.cutoff[best])
        comp = components(b, reference, truth, pairs)
        details.append(comp.assign(variant=name))
        marginals = comp.loc[comp.component == "marginal", "SKL"]
        joint = comp.loc[comp.component == "pair", "SKL"]
        row = dict(variant=name, epoch=meta.get("selected_epoch", meta.get("epoch")), draws=len(b),
                   pairwise_SKL=joint.median(), marginal_SKL=marginals.median(),
                   valid_pairs=joint.count(), valid_marginals=marginals.count())
        for rule, cutoff in cutoffs.items():
            selected = pip > cutoff
            if rule != "fixed":
                row[rule + "_cutoff"] = cutoff
            row[rule + "_TP"] = int((truth & selected).sum())
            row[rule + "_FP"] = int((~truth & selected).sum())
        full = np.ones(len(pip), dtype=bool)
        row["full_test_NLL"] = predictive_loss(xt, yt, b, full)[0].mean()
        row["fit_file"] = meta_path.relative_to(ROOT).as_posix()
        rows.append(row)
    df = pd.DataFrame(rows)
    # Mark the single-seed fit identified in the accompanying SKL and selection report.
    df.insert(1, "reported_fit", df.variant.eq("rat_native_anneal_k32"))
    archived = pd.read_csv(RESULTS / "scores.csv").query("rule=='validation_min'").set_index("variant")
    cols = ["pairwise_SKL", "marginal_SKL", "full_test_NLL"]
    same = df.set_index("variant").loc[archived.index]
    np.testing.assert_allclose(same[cols], archived[cols], rtol=1e-8)
    np.testing.assert_allclose(same[["validation_min_cutoff", "validation_min_TP", "validation_min_FP"]],
                               archived[["cutoff", "TP", "FP"]], atol=1e-8)
    df.sort_values(["pairwise_SKL", "marginal_SKL"]).to_csv(RESULTS / "skl_comparison.csv", index=False,
                                                            float_format="%.10g")
    pd.concat(details, ignore_index=True).to_csv(RUNS / "skl_components.csv", index=False, float_format="%.10g")

    anchor_name = "historical_standard_k8_e301"
    repeats = sorted((RUNS / "readout_repeats").glob("*/posterior.npz"))
    if repeats:
        anchor = df.set_index("variant").loc[anchor_name]
        rows = []
        for path in [RUNS / anchor_name / "posterior.npz", *repeats]:
            meta = json.loads((path.parent / "fit.json").read_text(encoding="utf-8-sig"))
            b, _, pip = posterior(path)
            vpath, best, _ = validation_path(xv, yv, b, pip)
            comp = components(b, reference, truth, pairs)
            out = dict(posterior_seed=meta["posterior_seed"], **comp.groupby("component").SKL.median().to_dict())
            for rule, cutoff in dict(frozen=anchor.validation_min_cutoff, validation_min=vpath.cutoff[best],
                                     training_evidence=support_cutoff(pip, vpath)).items():
                on = pip > cutoff
                out.update({rule + "_cutoff": cutoff, rule + "_TP": int((on & truth).sum()),
                            rule + "_FP": int((on & ~truth).sum())})
            rows.append(out)
        pd.DataFrame(rows).to_csv(RUNS / "readout_repeats/selection.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
