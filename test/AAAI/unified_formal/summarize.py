"""Verify the completed formal rerun and report equal-weight, ten-seed summaries."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from test.AAAI.camera_ready_hpc.data import file_digest, read_json
from test.AAAI.unified_camera_ready.score import save_table
from test.AAAI.unified_formal import mh as mh_driver, score


SETTINGS = ("baseline", "rho025", "rho050", "rho075", "poisson", "logistic_raw_scale",
            "weak_signal", "low_snr", "p_gt_n")
MH_SETTINGS = ("rho025", "rho050", "rho075", "poisson", "logistic_raw_scale")
SEEDS = tuple(range(400, 410))
METHODS = {"rat": "RAT-Flow", "affine": "Generic affine", "semantic_affine_control": "Thinner partition"}
LABELS = dict(baseline="Gaussian baseline", rho025="AR(1) ρ=.25", rho050="AR(1) ρ=.50",
              rho075="AR(1) ρ=.75", poisson="Poisson", logistic_raw_scale="Synthetic logistic",
              weak_signal="Weak signal", low_snr="Low SNR", p_gt_n="High-dimensional")


def single_row(path):
    frame = pd.read_csv(path)
    if len(frame) != 1:
        raise ValueError(f"Expected a single result in {path}")
    return frame.iloc[0].to_dict()


def collect_vi(work):
    rows = []
    frozen = read_json(score.PROTOCOL)
    for setting in SETTINGS:
        for seed in SEEDS:
            case = read_json(work / "cases" / setting / f"seed_{seed}.json")
            if (case["setting"], case["seed"]) != (setting, seed):
                raise ValueError(f"Case identity differs: {setting} {seed}")
            for method, label in METHODS.items():
                run = work / "runs" / setting / f"seed_{seed}" / method
                fit = read_json(run / "fit.json")
                row = single_row(run / "score.csv")
                for obj in (row, fit):
                    if (obj["setting"], obj["seed"], obj["method"]) != (setting, seed, method):
                        raise ValueError(f"Result identity differs: {run}")
                score.verify_fit(run, fit, frozen)
                score.validate_metrics(row)
                identities = {
                    "fit_sha256": file_digest(run / "fit.json"),
                    "posterior_sha256": file_digest(run / "posterior.npz"),
                    "weights_sha256": fit["weights_sha256"],
                    "protocol_sha256": fit["protocol_sha256"],
                    "code_sha256": fit["code_sha256"],
                    "config_sha256": fit["config_sha256"],
                    "formal_scorer_sha256": file_digest(Path(score.__file__)),
                    **{k + "_sha256": case[k + "_sha256"] for k in ("data", "reference", "donor_parameters")},
                }
                if any(row[k] != v for k, v in identities.items()):
                    raise ValueError(f"Fit, posterior, scoring or input fingerprint differs: {run}")
                pairs = pd.read_csv(run / "pairs.csv")
                active = pd.read_csv(run / "features.csv").query("true_beta != 0")
                predictions = pd.read_csv(run / "predictions.csv")
                if (len(pairs), len(active), len(predictions)) != (10, 10, case["n_test"]):
                    raise ValueError(f"Expected pair, feature or held-out detail missing: {run}")
                if (pairs.pairwise_SKL.count(), active.marginal_SKL.count()) != (row["valid_pairs"], row["valid_marginals"]):
                    raise ValueError(f"SKL denominators differ from detailed files: {run}")
                prediction = "test_MSE" if case["family"] == "gaussian" else "test_NLL"
                np.testing.assert_allclose(
                    [pairs.pairwise_SKL.median(), active.marginal_SKL.median(), active.marginal_W1.median(), predictions.loss.mean()],
                    [row["pairwise_SKL"], row["marginal_SKL"], row["marginal_W1"], row[prediction]])
                row.update(method=label, method_id=method)
                rows.append(row)
    result = pd.DataFrame(rows)
    paired = result.groupby(["setting", "seed"])[["data_sha256", "reference_sha256", "donor_parameters_sha256"]]
    if len(rows) != 270 or paired.nunique().ne(1).any().any():
        raise ValueError("The three methods must share each of the 90 matched inputs")
    return result


def collect_mh(work, vi):
    rows, chains = [], []
    data_hashes = vi.groupby(["setting", "seed"]).data_sha256.first()
    for setting in MH_SETTINGS:
        for seed in SEEDS:
            path = work / "mh" / setting / f"seed_{seed}"
            meta = read_json(path / "mh_metadata.json")
            r = single_row(path / "mh_runtime_summary.csv")
            detail = pd.read_csv(path / "mh_chain_summary.csv")
            if (meta["setting"], meta["seed"], r["setting"], r["seed"]) != (setting, seed, setting, seed):
                raise ValueError(f"Incorrect MH setting or seed: {path}")
            expected = dict(n_chains=8, n_iter_per_chain=50000, warmup_per_chain=10000,
                            postwarmup_per_chain=40000, thinning=1, proposal_scale_initial=.1,
                            execution="sequential_chains", stopping_rule="fixed_iterations",
                            full_log_posterior_evaluations=8 * (1 + 50000 * (2 * r["p"] + 1)))
            if any(r[k] != v for k, v in expected.items()) or meta["data_sha256"] != data_hashes[setting, seed]:
                raise ValueError(f"Incorrect MH protocol, evaluation count or input: {path}")
            np.testing.assert_array_equal(detail.chain, np.arange(1, 9))
            np.testing.assert_array_equal(detail.chain_seed, seed + np.arange(1, 9) * 100000)
            if not ((detail.n_iter == 50000) & (detail.warmup == 10000) & (detail.postwarmup == 40000)).all():
                raise ValueError(f"Incorrect per-chain budget: {path}")
            if not (np.isfinite(detail.runtime_s) & (detail.runtime_s > 0)).all():
                raise ValueError(f"Missing chain time: {path}")
            np.testing.assert_allclose(detail.runtime_s.sum(), r["mh_runtime_s"], rtol=1e-8, atol=.01)
            timings = [meta[k] for k in ("job_wall_s", "peak_RSS_MiB", "r_process_wall_s")] + [r["total_runtime_s"]]
            if not np.isfinite(timings).all() or min(timings) <= 0 or r["mh_runtime_s"] <= 200:
                raise ValueError(f"Implausible slow-MH timing or RSS: {path}")
            for name in ("legacy_source_sha256_lf", "effective_source_sha256", "config_sha256"):
                digest = meta[name]
                if not isinstance(digest, str) or len(digest) != 64:
                    raise ValueError(f"Missing MH fingerprint {name}: {path}")
            if not meta["host"] or not meta["cpu_model"]:
                raise ValueError(f"Missing MH CPU metadata: {path}")
            attempt = path / meta["attempt"]
            if (meta["legacy_source_sha256_lf"] != mh_driver.LEGACY_LF
                    or meta["effective_source_sha256"] != file_digest(attempt / "run_mh.R")
                    or meta["config_sha256"] != file_digest(attempt / "config.json")
                    or (attempt / "run_mh.R").read_bytes() != mh_driver.effective_source(meta["family"]).encode()):
                raise ValueError(f"MH kernel or case configuration differs from recovered source: {path}")
            row = {**r, **{k: meta[k] for k in ("r_process_wall_s", "job_wall_s", "peak_RSS_MiB", "host", "cpu_model",
                     "legacy_source_sha256_lf", "effective_source_sha256", "config_sha256", "data_sha256", "train_sha256")}}
            rows.append(row)
            chains.append(detail.assign(setting=setting, seed=seed))
    result = pd.DataFrame(rows)
    if result.legacy_source_sha256_lf.nunique() != 1:
        raise ValueError("Multiple historical MH implementations detected")
    return result, pd.concat(chains, ignore_index=True)


def vi_summary(vi):
    specs = {k + "_mean": (k, "mean") for k in (*score.METRICS, "test_MSE", "test_NLL")}
    specs.update({k + "_median": (k, "median") for k in ("pairwise_SKL", *score.TIMING)})
    specs.update(peak_RSS_MiB_max=("peak_RSS_MiB", "max"), seeds=("seed", "size"),
                 valid_pairs=("valid_pairs", "sum"), valid_marginals=("valid_marginals", "sum"))
    return vi.groupby(["setting", "method"], sort=False).agg(**specs).reset_index()


def execution_history(work):
    submissions = pd.read_csv(work / "monitoring/submissions.csv", dtype=str, keep_default_na=False)
    if submissions.empty:
        raise ValueError("Submission history is empty")
    entries = [f"{r.kind} {r.job_id} ({r.indices}, {r.reason})" for r in submissions.itertuples()]
    history = ["Slurm submissions were " + ", ".join(entries) + "."]
    path = work / "monitoring/accounting.psv"
    if path.exists():
        cols = pd.read_csv(path, sep="|", dtype=str)
        if {"JobID", "State"}.issubset(cols):
            unique_jobs = cols[~cols.JobID.str.contains(r"\.", na=False)]
            bad = unique_jobs[~unique_jobs.State.eq("COMPLETED")]
            if not bad.empty:
                history.append("Other recorded job states were " + ", ".join(
                    f"{r.JobID} {r.State}" for r in bad.itertuples()) + ".")
    return " ".join(history)


def fmt(value):
    if pd.isna(value):
        return "—"
    return f"{value:.4g}"


def report(work, out, vi, summary, mh, mh_summary):
    omitted = vi[vi.valid_pairs.lt(10) | vi.valid_marginals.lt(10)]
    history = execution_history(work)
    ticks = chr(96)
    protocol = Path(os.path.relpath(score.PROTOCOL, out)).as_posix()
    lines = ["# Unified camera-ready rerun", "",
             f"Seeds 400–409 completed all {len(vi)} VI fits and {len(mh)} slow-MH benchmarks (400 sequential chains in total). "
             "RAT trained for 800 epochs and the two controls for 1,100. Each reported posterior contains 5,000 draws. "
             "High-dimensional RAT uses epoch 300 on every seed. Thinner partition retains the pilot’s five blocks "
             "(first and second contiguous halves of s, first and second contiguous halves of u, and t).", "",
             f"[Frozen protocol]({protocol}) · SHA-256 {ticks}{file_digest(score.PROTOCOL)}{ticks}", "", history, "",
             "## VI results", "",
             "The posterior distances within each seed are medians over ten prespecified active pairs or ten active coefficients. "
             "Across seeds, selection and prediction entries are means. Prediction is test MSE for Gaussian outcomes and posterior predictive NLL for Poisson and logistic outcomes.", "",
             "| Setting | Method | Pairwise SKL mean / median | Marginal SKL | Marginal W1 | TPR / FPR | AUROC / AUPRC | Support size | Prediction | Fit / draw / total (s), median | Peak RSS (MiB), median / max |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary.to_dict("records"):
        def group(*keys):
            return " / ".join(fmt(r[k]) for k in keys)
        pred = "test_NLL_mean" if r["setting"] in ("poisson", "logistic_raw_scale") else "test_MSE_mean"
        values = [LABELS[r["setting"]], r["method"], group("pairwise_SKL_mean", "pairwise_SKL_median"),
                  group("marginal_SKL_mean"), group("marginal_W1_mean"), group("TPR_mean", "FPR_mean"),
                  group("AUROC_mean", "AUPRC_mean"), group("support_size_mean"), group(pred),
                  group("fit_seconds_median", "generation_seconds_median", "total_seconds_median"),
                  group("peak_RSS_MiB_median", "peak_RSS_MiB_max")]
        lines.append("| " + " | ".join(values) + " |")
    if not omitted.empty:
        lines.extend(["", f"In {len(omitted)} fits, at least one individual KDE was singular. "
                      "The per-seed table gives each affected coordinate, source and valid denominator. "
                      "All reported per-seed medians are finite."])
    else:
        lines.extend(["", "All ten pairs and ten marginals yielded finite SKL estimates in every fit."])
    lines.extend(["", "## Slow-MH runtime", "",
                  "Each row summarizes ten jobs. The Gaussian settings use the recovered R script verbatim. Poisson and logistic substitute the archived family likelihood in that kernel. "
                  "Chain sum uses the eight sequential sampler timings. R total includes R-side overhead. Job wall includes preparation and the launcher. Peak RSS covers the R process.", "",
                  "| Setting | Seeds | Chain sum (s), median | R total (s), median | Job wall (s), median | Peak RSS (MiB), median / max |",
                  "|---|---:|---:|---:|---:|---:|"])
    for r in mh_summary.itertuples():
        lines.append(f"| {LABELS[r.setting]} | {r.seeds} | {fmt(r.chain_sum_median_s)} | {fmt(r.r_total_median_s)} | "
                     f"{fmt(r.job_wall_median_s)} | {fmt(r.peak_RSS_median_MiB)} / {fmt(r.peak_RSS_max_MiB)} |")
    lines.extend(["", "[VI per seed](vi_per_seed.csv) · [VI summaries](vi_summary.csv) · "
                  "[MH per seed](mh_per_seed.csv) · [MH per chain](mh_per_chain.csv) · [MH summaries](mh_summary.csv)", "",
                  f"The HPC directory is {ticks}{work}{ticks}. Matched inputs are under {ticks}cases/{ticks}, "
                  f"raw VI fits, weights, draws and scores under {ticks}runs/{ticks}, and MH logs and seeds under {ticks}mh/{ticks}.",
                  ""])
    return "\n".join(lines)


def summarize(work, out):
    vi = collect_vi(work)
    mh, chains = collect_mh(work, vi)
    summary = vi_summary(vi)
    mhs = mh.groupby("setting", sort=False).agg(
        seeds=("seed", "size"), chain_sum_median_s=("mh_runtime_s", "median"), r_total_median_s=("total_runtime_s", "median"),
        job_wall_median_s=("job_wall_s", "median"), peak_RSS_median_MiB=("peak_RSS_MiB", "median"),
        peak_RSS_max_MiB=("peak_RSS_MiB", "max")).reset_index()
    content = report(work, out, vi, summary, mh, mhs)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("vi_per_seed", vi), ("vi_summary", summary), ("mh_per_seed", mh),
                       ("mh_per_chain", chains), ("mh_summary", mhs)):
        save_table(data, out / (name + ".csv"))
    tmp = out / "REPORT.md.partial"
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(out / "REPORT.md")
    print(f"Verified {len(vi)} VI cells, {len(mh)} MH jobs, {len(chains)} MH chains. {out / 'REPORT.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.work.resolve(), args.out.resolve())
