"""Add Slurm elapsed time and batch-step MaxRSS to the verified MH summaries."""
import argparse
from collections import Counter
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd


MH = ("rho025", "rho050", "rho075", "poisson", "logistic_raw_scale")
LABEL = ("AR(1) ρ=.25", "AR(1) ρ=.50", "AR(1) ρ=.75", "Poisson", "Synthetic logistic")


def accounting(path, job):
    records = pd.read_csv(path, sep="|", dtype=str, keep_default_na=False)
    records.columns = records.columns.str.strip()
    records["JobID"] = records.JobID.str.strip()
    relevant = records.JobID.str.fullmatch(re.escape(job) + r"_[0-9]+(?:\.batch)?")
    records = records.loc[relevant].set_index("JobID", verify_integrity=True)
    keys = [f"{job}_{i}" for i in range(50)]
    if set(records.index) != set(keys + [k + ".batch" for k in keys]) or not records.State.str.strip().eq("COMPLETED").all():
        raise ValueError(f"Expected 50 completed array tasks and 50 completed batch steps for {job}")
    data = []
    for i, key in enumerate(keys):
        seconds = int(records.at[key, "ElapsedRaw"])
        raw = records.at[key + ".batch", "MaxRSS"].strip().upper()
        parsed = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KMGTPE]?)(?:IB|B)?", raw)
        if not parsed:
            raise ValueError(f"Unknown sacct MaxRSS {raw!r}: {key}")
        # Slurm reports RSS in KiB by default. An explicit suffix overrides the unit.
        power = {"": -1, "K": -1, "M": 0, "G": 1, "T": 2, "P": 3, "E": 4}[parsed[2]]
        mib = float(parsed[1]) * 1024 ** power
        if seconds <= 0 or not 0 < mib < np.inf:
            raise ValueError(f"Missing runtime or peak RSS: {key}")
        data.append(dict(setting=MH[i // 10], seed=400 + i % 10, slurm_task=key,
                         job_wall_s=seconds, peak_RSS_MiB=mib))
    return pd.DataFrame(data)


def retry_history(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    retry = frame[frame.kind.isin(["vi-retry", "vi-hd-retry"])]
    counts = Counter()
    for row in retry.itertuples():
        reason = re.sub(r"^retry of [0-9]+:\s*", "", row.reason)
        for part in row.indices.split("%")[0].split(","):
            a, _, b = part.partition("-")
            counts[reason] += int(b or a) - int(a) + 1
    text = []
    for reason, count in counts.items():
        module = re.fullmatch(r"ModuleNotFoundError: No module named ['\x22]([^'\x22]+)['\x22]", reason)
        if module:
            text.append(f"{count} VI task attempts failed during import of {module[1]} and were retried.")
        else:
            text.append(f"{count} VI task attempts were retried after {reason}.")
    if counts:
        text.append("The retries used the frozen configuration.")
    else:
        text.append("The submission ledger records no VI retries.")
    summaries = frame[frame.kind.str.contains("summary") & ~frame.reason.eq("initial")]
    if not summaries.empty:
        text.append(f"The summary job was resubmitted {len(summaries)} time" + ("." if len(summaries) == 1 else "s."))
    return " ".join(text)


def kde_detail(vi):
    missing = vi[vi.valid_pairs.lt(10) | vi.valid_marginals.lt(10)]
    text = []
    for r in missing.itertuples():
        if pd.isna(r.singular_KDE) or not r.singular_KDE:
            raise ValueError(f"Missing KDE coordinates for {r.setting}/{r.method}/{r.seed}")
        text.append(f"For {r.setting}, {r.method}, seed {r.seed}, the singular KDE coordinates (one-based) were "
                    f"{r.singular_KDE}. Pairwise SKL used {r.valid_pairs}/{r.total_pairs} pairs "
                    f"and Marginal SKL used {r.valid_marginals}/{r.total_marginals} active coefficients.")
    if text:
        text.append("All other fits had ten valid pairs and ten valid active marginals.")
    return " ".join(text) or "All ten pairs and ten marginals yielded finite SKL estimates in every fit."


def revise(results, sacct, submissions, job):
    # Keep the sealed postprocessor's original outputs in the raw accounting directory.
    # Rerunning this step starts from those same immutable inputs.
    archive = sacct.parent / "summary_before_resources"
    archive.mkdir(exist_ok=True)
    for name in ("REPORT.md", "mh_per_seed.csv", "mh_summary.csv"):
        if not (archive / name).is_file():
            shutil.copyfile(results / name, archive / name)
    raw = pd.read_csv(archive / "mh_per_seed.csv", float_precision="round_trip")
    original = raw.rename(columns={"job_wall_s": "worker_wall_s", "peak_RSS_MiB": "R_peak_RSS_MiB"})
    for k in ("worker_wall_s", "R_peak_RSS_MiB"):
        if not (np.isfinite(original[k]) & original[k].gt(0)).all():
            raise ValueError(f"Missing {k}")
    per = original.merge(accounting(sacct, job), on=["setting", "seed"], validate="one_to_one", how="outer", indicator=True)
    if len(per) != 50 or not per["_merge"].eq("both").all():
        raise ValueError("MH setting-seed records differ between the verified run and sacct")
    per.drop(columns="_merge", inplace=True)
    summary = per.groupby("setting").agg(
        seeds=("seed", "size"), chain_sum_median_s=("mh_runtime_s", "median"),
        r_total_median_s=("total_runtime_s", "median"), worker_wall_median_s=("worker_wall_s", "median"),
        job_wall_median_s=("job_wall_s", "median"), R_peak_RSS_median_MiB=("R_peak_RSS_MiB", "median"),
        R_peak_RSS_max_MiB=("R_peak_RSS_MiB", "max"), peak_RSS_median_MiB=("peak_RSS_MiB", "median"),
        peak_RSS_max_MiB=("peak_RSS_MiB", "max")).reindex(MH)
    mh_text = [
        "Each setting has ten slow-MH jobs. The correlated Gaussian runs use the recovered manuscript R script. "
        "Poisson and logistic replace its Gaussian likelihood with the corresponding archived likelihood. "
        "Each chain sum covers eight sequential R chains. R total includes the sampler’s R-side overhead. "
        "Job wall covers the Slurm allocation, and batch peak RSS is the MaxRSS recorded for its single batch step. "
        "The per-seed CSV also gives the Python worker’s wall time and GNU time’s R-process wall time and peak RSS.",
        "",
        "| Setting | Chain sum (s), median | R total (s), median | Job wall (s), median | R peak (MiB), median / max | Batch peak (MiB), median / max |",
        "|---|---:|---:|---:|---:|---:|"]
    for row, label in zip(summary.itertuples(), LABEL):
        mh_text.append(f"| {label} | {row.chain_sum_median_s:.1f} | {row.r_total_median_s:.1f} | {row.job_wall_median_s:.1f} | "
                       f"{row.R_peak_RSS_median_MiB:.1f} / {row.R_peak_RSS_max_MiB:.1f} | "
                       f"{row.peak_RSS_median_MiB:.1f} / {row.peak_RSS_max_MiB:.1f} |")
    report = (archive / "REPORT.md").read_text(encoding="utf-8")
    head, sep, body = report.partition("Slurm submissions were ")
    if not sep or "## VI results" not in body:
        raise ValueError("Cannot identify the original execution-history paragraph")
    vi, sep, tail = body[body.index("## VI results"):].partition("## Slow-MH runtime")
    links = tail.find("[VI per seed]")
    if not sep or links < 0:
        raise ValueError("Cannot identify the original MH table and file links")
    last_row = vi.rstrip().rindex("\n|")
    last_row_end = vi.index("\n", last_row + 1)
    vi = vi[:last_row_end] + "\n\n" + kde_detail(pd.read_csv(results / "vi_per_seed.csv")) + "\n\n"
    text = head + retry_history(submissions) + "\n\n" + vi + "## Slow-MH runtime\n\n" + "\n".join(mh_text) + "\n\n" + tail[links:]
    for name, frame in (("mh_per_seed", per), ("mh_summary", summary.reset_index())):
        tmp = results / (name + ".csv.partial")
        frame.to_csv(tmp, index=False)
        tmp.replace(results / (name + ".csv"))
    tmp = results / "REPORT.md.partial"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(results / "REPORT.md")
    print(f"Matched all {len(per)} completed MH tasks and batch steps. {results / 'REPORT.md'}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "sacct", "submissions"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--job-id", required=True)
    opts = cli.parse_args()
    revise(opts.results, opts.sacct, opts.submissions, opts.job_id)
