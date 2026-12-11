"""Summarize the accepted formal runs; leave incomplete or failed runs in their attempt directories."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from .data import file_digest, read_json
from .plan import MATRIX, REAL


POSTERIOR = ["pairwise_SKL", "marginal_SKL", "Wasserstein_SW2"]
SELECTION = ["PIP_RMSE", "Brier", "TPR", "FPR", "AUROC", "AUPRC", "support_size"]
CONTROLS = ["negative_control_false_inclusions", "negative_controls", "negative_control_false_inclusion_rate"]
SACCT_COLUMNS = ["JobIDRaw", "JobID", "JobName", "State", "ExitCode", "ElapsedRaw", "AllocCPUS",
                 "ReqMem", "MaxRSS", "TotalCPU", "NodeList"]


def numeric_rss(text):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGTPE]?)(?:i?B)?", text.strip(), re.I)
    if not match:
        return None
    # Slurm reports an unsuffixed MaxRSS in KiB; suffixed units use powers of 1024.
    unit = match.group(2).upper() or "K"
    return float(match.group(1)) * 1024 ** ("KMGTPE".index(unit) - 1)


def accounting(path):
    found = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for fields in csv.reader(stream, delimiter="|"):
            if not fields or not fields[0].strip() or fields[0].strip() == "JobIDRaw":
                continue
            if len(fields) < len(SACCT_COLUMNS):
                raise ValueError(f"Malformed sacct record under {path}")
            r = dict(zip(SACCT_COLUMNS, (v.strip() for v in fields)))
            ids = {r["JobIDRaw"].split(".")[0], r["JobID"].split(".")[0]}
            step = r["JobID"].partition(".")[2]
            if step and step != "batch" and not step.isdecimal():
                continue
            for job in ids:
                saved = found.setdefault(job, dict(maxrss_mib=None, request="", alloc_cpus="", node=""))
                measured = numeric_rss(r["MaxRSS"])
                if measured is not None:
                    saved["maxrss_mib"] = max(measured, saved["maxrss_mib"] or 0)
                if not step:
                    saved.update(request=r["ReqMem"], alloc_cpus=r["AllocCPUS"], node=r["NodeList"])
    return found


def lookup_job(sacct, phase):
    keys = [str(phase.get("job_id", "")), f'{phase.get("array_job_id")}_{phase.get("array_index")}']
    matches = [sacct[k] for k in keys if k in sacct]
    return next((r for r in matches if r["maxrss_mib"] is not None), matches[0] if matches else {})


def resource(attempt, stage, setting, seed, method, sacct):
    record = read_json(attempt / "phases" / (stage + (f"_{method}" if method else "") + ".json"))
    acct = lookup_job(sacct, record)
    return dict(setting=setting, seed=seed, stage=stage, method=method or "shared",
                job_id=record["job_id"], array_job_id=record.get("array_job_id"), array_index=record.get("array_index"),
                wall_s=record["wall_s"], user_cpu_s=record["user_cpu_s"], system_cpu_s=record["system_cpu_s"],
                cpu_s=record["user_cpu_s"]+record["system_cpu_s"], allocated_core_seconds=record["allocated_core_seconds"],
                allocated_cores=record["allocated_cores"], allocated_memory=record.get("allocated_memory"),
                phase_peak_rss_MiB=record["peak_rss_kib"]/1024, attempt=attempt.name,
                job_step_MaxRSS_MiB=acct.get("maxrss_mib"), Slurm_ReqMem=acct.get("request"), node=acct.get("node"))


def scalar_summary(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not x.size:
        return dict(n=0, mean=None, median=None, SD=None, q025=None, q25=None, q75=None, q975=None)
    quantiles = np.quantile(x, [.025,.25,.5,.75,.975])
    return dict(n=len(x), mean=x.mean(), median=quantiles[2], SD=x.std(ddof=1) if len(x)>1 else None,
                q025=quantiles[0],q25=quantiles[1],q75=quantiles[3],q975=quantiles[4])


def main_summary(raw, groups):
    rows = []
    rng = np.random.default_rng(2027)
    for g in groups:
        setting = g["setting"]
        methods = list(g["rows"])
        subset = raw[raw.setting == setting]
        pred = "test_NLL" if setting in {"poisson", "logistic_raw_scale", "gse32448"} else "test_MSE"
        for metric in POSTERIOR + (CONTROLS if setting in REAL else SELECTION) + [pred]:
            wide = subset.pivot(index="seed",columns="method",values=metric).reindex(index=g["seeds"],columns=methods)
            values = wide.to_numpy(dtype=float)
            values = values[np.isfinite(values).all(axis=1)]
            n = len(values)
            draws = rng.integers(n, size=(5000,n)) if n>1 else None
            for col, method in enumerate(methods):
                row = dict(setting=setting, method=method, metric=metric, scheduled_n=len(g["seeds"]))
                if setting in REAL:
                    row.update(seed=400, paired_valid_n=n, observed=wide.iloc[0,col])
                else:
                    stats = scalar_summary(values[:,col])
                    row.update(paired_valid_n=stats.pop("n"), **stats)
                    if draws is not None:
                        low, high = np.quantile(values[:,col][draws].mean(axis=1), [.025,.975])
                        row.update(mean_ci95_lower=low, mean_ci95_upper=high)
                rows.append(row)
    return pd.DataFrame(rows)


def grouped_summary(frame, keys, metrics):
    rows=[]
    for ids,g in frame.groupby(keys,sort=False,dropna=False):
        for metric in metrics:
            if metric not in g or not g[metric].notna().any():
                continue
            rows.append(dict(zip(keys,ids), metric=metric, **scalar_summary(g[metric])))
    return rows


def collect(root, plan):
    measured = accounting(root/"monitoring/accounting.psv")
    scores, timing, phases, mcmc, reference_seeds = [], [], [], [], set()
    benchmark_data = {}
    for g in plan["settings"]:
        setting = g["setting"]
        seeds = [400] if setting in REAL else list(range(400,500))
        if g["seeds"] != seeds:
            raise ValueError(f"Wrong seed list for {setting}")
        for seed in seeds:
            run_dir = root/"runs"/setting/f"seed_{seed}"
            accepted = read_json(run_dir/"accepted.json")
            attempt = (root/accepted["attempt"]).resolve()
            if not attempt.is_relative_to(root):
                raise ValueError(f"Accepted attempt path escapes run: {attempt}")
            data = read_json(attempt/"data/data.json")
            ref = read_json(attempt/"reference/reference.json")
            expected = (setting, seed, plan["matrix_sha256"])
            for artifact in (data,ref):
                if (artifact["setting"],artifact["seed"],artifact["matrix_sha256"]) != expected:
                    raise ValueError(f"Wrong matrix or run identity: {attempt}")
            if ref["retained_draws"] != 5000 or ref["data_sha256"] != data["data_sha256"]:
                raise ValueError(f"Reference mismatch: {attempt}")
            if seed == 400:
                benchmark_data[setting] = data["data_sha256"]
            ref_draws = attempt/"reference"/ref["reference_dir"]/"mcmc_beta_draws.csv.gz"
            if not ref_draws.is_file() or not ref_draws.stat().st_size:
                raise FileNotFoundError(ref_draws)
            reference_seeds.add((setting,seed))
            for stage in ("data","reference"):
                phases.append(resource(attempt,stage,setting,seed,None,measured))
            timing.extend([
                dict(setting=setting,seed=seed,method="shared data",generation_s=data["data_generation_preprocessing_s"],
                     serialization_s=data["serialization_s"],total_wall_s=phases[-2]["wall_s"]),
                dict(setting=setting,seed=seed,method="R ESS",reference_generation_s=ref["reference_generation_s"],
                     decode_and_metrics_s=ref["decode_and_reference_metrics_s"],serialization_s=ref["serialization_s"],
                     total_wall_s=phases[-1]["wall_s"])])
            fits = {}
            for method,row in g["rows"].items():
                method_dir = attempt/"methods"/method
                fit = read_json(method_dir/"fit/fit.json")
                fits[method] = fit
                eval_meta = read_json(method_dir/"score/score.json")
                key = setting,seed,method
                for artifact in (fit,eval_meta):
                    if (artifact["setting"],artifact["seed"],artifact["method"])!=key or artifact["data_sha256"]!=data["data_sha256"]:
                        raise ValueError(f"Mismatched fit or scoring metadata: {method_dir}")
                if fit["frozen_matrix_row"]!=row or fit["draws"]!=5000 or eval_meta["reference_sha256"]!=ref["draw_sha256"]:
                    raise ValueError(f"Mismatched draws, reference or frozen configuration: {method_dir}")
                draws_path=method_dir/"fit/posterior.npz"
                if not draws_path.is_file() or not draws_path.stat().st_size:
                    raise FileNotFoundError(draws_path)
                records=pd.read_csv(method_dir/"score/scores.csv")
                if len(records)!=1:
                    raise ValueError(f"Expected exactly one score row: {method_dir}")
                obs=records.iloc[0].to_dict()
                if (obs["setting"],obs["seed"],obs["method"])!=key or obs["draws"]!=5000:
                    raise ValueError(f"Incorrect score key: {method_dir}")
                if setting in REAL:
                    if any(m in obs for m in SELECTION) or obs["negative_controls"] != (12 if setting=="boston" else 30):
                        raise ValueError(f"Incorrect real-world selection protocol: {method_dir}")
                scores.append(dict(**obs,attempt=accepted["attempt"],data_sha256=data["data_sha256"],
                                   reference_sha256=ref["draw_sha256"],posterior_sha256=eval_meta["posterior_sha256"]))
                for stage in ("fit","score"):
                    phases.append(resource(attempt,stage,setting,seed,method,measured))
                timing.append(dict(setting=setting,seed=seed,method=method,
                    fitting_including_checkpoint_s=fit["fit_seconds"],training_excluding_checkpoint_s=fit["phase_seconds"]["training_excluding_checkpoint"],
                    checkpoint_selection_s=fit["checkpoint_selection_seconds"],replay_s=fit["checkpoint_replay_seconds"],
                    posterior_generation_5000_s=fit["generation_seconds"],fit_serialization_s=fit["serialization_seconds"],
                    metric_s=eval_meta["metric_s"],score_serialization_s=eval_meta["serialization_s"],
                    compute_fit_plus_generation_s=fit["fit_seconds"]+fit["generation_seconds"],
                    fit_and_score_process_wall_s=phases[-2]["wall_s"]+phases[-1]["wall_s"]))
            if setting in {"p_gt_n","gse32448"}:
                rat_t = next(r for r in reversed(timing) if r["setting"]==setting and r["seed"]==seed and r["method"]=="rat")
                rat_t["donor_fitting_s"]=fits["mfvb"]["fit_seconds"]
                rat_t["compute_fit_plus_generation_including_donor_s"]=rat_t["compute_fit_plus_generation_s"]+fits["mfvb"]["fit_seconds"]
        mhdir=root/"mh"/setting/"seed_400"
        mh=read_json(mhdir/"summary.json")
        protocol=read_json(mhdir/"protocol.json")
        if protocol["data_sha256"]!=benchmark_data[setting]:
            raise ValueError(f"MH and formal fits used different datasets: {mhdir}")
        if (mh["setting"],mh["seed"],mh["chains"],mh["initial_iterations"],mh["warmup_per_chain"],mh["thinning"],mh["converged"])!=(setting,400,8,50000,10000,1,True):
            raise ValueError(f"Missing completed convergence result: {mhdir}")
        mhkeys=("setting","seed","chains","initial_iterations","iterations_per_chain","retained_per_chain",
                "warmup_per_chain","extension_required","extension_sweeps_per_chain","max_rhat","min_bulk_ess","min_tail_ess",
                "min_bulk_ess_per_second","min_tail_ess_per_second","max_seconds_per_bulk_ess","max_seconds_per_tail_ess",
                "mean_acceptance","one_chain_wall_mean_s","eight_chain_parallel_wall_s","serial_equivalent_wall_s",
                "chain_cpu_s","allocated_chain_core_seconds","peak_chain_rss_bytes","extension_parallel_wall_s")
        mcmc.append({k:mh[k] for k in mhkeys})
        complete_mh_attempts=0
        for statefile in sorted((mhdir/"attempts").glob("*/status.json")):
            state=read_json(statefile)["state"]
            if state not in ("completed","continuation"):
                continue
            mh_phase=resource(statefile.parent,"mh",setting,400,None,measured)
            mh_phase.update(method="eight-chain MH",attempt_status=state)
            phases.append(mh_phase)
            complete_mh_attempts+=int(state=="completed")
        if complete_mh_attempts!=1:
            raise ValueError(f"Expected exactly one completed MH attempt under {mhdir}")
    if (len(reference_seeds),len(scores),len(mcmc))!=(902,2404,11):
        raise ValueError(f"Incomplete plan, references/fits/MH: {len(reference_seeds)}/{len(scores)}/{len(mcmc)}")
    return tuple(pd.DataFrame(t) for t in (scores,timing,phases,mcmc))


def summarize(root):
    root=root.resolve()
    plan=read_json(root/"manifests/plan.json")
    digest=file_digest(root/"snapshot"/MATRIX)
    if digest!=plan["matrix_sha256"]:
        raise ValueError("The submitted matrix differs from the snapshot")
    scores,timing,phases,mcmc=collect(root,plan)
    out=root/"summaries"
    out.mkdir(exist_ok=True)
    # Complete all inputs first. Publish each CSV atomically and the completion marker last.
    keys=["setting","method"]
    times=grouped_summary(timing,keys,[k for k in timing if k.endswith("_s")])
    timekeys=("one_chain_wall_mean_s","eight_chain_parallel_wall_s","serial_equivalent_wall_s","chain_cpu_s","allocated_chain_core_seconds")
    for mh in mcmc.to_dict("records"):
        for k in timekeys:
            times.append(dict(setting=mh["setting"],method="eight-chain MH",metric=k,**scalar_summary([mh[k]])))
    pkeys=["setting","stage","method"]
    times.extend(grouped_summary(phases,pkeys,["wall_s","cpu_s","allocated_core_seconds"]))
    mem=grouped_summary(phases,pkeys,["phase_peak_rss_MiB","job_step_MaxRSS_MiB","allocated_cores"])
    for row in mem:
        sel=phases[(phases.setting==row["setting"]) & (phases.stage==row["stage"]) & (phases.method==row["method"])]
        row["allocated_memory"]= ",".join(sorted(set(sel.allocated_memory.dropna().astype(str))))
        row["Slurm_ReqMem"]= ",".join(sorted(set(sel.Slurm_ReqMem.dropna().astype(str))))
    for mh in mcmc.to_dict("records"):
        mem.append(dict(setting=mh["setting"],stage="MH",method="eight-chain MH",metric="peak_single_chain_rss_MiB",
                        **scalar_summary([mh["peak_chain_rss_bytes"] / 1024**2])))
    tables={"per_seed_scores":scores,"per_seed_timing":timing,"per_phase_resources":phases,
            "main":main_summary(scores,plan["settings"]),"runtime":pd.DataFrame(times),
            "memory":pd.DataFrame(mem),"mcmc":mcmc}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for name,frame in tables.items():
            frame.to_csv(Path(tmp)/(name+".csv"),index=False)
        note=dict(matrix_sha256=digest,simulation_seeds=list(range(400,500)),real_seed=400,accepted_fits=len(scores),
                  fresh_references=902,completed_MH_benchmarks=len(mcmc),ci="Seed-paired bootstrap of the mean: 5000 resamples, RNG 2027, percentile 95%. Single-cohort rows report the observation.")
        (Path(tmp)/"complete.json").write_text(json.dumps(note,indent=2)+"\n",encoding="utf-8")
        for name in (*[k+".csv" for k in tables],"complete.json"):
            os.replace(Path(tmp)/name,out/name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    summarize(parser.parse_args().root)
