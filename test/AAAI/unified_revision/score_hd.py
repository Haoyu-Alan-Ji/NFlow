"""Evaluate and rank the reference-informed high-dimensional RAT tuning panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from threadpoolctl import threadpool_limits

from Python.metric import _active_pairs
from test.AAAI.camera_ready_hpc.data import file_digest, read_json
from test.AAAI.camera_ready_hpc.score import evaluate
from test.AAAI.unified_camera_ready.score import ROOT, read_reference, rel, save_table

BASE = ROOT / "data/ratflow/unified_revision"
RUNS = BASE / "p_gt_n/runs"
OUT = ROOT / "results/ratflow/unified_revision"
EPOCHS = tuple(range(100, 801, 100))
SEEDS = tuple(range(400, 410))
BENCHMARK = 2.2838  # Historical seed-400 semantic control, descriptive only.
CONFIG_FIELDS = ("K", "temperature", "learning_rate", "lr_stage_decay", "lr_floor_fraction",
                 "elbo_samples", "gate_logit_slope", "gate_logit_offset", "slab_mean_factor", "slab_sd_factor")
METRICS = ("pairwise_SKL", "marginal_SKL", "marginal_W1", "Wasserstein_SW2", "TPR", "FPR", "AUROC",
           "AUPRC", "support_size", "PIP_RMSE", "Brier", "test_MSE")


@lru_cache(maxsize=3)
def matched_case(seed):
    case_path = BASE / f"inputs/p_gt_n/seed_{seed}/case.json"
    case = read_json(case_path)
    if (case["setting"],case["seed"]) != ("p_gt_n",seed):
        raise ValueError(f"Case identity differs: {case_path}")
    for name in ("data", "reference", "donor_parameters"):
        if file_digest(ROOT/case[name]) != case[name+"_sha256"]:
            raise ValueError(f"Unexpected {name} SHA-256: {case_path}")
    with np.load(ROOT/case["data"], allow_pickle=False) as z:
        data = dict(z)
    reference = read_reference(ROOT/case["reference"], 500)
    truth = data["beta_true"]
    active = np.flatnonzero(truth)
    pairs = _active_pairs(truth, 10)
    if data["X"].shape != (100,500) or len(active) != 10 or len(pairs) != 10:
        raise ValueError(f"Unexpected design: {case_path}")
    # Flag singular reference coordinates even if a candidate fit is still running.
    unavailable = []
    for coords in [*( (int(j),) for j in active), *pairs]:
        try:
            gaussian_kde(reference[:,coords].T)
        except (ValueError, np.linalg.LinAlgError):
            unavailable.append(",".join(str(i+1) for i in coords))
    return case,data,reference,active,pairs,"|".join(unavailable)


def score_run(run):
    run = Path(run).resolve()
    fit_path = run/"fit.json"
    fit = read_json(fit_path)
    seed = int(fit["seed"])
    case,data,reference,active,expected_pairs,missing_ref = matched_case(seed)
    if fit["method"] != "rat" or fit["setting"] != "p_gt_n" or fit["training_epochs"] != 800:
        raise ValueError(f"Unexpected run: {fit_path}")
    if seed not in SEEDS or run != RUNS/run.parent.name/f"seed_{seed}":
        raise ValueError(f"Unexpected study seed/path: {run}")
    for key in ("data_sha256", "donor_parameters_sha256"):
        if fit[key] != case[key]:
            raise ValueError(f"Mismatched inputs: {fit_path}")
    if fit["reference_sha256"] != case["reference_sha256"] or fit["case_sha256"] != file_digest(BASE/f"inputs/p_gt_n/seed_{seed}/case.json"):
        raise ValueError(f"Fit names another reference: {fit_path}")
    cfg = fit["config"]
    task = dict(setting="p_gt_n", seed=seed, method="rat")
    score_sha = file_digest(Path(__file__))
    base = dict(**task, candidate=run.parent.name, **{k:cfg[k] for k in CONFIG_FIELDS},
                stage_lengths=json.dumps(cfg["stage_lengths"],separators=(",",":")),
                training_epochs=800, fit_seconds=fit["fit_seconds"], peak_RSS_MiB=fit["peak_RSS_MiB"],
                fit_peak_RSS_MiB=fit["fit_peak_RSS_MiB"], case_path=rel(BASE/f"inputs/p_gt_n/seed_{seed}/case.json"),
                run_path=rel(run), reference_unavailable=missing_ref, fit_sha256=file_digest(fit_path),
                source_revision=fit["source_revision"], config_sha256=fit["config_sha256"],
                source_code_sha256=json.dumps(fit["source_code_sha256"],sort_keys=True,separators=(",",":")),
                all_checkpoint_archival_IO_seconds=fit["tuning_checkpoint_write_seconds"],
                fit_wall_seconds_including_tuning_checkpoint_io=fit["fit_wall_seconds_including_tuning_checkpoint_io"],
                scorer_sha256=score_sha, metric_sha256=file_digest(ROOT/"Python/metric.py"),
                evaluation_sha256=file_digest(ROOT/"test/AAAI/camera_ready_hpc/score.py"),
                **{k:case[k] for k in ("data_sha256","reference_sha256","donor_parameters_sha256")})
    with threadpool_limits(1):
        rows, detail = [], {k:[] for k in ("pairs","features","predictions")}
        for epoch in EPOCHS:
            folder = run/f"epoch_{epoch:04d}"
            draw = read_json(folder/"draw.json")
            posterior = folder/"posterior.npz"
            if (draw["epoch"],draw["draws"],draw["draw_seed"]) != (epoch,5000,seed+130000) or file_digest(posterior) != draw["posterior_sha256"]:
                raise ValueError(f"Draw identity differs: {folder}")
            if file_digest(folder/"weights.pt") != draw["weights_sha256"]:
                raise ValueError(f"Checkpoint identity differs: {folder}")
            with np.load(posterior, allow_pickle=False) as z:
                b,a,pip = z["B"],z["A"],z["pip"]
            if not np.isin(a,[0,1]).all():
                raise ValueError(f"Invalid inclusion draws: {folder}")
            start = time.perf_counter()
            stats,features,pairs,pred,defs = evaluate(task,data,b,a.astype(bool),pip,reference)
            observed = list(pairs[["j","k"]].itertuples(index=False, name=None))
            if observed != [(j+1,k+1) for j,k in expected_pairs]:
                raise ValueError("Prescribed pairs differ")
            beta_sorted = np.sort(b[:,active].astype(float),axis=0)
            w1 = np.abs(beta_sorted - np.sort(reference[:,active],axis=0)).mean(axis=0)
            features["marginal_W1"] = np.nan
            features.loc[active,"marginal_W1"] = w1
            for name,table in [("pairs",pairs),("features",features),("predictions",pred)]:
                table.insert(0,"epoch",epoch)
                detail[name].append(table)
            valid = defs["valid_pairs"]==defs["total_pairs"]==10 and defs["valid_marginals"]==defs["total_marginals"]==10
            rows.append(dict(**base, **{k:v for k,v in stats.items() if k not in task},
                             **{k:defs[k] for k in ("valid_pairs","total_pairs","valid_marginals","total_marginals")},
                             eligible=valid, epoch=epoch, checkpoint=draw["selected_checkpoint"],
                             marginal_W1=np.median(w1), generation_seconds=draw["generation_seconds"],
                             total_seconds=fit["fit_seconds"]+draw["generation_seconds"],
                             scoring_seconds=time.perf_counter()-start, posterior_path=rel(posterior),
                             weights_sha256=draw["weights_sha256"],posterior_sha256=draw["posterior_sha256"]))
    frame = pd.DataFrame(rows)
    np.testing.assert_allclose(frame.generation_seconds.sum(),fit["all_checkpoint_generation_seconds"])
    eligible = frame[frame.eligible].sort_values(["pairwise_SKL","marginal_SKL","epoch"])
    frame["selected"] = False
    if not eligible.empty:
        frame.loc[eligible.index[0],"selected"] = True
    for name,tables in detail.items():
        save_table(pd.concat(tables,ignore_index=True), run/f"checkpoint_{name}.csv")
    save_table(frame,run/"checkpoint_scores.csv")
    return frame


def seed_summary(group):
    if sorted(group.epoch) != list(EPOCHS):
        raise ValueError("Missing scheduled checkpoint")
    terminal = group.loc[group.epoch==800].iloc[0]
    chosen = group[group.selected]
    if len(chosen) != int(group.eligible.any()):
        raise ValueError("Missing or duplicate selected checkpoint")
    result = terminal.to_dict()
    for k in (*METRICS,"generation_seconds","total_seconds","eligible","valid_pairs","valid_marginals",
              "epoch","checkpoint","posterior_sha256","weights_sha256","posterior_path"):
        result["terminal_"+k] = result[k]
        result[k] = chosen.iloc[0][k] if len(chosen) else np.nan
    result["reference_informed_selection"] = True
    result["eligible_epochs"] = int(group.eligible.sum())
    result["numerical_failure"] = chosen.empty
    result["all_checkpoint_generation_seconds"] = group.generation_seconds.sum()
    result["all_checkpoint_scoring_seconds"] = group.scoring_seconds.sum()
    result["full_fit_plus_grid_draw_and_score_seconds"] = (
        result["fit_wall_seconds_including_tuning_checkpoint_io"] +
        result["all_checkpoint_generation_seconds"] + result["all_checkpoint_scoring_seconds"])
    result.pop("selected")
    result.pop("scoring_seconds")
    result["selected_epoch"] = result.pop("epoch")
    result["selected_checkpoint"] = result.pop("checkpoint")
    return result


def panel_stats(rows, by_epoch=False):
    if sorted(rows.seed) != list(SEEDS):
        raise ValueError("Candidate ranking requires all ten scheduled seeds")
    failed = ~rows.eligible.fillna(False).astype(bool)
    pair = rows.pairwise_SKL
    complete = not failed.any()
    meta = {k:rows.iloc[0][k] for k in ("candidate",*CONFIG_FIELDS)}
    if by_epoch:
        meta["epoch"] = int(rows.iloc[0].epoch)
    counts = rows.loc[~failed,"selected_epoch"].value_counts().sort_index() if not by_epoch else None
    above = (pair>BENCHMARK) & ~failed
    return dict(**meta, scheduled_seeds=10, eligible_seeds=int((~failed).sum()), numerical_failure_seeds=int(failed.sum()),
                numerical_failure_ids=",".join(str(i) for i in rows.loc[failed,"seed"]),
                seeds_above_seed400_benchmark_2p2838=int(above.sum()),
                above_benchmark_ids=",".join(str(i) for i in rows.loc[above,"seed"]),
                possible_pairs=100, valid_pairs=rows.valid_pairs.fillna(0).sum(),
                valid_marginals=rows.valid_marginals.fillna(0).sum(), possible_marginals=100,
                pairwise_SKL_mean=pair.mean() if complete else np.nan,
                pairwise_SKL_median=pair.median() if complete else np.nan,
                pairwise_SKL_SD=pair.std(ddof=1) if complete else np.nan,
                pairwise_SKL_max=pair.max() if complete else np.nan,
                marginal_SKL_mean=rows.marginal_SKL.mean() if complete else np.nan,
                marginal_W1_mean=rows.marginal_W1.mean() if complete else np.nan,
                TPR_mean=rows.TPR.mean() if complete else np.nan, FPR_mean=rows.FPR.mean() if complete else np.nan,
                support_size_mean=rows.support_size.mean() if complete else np.nan,
                test_MSE_mean=rows.test_MSE.mean() if complete else np.nan,
                fit_seconds_median=rows.fit_seconds.median(),
                generation_seconds_median=rows.generation_seconds.median() if complete else np.nan,
                total_seconds_median=rows.total_seconds.median() if complete else np.nan,
                fit_wall_seconds_including_tuning_checkpoint_io_median=rows.fit_wall_seconds_including_tuning_checkpoint_io.median(),
                all_checkpoint_generation_seconds_median=rows.all_checkpoint_generation_seconds.median() if not by_epoch else np.nan,
                all_checkpoint_scoring_seconds_median=rows.all_checkpoint_scoring_seconds.median() if not by_epoch else np.nan,
                full_fit_plus_grid_draw_and_score_seconds_median=rows.full_fit_plus_grid_draw_and_score_seconds.median() if not by_epoch else np.nan,
                peak_RSS_MiB_median=rows.peak_RSS_MiB.median(),peak_RSS_MiB_max=rows.peak_RSS_MiB.max(),
                selected_epoch_counts=",".join(f"{int(e)}:{n}" for e,n in counts.items()) if counts is not None else "")


def collect():
    paths = sorted(RUNS.glob("*/seed_*/checkpoint_scores.csv"))
    grid = pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    per_seed = pd.DataFrame([seed_summary(g) for _,g in grid.groupby(["candidate","seed"])])
    panels, common = [], []
    for candidate, g in per_seed.groupby("candidate"):
        if len(g) != 10:
            continue
        panels.append(panel_stats(g))
        for _, fixed in grid[grid.candidate==candidate].groupby("epoch"):
            common.append(panel_stats(fixed,by_epoch=True))
    OUT.mkdir(parents=True, exist_ok=True)
    save_table(grid,OUT/"p_gt_n_checkpoint_grid.csv")
    save_table(per_seed,OUT/"p_gt_n_per_seed.csv")
    if panels:
        ranking = pd.DataFrame(panels).sort_values(["numerical_failure_seeds","pairwise_SKL_mean","marginal_SKL_mean","candidate"])
        save_table(ranking,OUT/"p_gt_n_candidate_summary.csv")
        save_table(pd.DataFrame(common),OUT/"p_gt_n_common_epoch.csv")
    return per_seed


def batch(candidates,workers):
    remaining = {RUNS/candidate/f"seed_{seed}" for candidate in candidates for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running = {}
        while remaining or running:
            ready = [p for p in sorted(remaining) if (p/"fit.json").is_file()]
            for path in ready:
                if len(running) >= workers:
                    break
                remaining.remove(path)
                done = path/"checkpoint_scores.csv"
                if done.is_file():
                    cached = pd.read_csv(done)
                    if list(cached.epoch)==list(EPOCHS) and cached.fit_sha256.eq(file_digest(path/"fit.json")).all():
                        continue
                running[pool.submit(score_run,path)] = path
            if running:
                finished,_ = wait(running,timeout=5,return_when=FIRST_COMPLETED)
                for job in finished:
                    path = running.pop(job)
                    frame = job.result()
                    selected = frame.loc[frame.selected, ["epoch","pairwise_SKL","marginal_SKL"]]
                    print(path.parent.name,path.name,selected.to_dict("records"),flush=True)
            elif remaining:
                time.sleep(3)
    collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path)
    cli.add_argument("--collect",action="store_true")
    cli.add_argument("--candidates",nargs="+",help="Score each named candidate as the ten full fits finish")
    cli.add_argument("--workers",type=int,default=2)
    args = cli.parse_args()
    if args.run:
        scored = score_run(args.run)
        print(scored[["epoch","pairwise_SKL","marginal_SKL","eligible","selected"]].to_string(index=False))
    if args.collect:
        collect()
    if args.candidates:
        batch(args.candidates,args.workers)
    if not(args.run or args.collect or args.candidates):
        cli.error("Supply --run, --collect or --candidates")
