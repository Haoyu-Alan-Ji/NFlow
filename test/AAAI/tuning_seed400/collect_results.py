"""Combine the fixed seed-400 comparisons and every scored tuning attempt."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from score_fit import BINARY_SOURCE, PREFLIGHT, ROOT, TUNING, evaluate
from seed400_paths import TUNING_RESULTS


SETTINGS = ("baseline", "weak_signal", "low_snr", "p_gt_n", "logistic", "gse32448")
PUBLIC = TUNING_RESULTS


def archived_fits():
    for setting in SETTINGS:
        archive = BINARY_SOURCE if setting=="logistic" else PREFLIGHT
        methods = ["rat","mfvb"]
        if setting in ("weak_signal","low_snr","p_gt_n"):
            methods += ["odd_even","thinner"]
        for method in methods:
            prefix = archive/"vi"/setting/method
            yield setting, method, "original", prefix.with_suffix(".json"), prefix.with_name(method+"_5000.npz")
    for depth in (16,32):
        prefix = ROOT/f"data/ratflow/binomial_depth_seed400/K{depth}"
        yield "logistic","rat",f"previous_K{depth}",prefix/"rat.json",prefix/"rat_5000.npz"


def parameters(setting, method, variant, path):
    m = json.loads(path.read_text(encoding="utf-8-sig"))
    config = m.get("config", {})
    model = m.get("model_config",config.get("model_config",{}))
    schedule = m.get("schedule_config",m.get("schedule",config.get("schedule_config",{})))
    if not isinstance(schedule,dict):
        schedule = {}
    init = m.get("initialization")
    if isinstance(init,dict):
        init=init.get("pilot", init.get("description",variant))
    if not init:
        if "init_log_sd" in m:
            init=f"log SD {m['init_log_sd']}, shared threshold mean {m.get('init_shared_threshold_mean')}, SD {m.get('init_shared_threshold_sd')}"
        else:
            init=variant
    if method == "mfvb" and "init_logit" in m:
        init = m["init_logit"]
    selected_tau = m.get("selected_temperature", m.get("selected_tau"))
    tau_start = schedule.get("tau_start",m.get("tau"))
    tau_end = schedule.get("tau_end",m.get("tau"))
    trace = path.parent/"trajectory.csv"
    if m.get("selected_epoch") is not None and trace.exists() and (selected_tau is None or setting == "logistic_raw_scale"):
        log = pd.read_csv(trace)
        if {"epoch","tau"}.issubset(log):
            at_epoch = log.loc[log.epoch==m["selected_epoch"],"tau"]
            if len(at_epoch)==1:
                selected_tau = at_epoch.iloc[0]
            if setting == "logistic_raw_scale":
                tau_start, tau_end = log.tau.iloc[0], log.tau.iloc[-1]
    sampling_seconds = m.get("generation_seconds_5000")
    if sampling_seconds is None and m.get("draws") == 5000:
        sampling_seconds = m.get("generation_seconds")
    return dict(setting=setting,method=method,variant=variant,K=m.get("K",model.get("K_flow")),
                tau_start=tau_start,tau_end=tau_end,
                selected_tau=selected_tau if selected_tau is not None else m.get("tau"),
                learning_rate=schedule.get("base_lr",m.get("learning_rate",m.get("lr"))),
                lr_decay=schedule.get("stage_lr_decay"),warmup=schedule.get("warmup_epochs"),
                stages=schedule.get("n_anneal_stages"),min_stage_epochs=schedule.get("min_stage_epochs"),
                max_stage_epochs=schedule.get("max_stage_epochs"),elbo_samples=schedule.get("num_samples",m.get("elbo_samples")),
                epochs=m.get("training_epochs",m.get("epochs",m.get("epochs_requested"))),
                selected_epoch=m.get("selected_epoch"),initialization=init,checkpoint_rule=m.get("checkpoint_rule"),
                pilot_lasso_C=m.get("lasso_C"),threads=m.get("threads"),seed=400,split_seed=12345,
                posterior_draws=5000,draw_seed=m.get("draw_seed",m.get("extended_seed",m.get("posterior_seed",130400))),
                fit_metadata=path.relative_to(ROOT).as_posix(), sampling_seconds=sampling_seconds,
                sampling_source=path.relative_to(ROOT).as_posix() if sampling_seconds is not None else None,
                temperature_schedule=m.get("temperature_schedule"))


def raw_binary_results():
    comparisons = pd.read_csv(PUBLIC / "logistic_selection/skl_comparison.csv")
    rat = comparisons.loc[comparisons.reported_fit, "variant"].item()
    matched = comparisons.set_index("variant")
    timing_path = ROOT / "data/ratflow/logistic_skl_seed400/sampling_time/results.csv"
    timings = pd.read_csv(timing_path).set_index(["method", "fit"]) if timing_path.exists() else None
    for method, variant in (("rat", rat), ("mfvb", "mfvb_raw_standard")):
        record = matched.loc[variant]
        fit = ROOT / record.fit_file
        cutoff = float(record.posterior_fdp20_cutoff)
        row = evaluate("logistic_raw_scale", method, fit.parent / "posterior.npz", selection_cutoff=cutoff)
        np.testing.assert_allclose([row["pairwise_SKL"], row["marginal_SKL"], row["test_nll"]],
                                   [record.pairwise_SKL, record.marginal_SKL, record.full_test_NLL], rtol=1e-8)
        assert (row["selected_original_or_active"], row["selected_control_or_null"]) == (
            record.posterior_fdp20_TP, record.posterior_fdp20_FP)
        row.update(variant=variant, selection_rule="posterior_fdp_le_0.20", pip_cutoff=cutoff)
        config = parameters("logistic_raw_scale", method, variant, fit)
        if timings is not None:
            timing = timings.loc[(method, variant)]
            assert timing.matches_saved_B_A_PIP and timing.data_seed == config["seed"]
            assert timing.draws == config["posterior_draws"] and timing.posterior_seed == config["draw_seed"]
            assert timing.sampling_wall_s > 0 and timing.threads == config["threads"]
            config.update(sampling_seconds=float(timing.sampling_wall_s),
                          sampling_source=timing_path.relative_to(ROOT).as_posix())
        yield row, config


def main(refresh_original):
    original = list(archived_fits())
    rawfile = TUNING/"original_scores.csv"
    if refresh_original or not rawfile.exists():
        with threadpool_limits(1):
            rows = [dict(variant=variant,**evaluate(setting,method,post))
                    for setting,method,variant,_,post in original]
        pd.DataFrame(rows).to_csv(rawfile,index=False,float_format="%.10g")
    trial_scores = [pd.read_csv(rawfile)]
    configs = [parameters(s,m,v,path) for s,m,v,path,_ in original]
    for setting in SETTINGS:
        for path in sorted((TUNING/setting).glob("*/fit.json")):
            if (path.parent/"score.csv").is_file():
                frame=pd.read_csv(path.parent/"score.csv")
                assert len(frame)==1 and frame.at[0,"variant"]==path.parent.name
                trial_scores.append(frame)
                configs.append(parameters(setting,frame.at[0,"method"],path.parent.name,path))
            else:
                raise ValueError(f"Fitted candidate has no score: {path}")
    with threadpool_limits(1):
        for row, config in raw_binary_results():
            trial_scores.append(pd.DataFrame([row]))
            configs.append(config)
    full=pd.concat(trial_scores,ignore_index=True)
    keys=["setting","method","variant"]
    assert not full.duplicated(keys).any() and (full.draws==5000).all()
    full["selection_rule"] = full["selection_rule"].fillna("pip_gt_0.5")
    full["pip_cutoff"] = full["pip_cutoff"].fillna(.5)
    full["signal_scale"] = full.setting.map({"logistic": "sd_cap_1", "logistic_raw_scale": "raw_coefficients"})
    config_df = pd.DataFrame(configs)
    timing_path = ROOT / "data/ratflow/seed400_sampling_times/sampling_times.csv"
    if timing_path.is_file():
        timings = pd.read_csv(timing_path).set_index("fit_metadata", verify_integrity=True)
        measured = config_df.fit_metadata.isin(timings.index)
        source_rows = timings.loc[config_df.loc[measured, "fit_metadata"]]
        assert (source_rows.draws == 5000).all() and (source_rows.sampling_seconds > 0).all()
        config_df.loc[measured, "sampling_seconds"] = source_rows.sampling_seconds.to_numpy()
        config_df.loc[measured, "sampling_source"] = timing_path.relative_to(ROOT).as_posix()
    full = full.merge(config_df[keys+["sampling_seconds","sampling_source"]], on=keys, validate="one_to_one")
    config_df = config_df.merge(full[keys+["signal_scale","selection_rule","pip_cutoff"]], on=keys, validate="one_to_one")
    PUBLIC.mkdir(parents=True,exist_ok=True)
    fields=list(pd.read_csv(PREFLIGHT/"results/posterior_5000/scores.csv",nrows=0).columns)
    fields.remove("protocol")
    fields.insert(2,"variant")
    fields.extend(["signal_scale","selection_rule","pip_cutoff","selected_original_or_active",
                   "selected_control_or_null","sampling_seconds","sampling_source"])
    full[fields].to_csv(PUBLIC/"scores.csv",index=False,float_format="%.10g")
    config_df.to_csv(PUBLIC/"parameters.csv",index=False,float_format="%.10g")
    full.to_csv(TUNING/"diagnostics.csv",index=False,float_format="%.10g")
    print(f"{len(full)} complete comparisons at 5,000 draws")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-original",action="store_true")
    main(parser.parse_args().refresh_original)
