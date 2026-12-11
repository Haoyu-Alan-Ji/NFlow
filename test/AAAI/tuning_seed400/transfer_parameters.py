"""Collect the actual training parameters for each scored initialization arm."""
import json
import os

import pandas as pd

from seed400_paths import recorded_path
from transfer_tables import ARMS, DATA, EXTRAS, PUBLIC, ROOT, SETTINGS, inputs


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parameter_row(setting, arm):
    method, posterior, meta_path = inputs(setting, arm)
    if arm == "standard_mfvb":
        # This record identifies the archived posterior and the exact standard replay.
        meta_path = DATA / setting / arm / "fit.json"
    meta = read(meta_path)
    config = meta.get("config", {})
    data_seed = meta.get("seed", meta.get("data_seed"))
    draws = meta.get("draws_extended", meta["draws"])
    draw_seed = meta.get("extended_seed", meta.get("posterior_seed", meta.get("draw_seed")))
    assert (data_seed, meta["split_seed"], draws, draw_seed) == (400, 12345, 5000, 130400)
    if not posterior.is_file():
        raise FileNotFoundError(posterior)
    if "posterior_file" in meta:
        assert recorded_path(meta["posterior_file"]) == posterior

    init_source = meta.get("initialization_source", meta.get("initialization_file", meta.get("rat_source")))
    if init_source:
        source_path = recorded_path(init_source)
        assert source_path.is_file()
        init_source = source_path.relative_to(ROOT).as_posix()
    row = dict(setting=setting, arm=arm, method=method, family=meta.get("family",config.get("family")),
               data_seed=data_seed, training_seed=meta.get("training_seed",data_seed),
               split_seed=meta["split_seed"], draw_seed=draw_seed, draws=draws, threads=meta["threads"],
               optimizer=meta["optimizer"], checkpoint_rule=meta["checkpoint_rule"],
               initialization_source=init_source, fit_metadata=meta_path.relative_to(ROOT).as_posix())
    if method == "mfvb":
        row.update(initialization=meta["initialization"], epochs=meta["epochs"], learning_rate=meta["learning_rate"],
                   final_E_steps=meta["final_E_steps"], restarts=meta["restarts"],
                   slab_mode=meta["slab_mode"], initial_slab_variance=meta["initial_slab_variance"],
                   fitted_slab_variance=meta["fitted_slab_variance"], em_iterations=meta["em_iterations"])
        if arm == "rat_to_mfvb":
            row.update(no_active_defaults=len(meta["no_active_indices"]), sd_defaults=len(meta["sd_default_indices"]),
                       finite_unit_pips=len(meta["unit_pip_indices"]))
    else:
        model = config.get("model_config", {})
        sched = config.get("schedule_config", {})
        init = meta.get("initialization")
        if init is None:
            init = {"standard_rat": "Zero base location, log SD -2.5",
                    "mfvb_to_rat": "MFVB support and slab blocks",
                    "support_only": "MFVB support block; default RAT slab",
                    "slab_only": "MFVB slab block; default RAT support"}[arm]
        lengths = meta.get("stage_lengths", meta.get("fixed_stage_epochs"))
        if arm == "standard_rat":
            hist = pd.read_csv(meta_path.with_suffix(".trajectory.csv"), usecols=["stage","epoch_in_stage"])
            lengths = hist.groupby("stage", sort=True).epoch_in_stage.max().tolist()
        epochs = meta.get("training_epochs", meta.get("epochs"))
        if lengths:
            assert sum(lengths) == epochs
        row.update(initialization=init, K=meta.get("K",model.get("K_flow")),
                   coupling=model.get("coupling_type", meta.get("coupling")),
                   width=model.get("hidden_units",meta.get("width")),
                   hidden_layers=model.get("num_hidden_layers",meta.get("hidden_layers")),
                   tau_start=sched.get("tau_start",meta.get("tau")), tau_end=sched.get("tau_end",meta.get("tau")),
                   learning_rate=sched.get("base_lr",meta.get("learning_rate")), lr_decay=sched.get("stage_lr_decay"),
                   stage_lengths="|".join(map(str, lengths)) if lengths else None,
                   elbo_samples=sched.get("num_samples",meta.get("elbo_samples")),
                   epochs=epochs, selected_epoch=meta["selected_epoch"])
    return row


def main():
    table = pd.DataFrame([parameter_row(setting, arm) for setting in SETTINGS
                          for arm in ARMS + EXTRAS.get(setting, ())])
    protocol = ["data_seed","training_seed","split_seed","draw_seed","draws","threads","family","optimizer",
                "epochs","learning_rate","checkpoint_rule","K","coupling","width","hidden_layers","tau_start",
                "tau_end","lr_decay","stage_lengths","elbo_samples","final_E_steps","restarts","slab_mode",
                "initial_slab_variance","em_iterations"]
    for setting, group in table.groupby("setting"):
        by_arm = group.set_index("arm")[protocol]
        for standard, transferred in [("standard_rat","mfvb_to_rat"),("standard_mfvb","rat_to_mfvb")]:
            pd.testing.assert_series_equal(by_arm.loc[standard],by_arm.loc[transferred],check_names=False)
        if setting == "p_gt_n":
            for arm in ("support_only_k64_short","slab_only_k64_short","mfvb_to_rat_k64_short"):
                pd.testing.assert_series_equal(by_arm.loc["standard_rat_k64_short"],by_arm.loc[arm],check_names=False)
            pd.testing.assert_series_equal(by_arm.loc["standard_rat_k80"],by_arm.loc["mfvb_to_rat_k80"],check_names=False)
        if setting == "gse32448":
            for arm in ("support_only","slab_only"):
                pd.testing.assert_series_equal(by_arm.loc["standard_rat"],by_arm.loc[arm],check_names=False)
    order = ["setting","arm","method","family","initialization","K","coupling","width","hidden_layers",
             "tau_start","tau_end","optimizer","learning_rate","lr_decay","stage_lengths","epochs",
             "final_E_steps","elbo_samples","selected_epoch","checkpoint_rule","restarts","slab_mode",
             "initial_slab_variance","fitted_slab_variance","em_iterations","no_active_defaults","sd_defaults",
             "finite_unit_pips","data_seed","training_seed","split_seed","draw_seed","draws","threads",
             "initialization_source","fit_metadata"]
    PUBLIC.mkdir(parents=True, exist_ok=True)
    tmp = PUBLIC/"parameters.partial.csv"
    table[order].to_csv(tmp, index=False, float_format="%.10g")
    os.replace(tmp, PUBLIC/"parameters.csv")
    print(f"{len(table)} arms with matched fit protocols")


if __name__ == "__main__":
    main()
