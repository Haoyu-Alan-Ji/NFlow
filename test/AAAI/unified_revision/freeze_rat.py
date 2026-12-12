"""Freeze the measured RAT configurations and specific readout epochs for later runs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/ratflow/unified_revision"
PILOT = ROOT / "test/AAAI/unified_camera_ready/protocol.json"
SEEDS = list(range(400, 410))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def config_from_fit(path):
    fit = read(path)
    config = fit["config"].copy()
    config.pop("seed")
    assert fit["training_epochs"] == sum(config["stage_lengths"]) == 800
    assert fit["draws"] == 5000 and fit["decoder"] == "hard s*I(u>t)"
    config["training_diagnostic"] = config.pop("checkpoint_statistic")
    config["conditioner_and_coupling"] = fit["architecture"]
    config["posterior_selection"] = {"rule": "fixed_global_epoch"}
    return config


def main():
    pilot = read(PILOT)["settings"]
    first = pd.read_csv(OUT / "first_eight_selected.csv").set_index("setting")
    if set(first.index) != set(pilot) - {"p_gt_n"} or not first.terminal_posterior_available.all():
        raise ValueError("Eight complete checkpoint comparisons required")
    configs = {}
    for setting, row in first.iterrows():
        path = ROOT / f"data/ratflow/unified_camera_ready/runs/{setting}/seed_400/rat/fit.json"
        config = config_from_fit(path)
        for key, value in pilot[setting]["rat"].items():
            checked = "training_diagnostic" if key == "checkpoint_statistic" else key
            if config[checked] != value:
                raise ValueError(f"{setting} differs from its pilot configuration at {key}")
        config["posterior_selection"]["epoch"] = int(row.selected_epoch)
        configs[setting] = config

    panel = pd.read_csv(OUT / "p_gt_n_candidate_summary.csv")
    ranked = panel[panel.eligible_seeds.eq(10)].sort_values(["pairwise_SKL_mean", "marginal_SKL_mean", "candidate"])
    winner = ranked.iloc[0].candidate
    seeds = pd.read_csv(OUT / "p_gt_n_per_seed.csv")
    seeds = seeds[seeds.candidate.eq(winner)].sort_values("seed")
    if seeds.seed.tolist() != SEEDS:
        raise ValueError("The high-dimensional candidate requires ten matched runs")
    fixed = pd.read_csv(OUT / "p_gt_n_common_epoch.csv")
    fixed = fixed[fixed.candidate.eq(winner) & fixed.eligible_seeds.eq(10)]
    fixed = fixed.sort_values(["pairwise_SKL_mean", "marginal_SKL_mean", "epoch"]).iloc[0]
    config = config_from_fit(ROOT / seeds.iloc[0].run_path / "fit.json")
    for path in seeds.run_path:
        if config_from_fit(ROOT / path / "fit.json") != config:
            raise ValueError(f"Inconsistent high-dimensional configuration at {path}")
    grid = pd.read_csv(OUT / "p_gt_n_checkpoint_grid.csv")
    shared = grid[grid.candidate.eq(winner) & grid.epoch.eq(fixed.epoch)].sort_values("seed")
    assert shared.seed.tolist() == SEEDS
    np.testing.assert_allclose(shared.pairwise_SKL.mean(), fixed.pairwise_SKL_mean)
    config["posterior_selection"] = {
        "rule": "frozen_per_seed_epoch_on_the_tuning_panel",
        "epochs_by_seed": {str(int(r.seed)): int(r.selected_epoch) for r in seeds.itertuples()},
        "tuning_grid": list(range(100, 801, 100)),
        "tuning_criterion": "Score all ten prescribed pairs and all ten active marginals. Minimize matched R ReLU ESS Pairwise SKL, then Marginal SKL, then epoch.",
        "reference_free_common_epoch": int(fixed.epoch),
    }
    configs["p_gt_n"] = config
    protocol = {
        "method": "RAT-Flow", "fit_epochs": 800, "posterior_draws": 5000,
        "posterior_seed": "130000 + fit seed", "posterior_decoder": "hard s*I(u>t)",
        "initialization": "same-seed Traditional MFVB-DSS donor; apply the four setting-specific transform parameters",
        "case_protocol": "test/AAAI/unified_camera_ready/protocol.json",
        "case_protocol_sha256": hashlib.sha256(PILOT.read_bytes()).hexdigest(),
        "readout": "Retain weights immediately after the specified global optimizer step. Complete all 800 epochs. Restore the retained weights for the 5000 posterior draws. For p_gt_n on seeds 400-409 use the stored epoch for each seed.",
        "first_eight_epoch_choice": "Lowest matched Pairwise SKL on seed 400 among eligible original diagnostic checkpoints; ties by Marginal SKL, then earlier epoch.",
        "p_gt_n_candidate": winner,
        "p_gt_n_candidate_choice": "Mean Pairwise SKL across the ten tuning seeds at their individually selected checkpoints, then mean Marginal SKL.",
        "p_gt_n_common_epoch_comparison": "The separately reported common epoch minimizes the winning candidate's mean Pairwise SKL, then mean Marginal SKL, then epoch. It can be applied to a new seed without its reference.",
        "settings": configs,
    }
    Path(__file__).with_name("protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
