"""Freeze the specified 10-seed VI configuration from the accepted unified protocols."""
import argparse
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SNAP = ROOT / "data/ratflow/camera_ready_hpc_deploy/20261209_seed400_frozen/snapshot"
PROTOCOL = HERE / "protocol.json"
TRANSFORM = ("gate_logit_slope", "gate_logit_offset", "slab_mean_factor", "slab_sd_factor")
INHERITED = ("K", "temperature", "learning_rate", "lr_stage_decay", "lr_floor_fraction", "elbo_samples")
NAMES = {"rat": "RAT-Flow", "affine": "Generic affine", "semantic_affine_control": "Thinner partition"}
FROZEN = {
    # K, temperature, initial LR, slope, offset, slab mean, slab SD, RAT readout
    "baseline": (4, .075, 5e-6, 1.25, 1.80, .995, 1.18, 25),
    "rho025": (4, .075, 5e-6, 1.15, 2.10, .995, 1.22, 25),
    "rho050": (4, .075, 5e-6, 1.02, 2.15, .995, 1.31, 730),
    "rho075": (4, .075, 5e-6, .90, 2.30, 1.02, 1.70, 601),
    "poisson": (4, .075, 5e-6, .70, .30, .86, 1.10, 25),
    "logistic_raw_scale": (4, .10, 7.5e-6, .65, 2., 2.50, 5., 50),
    "weak_signal": (8, .05, 2.5e-6, 1., -.45, 1.08, 1.15, 175),
    "low_snr": (4, .10, 1.25e-5, 1., 0., 1., 1.25, 100),
    "p_gt_n": (32, .10, 5e-6, 1.15, .75, 1., 1.18, 300),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    revision_file = HERE.parent / "unified_revision/protocol.json"
    pilot_file = HERE.parent / "unified_camera_ready/protocol.json"
    rev, pilot = read(revision_file), read(pilot_file)
    if set(rev["settings"]) != set(FROZEN) or set(pilot["settings"]) != set(FROZEN):
        raise ValueError("Unexpected setting list")
    rows = {}
    for setting, expected in FROZEN.items():
        rat = rev["settings"][setting]
        choice = rat["posterior_selection"]
        epoch = choice["reference_free_common_epoch"] if setting == "p_gt_n" else choice["epoch"]
        if tuple(rat[k] for k in (*INHERITED[:3], *TRANSFORM)) + (epoch,) != expected:
            raise ValueError(f"RAT configuration differs from requested freeze: {setting}")
        variants = {}
        for method in NAMES:
            cfg = dict(pilot["settings"][setting][method])
            cfg.update({k: rat[k] for k in INHERITED})
            budget = 800 if method == "rat" else 1100
            if cfg["full_budget"] != sum(cfg["stage_lengths"]) or cfg["full_budget"] != budget or cfg["elbo_samples"] != 64:
                raise ValueError(f"Incorrect budget: {setting}/{method}")
            if method == "rat":
                cfg.update({k: rat[k] for k in TRANSFORM})
                if cfg["stage_lengths"] != rat["stage_lengths"] or cfg["checkpoint_statistic"] != rat["training_diagnostic"]:
                    raise ValueError(f"Training schedule differs for {setting}")
                cfg["posterior_selection"] = {"rule": "fixed_global_epoch", "epoch": epoch}
            else:
                if tuple(cfg[k] for k in TRANSFORM) != (1., 0., 1., 1.):
                    raise ValueError(f"Non-native donor mapping for {setting}/{method}")
                cfg["posterior_selection"] = {"rule": "training_diagnostic", "statistic": cfg["checkpoint_statistic"]}
            variants[method] = cfg
        rows[setting] = variants
    return {
        "formal_seeds": list(range(400, 410)), "methods": NAMES,
        "scientific_model_revision": pilot["scientific_model_revision"],
        "data_protocol": pilot["data_protocol"], "reference": pilot["reference"],
        "donor_protocol": pilot["donor_protocol"], "training": pilot["training"], "evaluation": pilot["evaluation"],
        "thinner_partition": {"coordinates": "s[1:p], u[1:p], t; one-based feature numbering",
                              "updated_blocks_per_cycle": ["s first half", "s second half", "u first half", "u second half", "t"],
                              "implementation": "Original five contiguous blocks from the unified seed-400 pilot, retained by author confirmation."},
        "settings": rows,
        "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in source_files()},
    }


def source_files():
    pilot = HERE.parent / "unified_camera_ready"
    final = HERE.parent / "final_10seed"
    sources = [Path(__file__).resolve(), HERE / "vi.py", HERE.parent / "unified_revision/protocol.json",
               pilot / "protocol.json", pilot / "fit.py", pilot / "score.py",
               *(final / n for n in ("common.py", "fit_baseline.py", "fit_logistic.py", "binary_config.json", "source_hashes.json")),
               *(final / "templates" / f"{k}.json" for k in FROZEN if k not in ("p_gt_n", "logistic_raw_scale")),
               *(HERE.parent / "camera_ready_hpc" / f"{k}.py" for k in ("vi", "score", "data")),
               ROOT / "test/__init__.py", ROOT / "Python/metric.py", ROOT / "Python/ratflow/runner.py",
               ROOT / "Python/ratflow/r_bridge.py", ROOT / "Python/ratflow/data.py",
               SNAP / "test/AAAI/camera_ready_hpc/vi.py",
               SNAP / "data/ratflow/logistic_selection_seed400/rat_native_anneal_k32/fit.json",
               *(SNAP / "AAAI27_rebuttal_verified/Python" / f"{k}.py" for k in
                 ("__init__", "artifact", "checkpoint_rule", "config", "framework", "metric", "model", "simfun", "utils"))]
    return sorted(sources)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Rebuild in memory and verify the existing frozen file")
    args = cli.parse_args()
    protocol = build()
    if args.check or PROTOCOL.exists():
        if read(PROTOCOL) != protocol:
            raise ValueError("Frozen protocol differs from its configuration or sources")
    else:
        text = json.dumps(protocol, indent=2, ensure_ascii=False, allow_nan=False)
        text = re.sub(r"\[[\d.,\s\-]+\]", lambda m: json.dumps(json.loads(m[0])), text)
        PROTOCOL.write_bytes((text + "\n").encode("utf-8"))
    print(f"Validated 9 settings, 3 methods, 10 seeds; VI protocol SHA-256 {digest(PROTOCOL)}")


if __name__ == "__main__":
    main()
