"""Materialize the unified simulation settings from the accepted RAT fits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = HERE.parent / "final_10seed"
TRANSFORM = ("gate_logit_slope", "gate_logit_offset", "slab_mean_factor", "slab_sd_factor")
IDENTITY = dict(zip(TRANSFORM, (1.0, 0.0, 1.0, 1.0)))
METHODS = {"rat": "semantic", "affine": "affine", "semantic_affine_control": "semantic_affine_control"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def extend(prefix, budget):
    """Append complete stages of the last length, then the remaining epochs."""
    lengths = list(prefix)
    if any(n <= 0 for n in lengths) or sum(lengths) > budget:
        raise ValueError("Incompatible stage budget")
    count, remainder = divmod(budget - sum(lengths), lengths[-1])
    return lengths + [lengths[-1]] * count + ([remainder] if remainder else [])


def original_rat(setting, spec):
    if spec["adapter"] == "binary":
        c = read(ORIGINAL / spec["binary_config"])
        assert c["T_start"] == c["T_end"] and c["warmup"] == c["anneal_end"] == 0
        rat = dict(K=c["K"], temperature=c["T_end"], learning_rate=c["lr"],
                   lr_stage_decay=1., lr_floor_fraction=1., elbo_samples=c["elbo"],
                   checkpoint_statistic="validation_nll", checkpoint_min_epoch=c["min_epoch"],
                   checkpoint_spacing=c["spacing"], **dict(zip(TRANSFORM, (c["a"], c["b"], c["m"], c["s"]))))
        return rat, [c["epochs"]]
    t = read(ORIGINAL / spec["template_file"])
    a, s = t["model_config"], t["schedule"]
    o, r = spec["options"], spec["row_overrides"]
    assert int(r["K"]) == a["K_flow"] and float(r["learning rate"]) == s["base_lr"]
    assert o["temperature_start"] == o["temperature_end"] == s["tau_start"] == s["tau_end"]
    assert float(r["lr_stage_decay"]) == s["stage_lr_decay"] and float(r["lr_floor_fraction"]) == s["min_lr_scale"]
    assert o["elbo_samples"] == s["num_samples"] and o["initialization"] == "conditional" and o["init_strength"] == 1
    prefix = t.get("stage_lengths")
    if not prefix:
        assert s["min_stage_epochs"] == s["max_stage_epochs"]
        prefix = [s["warmup_epochs"]] + [s["max_stage_epochs"]] * s["n_anneal_stages"]
    rat = dict(K=a["K_flow"], temperature=o["temperature_end"], learning_rate=s["base_lr"],
               lr_stage_decay=s["stage_lr_decay"], lr_floor_fraction=s["min_lr_scale"],
               elbo_samples=o["elbo_samples"], checkpoint_statistic=o["selection_statistic"],
               checkpoint_min_epoch=o["checkpoint_min_epoch"], checkpoint_spacing=o["checkpoint_spacing"],
               **{k: o[k] for k in TRANSFORM})
    return rat, prefix


def method_rows(setting, rat, original_stages):
    rows = {}
    for method, architecture in METHODS.items():
        budget = 800 if method == "rat" else 1100
        stages = [budget] if setting == "logistic_raw_scale" else extend(original_stages, budget)
        rows[method] = dict(rat, setting=setting, method=method, architecture=architecture,
                            stage_lengths=stages, full_budget=budget)
        if method != "rat":
            rows[method].update(IDENTITY)
    return rows


def build(hd):
    source = ORIGINAL / "settings.json"
    specs = read(source)
    with (ROOT / "results/ratflow/camera_ready_100C/experiment_matrix.csv").open(encoding="utf-8-sig", newline="") as f:
        design = {r["setting_id"]: r for r in csv.DictReader(f) if r["method_id"] == "rat"}
    docs = dict(
        formal_seeds=list(range(400,410)), pilot_seeds=[400], source="test/AAAI/final_10seed/settings.json",
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scientific_model_revision="31fb5f3056c439b3b3e1e2246636fb0bb4fa69d0",
        data_protocol=dict(generator="test/AAAI/camera_ready_hpc/data.py", split_seed=12345,
                           train_validation_test_fractions=[0.6,0.2,0.2],
                           inputs="Matched case per setting and seed, shared by all three methods."),
        donor_protocol=dict(source="results/ratflow/camera_ready_100C/experiment_matrix.csv, method_id=mfvb",
                            fitter="test/AAAI/camera_ready_hpc/vi.py:mean_field", learning_rate=0.035,
                            gaussian="700 Adam steps, 30 EM updates and 10 final E steps; one start, final E-step solution",
                            poisson_logistic="700 Adam steps, one start, checkpoint by minimum training negative variational bound",
                            seed400_inputs="data/ratflow/unified_camera_ready/seed400_inputs.csv"),
        reference=dict(source="test/AAAI/camera_ready_hpc/reference.py", sampler="R ReLU ESS.Gibbs",
                       training_rows="identical to VI", iterations=6000, burn=1000, thin=1,
                       smax=100, retained=5000, beta_eps=0.05),
        training=dict(optimizer="Adam", betas=[0.9,0.999], epsilon=1e-8, grad_clip=3., cpu_threads=1,
                      conditioner="2 x 64 ReLU MLP", scale_clip=2., training_gate="sigmoid",
                      lr="base_lr * max(floor_fraction, decay ** max(stage_index-1, 0)); warmup is stage 0. Logistic uses constant LR.",
                      extension="Keep the frozen warmup and stage boundaries, then repeat the last stage length up to the exact budget.",
                      stagewise_checks="At first epoch, every spacing epochs within each stage, and stage endpoint. Rank eligible records by statistic, loss, epoch (8 decimal places).",
                      binary_checks="Validation posterior-predictive NLL every 50 epochs, 5000 common draws; earliest eligible minimum.",
                      donor="Native same-seed Traditional MFVB-DSS on identical training data; conditional slab mean/SD and inclusion probability.",
                      donor_mapping="q_target = expit(a*logit(clip(q))+b); m_target=m_factor*m; sd_target=sd_factor*s. Clip probabilities to [1e-6,1-1e-6] for quantiles; gate latent SD 1, shared threshold SD 0.25."),
        evaluation=dict(draws=5000, posterior="B=s*I(u>t)", draw_seed="data seed + 130000",
                        selection="empirical PIP > 0.5; synthetic logistic uses the frozen expected-FDP 0.20 rule including tied groups",
                        posterior_scores="Median over ten predefined active pairs; marginal SKL and empirical W1 medians over ten active coordinates. Record valid KDE counts.",
                        prediction="held-out posterior mean MSE for Gaussian, predictive NLL for Poisson and Bernoulli",
                        timing="Separate full fit wall time including checkpoint evaluation, 5000 draws, within-cell sum, and peak process RSS. Precomputed shared donor/reference excluded."),
        designs={}, settings={})
    for name, spec in specs.items():
        rat, prefix = original_rat(name, spec)
        docs["settings"][name] = method_rows(name, rat, prefix)
        docs["designs"][name] = dict(n=int(design[name]["n"]),p=int(design[name]["p"]),DGP=design[name]["DGP / family"],
                                     source_candidate=spec["candidate"], source_stages=prefix,
                                     source_configuration=spec.get("template_file",spec.get("binary_config")))
    if hd is not None:
        picked = read(hd)
        assert picked["setting"] == "p_gt_n" and picked["method"] == "rat" and sum(picked["stage_lengths"]) == 800
        fields = list(rat)
        docs["settings"]["p_gt_n"] = method_rows("p_gt_n", {k:picked[k] for k in fields}, picked["stage_lengths"])
        docs["designs"]["p_gt_n"] = dict(n=100,p=500,DGP=design["p_gt_n"]["DGP / family"],
                                          selection_seed=400, source_configuration=hd.relative_to(ROOT).as_posix())
    return docs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hd", type=Path, help="The selected seed-400 high-dimensional RAT configuration")
    args = parser.parse_args()
    protocol = build(args.hd.resolve() if args.hd else None)
    destination = HERE / "protocol.json"
    if destination.exists():
        previous = read(destination)
        if any(protocol["settings"].get(k) != v for k, v in previous["settings"].items()):
            raise ValueError("Existing frozen settings differ")
    doc = json.dumps(protocol, indent=2, ensure_ascii=False, allow_nan=False)
    doc = re.sub(r"\[[\d.,\s\-]+\]", lambda m: json.dumps(json.loads(m[0])), doc)
    assert json.loads(doc) == protocol
    destination.write_text(doc+"\n", encoding="utf-8")
