"""Full paired study. Use --stage pilot for linear 811, then --stage all (resumable)."""
import argparse
import json
import os
import time
import traceback
from dataclasses import asdict

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import numpy as np

from ..fit import fingerprint
from ..run import read, save
from ..small_n import engine as small
from . import engine as e, starts
from .interventions import Intervention


def stack(rows, prefix=""):
    if not rows:
        return {}
    return {prefix+k: np.stack([row[k] for row in rows]) for k in rows[0]}


def check_previous(rows, trace, final, old):
    six = [row for row in rows if row["step"] in small.STEPS and not row["applied"]]
    errors = {}
    for name in ("pred", "r2", "pred_sd", "pip", "group_pip", "group_gate", "mse", "y_mse",
                 "tpr", "fdp", "auprc", "n_selected", "no_path", "path_density", "ll", "kl", "elbo"):
        actual = np.stack([row[name] for row in six])
        errors[name] = np.max(np.abs(actual-old[name]))
        np.testing.assert_allclose(actual, old[name], rtol=1e-6, atol=1e-7, err_msg=name)
    np.testing.assert_array_equal(np.stack([row["pip"] > .5 for row in six]), old["pip"] > .5)
    np.testing.assert_array_equal(final, old["xi"])
    np.testing.assert_array_equal(trace[:, 1:3], old["trace"])
    return errors


def rows_after_fork(data, model, config, branch, opt, graph, extra, initial, dest, old):
    device = model.X.device
    fork = branch in e.FORKS
    cfg = json.loads(config)
    eps = e.eval_noise(model, cfg)
    start = 40 if fork else 0
    inter = Intervention(model, branch, cfg["cap_seed"]) if fork else None
    checkpoints = [s for s in cfg["readouts"] if s >= start]
    trace, observations, contributions, grads = [], [], [], []
    train_time = diag_time = io_time = 0.
    prev = start
    for step in checkpoints:
        if step > prev:
            t = e.clock(device)
            for n in range(prev+1, step+1):
                trace.append(e.update(model, opt, graph, cfg, extra, n, inter if n <= 120 else None))
            train_time += e.clock(device)-t
        t = e.clock(device)
        before = torch.cuda.get_rng_state()
        ablate = branch in ("D", "N2000") and step in e.ABLATE
        modes = [None]
        if fork and step <= 120:
            modes = [None, inter] if step < 120 else [inter, None]
        for mode in modes:
            row, xi = e.diagnostic(model, data, cfg, eps, step, mode, ablate)
            if ablate:
                keys = [k for k in row if (k.startswith(("node_", "h2_ll_check")) and
                        k not in ("node_pip", "node_gate", "node_margin", "node_h_sd", "node_gh_sd",
                                  "node_h_mean_sd", "node_gh_mean_sd", "node_relu_zero"))]
                contributions.append(dict(step=step, **{k: row.pop(k) for k in keys}))
            observations.append(row)
        if branch == "D" and step in e.GRAD:
            grads.append(dict(step=step, **e.gradients(model, eps)))
        if not torch.equal(before, torch.cuda.get_rng_state()):
            raise AssertionError("Diagnostics advanced the training RNG")
        diag_time += e.clock(device)-t
        if step in (40, 120, 1000) and step > start:
            t = e.clock(device)
            e.save_state(dest/f"epoch{step}.pt", model, opt, extra, step, config)
            io_time += e.clock(device)-t
        prev = step
    matrix = e.as_array(torch.stack(trace))
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Nonfinite training trace")
    if not all(set(row) == set(observations[0]) for row in observations):
        raise ValueError("Readout keys are inconsistent")
    out = dict(**stack(observations), **stack(contributions, "ab_"), **stack(grads, "grad_"),
               **{"init_"+k: v for k, v in initial.items()}, config=config,
               trace=matrix, trace_columns=e.TRACE, xi=e.as_array(xi), train_s=train_time,
               diagnostic_s=diag_time, checkpoint_s=io_time,
               end_rng=fingerprint(torch.cuda.get_rng_state().numpy()))
    if branch == "D":
        for k, v in check_previous(observations, matrix, out["xi"], old).items():
            out["diff_"+k] = v
    if branch == "Cap40":
        out.update(anchor=e.as_array(inter.anchor), reference=e.as_array(inter.reference))
    if out["end_rng"] != old["end_rng"]:
        raise AssertionError("Paired training streams diverged")
    return out


def one(shape, seed, branch, data, old, base, original, runtime, case):
    dest = case/branch
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest/"fit.npz"
    cfg = e.configuration(original, runtime, branch, data)
    fork = branch in e.FORKS
    if marker.exists():
        with np.load(marker) as archive:
            stored = json.loads(str(archive["config"]))
            for k, v in cfg.items():
                if stored[k] != json.loads(json.dumps(v)):
                    raise ValueError(f"Configuration changed in {dest}: {k}")
        return
    device = base.X.device
    t = e.clock(device)
    model = starts.build(base, "D" if fork else branch, original)
    cfg.update(layout=asdict(model.layout), parameters=sum(p.numel() for p in model.parameters()),
               init_hash=fingerprint(*(e.as_array(p) for p in model.parameters())),
               order_hash=fingerprint(e.as_array(model.flow.orderings)))
    if (branch in ("D", "N2000") or fork) and cfg["init_hash"] != old["init_hash"]:
        raise AssertionError("Unmatched initial model")
    initial = {} if fork else starts.initial(model)
    if not fork:
        cfg["prior_probabilities"] = starts.prior(branch if branch in ("Layer", "Node") else "D")
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    graph = small.flow_graph(model, cfg["train"])
    extra = e.generator(model, cfg["extra_train_seed"])
    torch.manual_seed(cfg["train_seed"])
    if fingerprint(torch.cuda.get_rng_state().numpy()) != old["start_rng"]:
        raise AssertionError("Unmatched training stream")
    if fork:
        source = e.restore(case/"D/epoch40.pt", model, opt, extra, 40)
        parent = json.loads(source)
        assert parent["branch"] == "D" and parent["train_hash"] == cfg["train_hash"]
        cfg["parent"] = "D/epoch40.pt"
    config = json.dumps(cfg, sort_keys=True)
    setup = e.clock(device)-t
    out = rows_after_fork(data, model, config, branch, opt, graph, extra, initial, dest, old)
    if branch == "P95B":
        with np.load(case/"P95A/fit.npz") as a:
            for name in ("draw_open", "draw_paths", "node_pip"):
                np.testing.assert_array_equal(out[name][0], a[name][0])
            np.testing.assert_allclose(out["init_pip"], a["init_pip"], atol=1e-7)
    if fork:
        with np.load(case/"D/fit.npz") as a:
            i = np.where(a["step"] == 40)[0][0]
            for key in ("pred", "group_gate", "group_pip", "draw_paths"):
                np.testing.assert_array_equal(out[key][0], a[key][i])
    save(marker, **out, setup_s=setup)
    if initial:
        s = out["layer_transition"][0, 1:].mean()
        print(f"  start PIP {initial['pip_mean']:.4f}/{out['node_pip'][0].mean():.4f} "
              f"gate {out['node_gate'][0].mean():.4f}, bands {out['layer_closed'][0,1:].mean():.4f}/"
              f"{s:.4f}/{out['layer_above'][0,1:].mean():.4f}, KL {initial['kl']:.2f}", flush=True)
    print(f"{shape} {seed} {branch} R2 {out['r2'][-1]:.5f} D {out['no_path'][-1]:.3f} "
          f"{out['train_s']:.2f}s + {out['diagnostic_s']:.2f}s", flush=True)


def verify_fork(case, data, original):
    """Unforced continuation from the saved step 40, independent of the original training call."""
    where = case/"D"
    marker = where/"replay.npz"
    if marker.exists():
        return
    t = e.clock("cuda")
    tr = data["train"]
    model = small.start_model(data["X"][tr], data["y"][tr], original)
    opt = torch.optim.Adam(model.parameters(), lr=original["train"]["lr"])
    graph = small.flow_graph(model, original["train"])
    extra = e.generator(model, 0)
    cfg = json.loads(e.restore(where/"epoch40.pt", model, opt, extra, 40))
    trace = small.updates(model, opt, cfg["train"], graph, 960)
    with np.load(where/"fit.npz") as a:
        np.testing.assert_array_equal(e.as_array(trace), a["trace"][40:, 1:3])
        with torch.no_grad():
            xi, _ = small.diagnostic_draws(model, cfg)
        np.testing.assert_array_equal(e.as_array(xi), a["xi"])
    save(marker, step=40, matched_updates=960, identical=True, seconds=e.clock("cuda")-t)
    print("D 40->1000 exact replay", flush=True)


def run_case(shape, seed, runtime, selected):
    case = e.DATA/shape/str(seed)
    data, old, original = e.old_case(shape, seed)
    for k, v in original["runtime"]["source_sha256"].items():
        if runtime["source_sha256"][k] != v:
            raise ValueError(f"Different source for paired baseline: {k}")
    e.save_data(case/"data.npz", data)
    tr = data["train"]
    base = small.start_model(data["X"][tr], data["y"][tr], original)
    for branch in selected:
        current, source = data, base
        if branch == "N2000":
            current = starts.extend(data, seed)
            e.save_data(case/"N2000/data.npz", current)
            tr = current["train"]
            source = small.start_model(current["X"][tr], current["y"][tr], original)
        try:
            one(shape, seed, branch, current, old, source, original, runtime, case)
            if branch == "D" and (shape, seed) == ("linear", 811):
                verify_fork(case, data, original)
        except Exception:
            msg = traceback.format_exc()
            (case/branch/f"error_{time.time_ns()}.txt").write_text(msg, encoding="utf8")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "all", "defaults"), default="all")
    parser.add_argument("--shape", choices=e.SHAPES)
    parser.add_argument("--seed", type=int, choices=e.SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    runtime = e.version()
    cases = [(s, seed) for s in e.SHAPES for seed in e.SEEDS
             if (not args.shape or args.shape == s) and (not args.seed or args.seed == seed)]
    if args.stage == "pilot":
        cases = [("linear", 811)]
    for branches in [("D",), e.BRANCHES[1:]]:
        for shape, seed in cases:
            run_case(shape, seed, runtime, branches)
        if args.stage == "defaults":
            break


if __name__ == "__main__":
    main()
